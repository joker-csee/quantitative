# L6: KNN自适应策略 — 从固定规则到数据驱动Alpha

> 目标：理解基于历史相似性的自适应策略，掌握Kaggle冠军技巧
> 时间：约3小时
> 来源：Kaggle Optiver 1st Place + WorldQuant BRAIN + Qlib

---

## 一、理论讲解

### 1.1 固定规则 vs 数据驱动

```
固定规则策略:
  buy when MA5 > MA20
  → 一年中无论市场是牛是熊，都用同样的参数
  → 在震荡市中反复被假突破打脸

数据驱动策略:
  buy when "历史上和现在最相似的时期告诉我们应该买"
  → 牛市找牛市的参照，熊市找熊市的参照
  → 参数"自适应"当前市场体制
```

核心问题：**如何定义"相似"？**

### 1.2 相似性度量

KNN (K-Nearest Neighbors) 的核心是回答一个问题：

```
给定当前市场状态 S_now, 找到历史中K个最相似的状态 S_1, S_2, ..., S_k
然后用这些状态的"后果"(前向收益)来预测当前。

状态编码 = 一个特征向量, 包含:
  - 市场体制 (HS300偏离MA40多少)
  - 波动率 (最近20日波动率)
  - 动量 (最近1周/1月的收益)
  - 趋势强度 (价格与线性趋势的相关性)

距离 = 欧氏距离 ||S_now - S_i||
```

### 1.3 为什么KNN在A股有效

A股有三个特征使得KNN特别有效：

1. **体制切换频繁** — A股牛熊周期短（1-2年），固定参数跟不上
2. **历史会重演** — 政策牛（2014/2024）、流动性危机（2015/2022）模式相似
3. **量价因子在相似体制下IC稳定** — 看似"失效"的因子，在正确体制下仍然有效

### 1.4 策略原理图解

```
Step 1: 编码当前市场状态
  当前: HS300偏离MA40=+2.1%, 20日波动率=18%, 4周动量=+3.2%
  → 特征向量 = [0.021, 0.18, 0.032]

Step 2: 在156周历史中搜索最相似的10周
  相似度排序:
    2024-03-15: 距离0.05 → 前向收益+1.8%
    2023-01-20: 距离0.08 → 前向收益+2.1%
    2024-11-08: 距离0.09 → 前向收益-0.3%
    ... (共10个)

Step 3: 加权平均预测
  预测收益 = Σ(相似度权重 × 历史前向收益)
           = 0.35×1.8% + 0.28×2.1% + 0.22×(-0.3%) + ...
           = +1.4%

Step 4: 对所有ETF重复, 选预测收益最高的Top3
  588000: 预测+4.3%  ← #1
  512480: 预测+3.7%  ← #2
  159995: 预测+3.4%  ← #3
  510300: 预测+0.9%
```

### 1.5 集成变体：三个KNN投票

我们的最强策略 (`KNNEnsembleAlpha`) 使用了3个KNN变体的**加权投票**：

```
Variant 1: 只看体制 (regime_only) — 权重35%
  只用"HS300偏离MA40"这一个特征找邻居
  优势: 最鲁棒, 不受其他噪声影响

Variant 2: 体制 + 波动率 (regime_vol) — 权重30%
  两个特征找邻居
  优势: 在高波动和低波动市场间做区分

Variant 3: 体制 + 动量 (regime_mom) — 权重35%
  两个特征找邻居
  优势: 在趋势和反转市场间做区分

最终预测 = 0.35×V1 + 0.30×V2 + 0.35×V3
```

这种方法的理论基础来自**Numerai的MMC原理**：多个不同视角的模型投票 > 单一最佳模型。

---

## 二、代码解剖

### 2.1 核心KNN预测函数

`strategy/knn_alpha.py` :

```python
def _knn_predict(self, symbol, today, data_map, feature_set, K):
    # 1. 获取预计算的特征矩阵
    X, y, dates = self._cache[f"{symbol}_{feature_set}"]

    # 2. 编码当前状态
    current = self._encode_state(symbol, today, df, market_df, feature_set)

    # 3. 计算到所有历史点的距离
    distances = np.linalg.norm(X - current, axis=1)  # 欧氏距离

    # 4. 找K个最近邻
    nearest_k = np.argsort(distances)[:K]

    # 5. 加权预测 (时间衰减 + 距离倒数)
    time_weights = 2.0 ** (-(n - idx) / halflife)  # 越近权重越大
    dist_weights = 1.0 / (distances + 1e-6)          # 越近权重越大
    weights = time_weights * dist_weights
    weights /= weights.sum()

    predicted_return = np.dot(weights, y[nearest_k])
    return predicted_return
```

### 2.2 时间衰减权重的数学原理

```
为什么越近的历史时期应该有更高的权重？

金融市场的"非平稳性":
  - 2018年的市场结构和2024年不完全一样
  - 投资者结构在变化 (散户占比下降, 机构增加)
  - 交易规则在变化 (注册制改革, 涨跌停调整)

时间衰减公式:
  weight(t) = 2^(-t / halflife)
  
  halflife=52周: 一年前的数据权重 = 0.5 (减半)
  halflife=26周: 半年前的数据权重 = 0.5 (更快衰减)
```

### 2.3 集成信号生成

```python
def _ensemble_signals(self, today, data_map):
    # 三个KNN变体独立预测
    predictions_v1 = {}  # regime-only
    predictions_v2 = {}  # regime+vol
    predictions_v3 = {}  # regime+momentum

    for sym in self.equity_etfs:
        predictions_v1[sym] = self._knn_predict(sym, today, data_map, "regime", K)
        predictions_v2[sym] = self._knn_predict(sym, today, data_map, "regime_vol", K)
        predictions_v3[sym] = self._knn_predict(sym, today, data_map, "regime_mom", K)

    # 加权平均
    for sym in all_symbols:
        ensemble[sym] = (
            predictions_v1[sym] * 0.35 +
            predictions_v2[sym] * 0.30 +
            predictions_v3[sym] * 0.35
        )

    # 截面排名: 转化为相对分数
    z_scores = (values - mean) / std  # 哪个ETF相对最强

    # 选Top N
    return top_n(z_scores, 3)
```

---

## 三、动手实验

### 实验1: 对比单一KNN vs 三变体集成

```python
# 在compare_upgraded脚本中，我们曾对比过:
#   KNN k=10 regime_only:   +36.42%, PF=2.29
#   KNN Ensemble k=15:      +63.27%, PF=1.84

# 思考: 为什么集成收益更高但PF更低？
# 答案: 集成信号更多样化 → 交易更多(363 vs 165)
#      → 更多交易带来更多小额盈利和亏损 → PF降低
#      → 但绝对收益提升 → 说明"更多好主意"比"更少完美主意"有用
```

### 实验2: 调整时间衰减的半衰期

修改 `decay_halflife` 参数:
- halflife=26 (半年): → 42.40% (变差)
- halflife=52 (一年, 默认): → 56.31%
- halflife=∞ (无衰减): 回测并观察变化

### 实验3: 追踪一次KNN预测

选2023年3月31日（震荡市），打印KNN找到的10个最相似历史周：
- 它们都是什么日期？
- 它们的收益率分布如何？
- 加权平均的预测收益是多少？

---

## 四、延伸阅读

- `Learning/04-research-competitions.md` Kaggle Optiver — KNN聚合的原始论文出处
- `Learning/01-core-platforms.md` Qlib — 表达式引擎和AutoML因子挖掘
- `Learning/02-ml-optimization-tools.md` Numerai — MMC多样性的理论基础

---

## 五、核心启示

> "最好的模型不是预测最准的，而是在不同市场体制下都能保持一定准确性的。"

1. **固定规则在体制切换时失效** — KNN通过找相似历史来适应变化
2. **多个弱预测器组合 > 单一强预测器** — 集成降低方差
3. **时间衰减反映了市场的非平稳性** — 最近的数据更有参考价值
4. **截面排名比绝对预测更鲁棒** — 选"相对最好的"比预测"绝对涨多少"容易

> 下一课: [L7: 机器学习选股](L7-机器学习选股.md)
