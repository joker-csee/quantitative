# 03 - 量化交易系统学习路线

> 参考来源: 多位一线Quant的公开分享、顶尖MFE项目课程设置、ARPM认证体系

## 18个月自学路线（五阶段数学递进）

预计每天投入2小时。每个阶段必须按顺序进行——后一阶段以前一阶段为基础。

---

## Stage I: 概率论 (3-4周)

**为什么先学概率？** 概率论是描述不确定性的语言，是量化的根基。

### 核心教材
- **Blitzstein & Hwang** — *Introduction to Probability* (哈佛，公开课+免费PDF，第1-6章)
- 做完每道习题

### 编程练习
- 模拟10000次抛硬币，验证大数定律
- 从零实现贝叶斯更新器（Beta-Binomial模型）
- 用QQ-plot验证日收益率是否服从正态分布（大概率不服从）

### 关键概念
条件概率 → 贝叶斯定理 → 期望值 → 方差 → 协方差 → 相关性 → 凯利准则

---

## Stage II: 统计学 (4-5周)

**学会区分信号和噪声。**

### 核心教材
- **Wasserman** — *All of Statistics* (第1-13章)

### 编程练习
```
# 用 yfinance 下载真实股票收益率
# 正态性检验 (必然失败)
# 用MLE拟合Student's t分布
# 跑Fama-French三因子回归 (statsmodels)
# 实现排列检验 (随机打乱日期10000次)
```

### 关键概念
假设检验 → 多重比较(Bonferroni/Benjamini-Hochberg校正) → Newey-West标准误 → MLE → 自助法 → 贝叶斯推断

### 量化中特有的统计陷阱
- **幸存者偏差**: 回测中只有存活到最后的股票 → 虚高收益
- **前视偏差**: 信号使用了未来才能获得的数据 → 回测完美实盘归零
- **多重检验**: 测试1000个因子，总有几个纯噪声看起来很好 → 用Bonferroni或FDR校正

---

## Stage III: 线性代数 (4-6周)

**一切计算的引擎。**

### 核心教材
- **观看**: Gilbert Strang的MIT 18.06 — **每一讲都要看，不能跳**
- **阅读**: Strang — *Introduction to Linear Algebra* (做好习题)

### 编程练习
```
- S&P 500成分股PCA，画特征值谱
- 从零实现Markowitz均值-方差优化 (cvxpy)
- 协方差矩阵收缩估计 (Ledoit-Wolf)
```

### 关键概念
协方差矩阵 → 特征值分解 → PCA → 二次型 w'Σw → Cholesky分解 → 奇异值分解(SVD)

---

## Stage IV: 微积分与最优化 (4-5周)

**描述变化的语言。**

### 核心教材
- **Boyd & Vandenberghe** — *Convex Optimization* (斯坦福，免费PDF，第1-5章)

### 编程练习
```
- 从零实现梯度下降，最小化Rosenbrock函数
- 求解含交易成本约束的组合优化问题
- 实现序列二次规划(SQP)用于有约束优化
```

### 关键概念
泰勒展开 → 梯度下降 → 牛顿法 → 凸优化 → Lagrange乘子 → KKT条件 → 随机梯度下降(SGD)

---

## Stage V: 随机微积分 (6-8周)

**Quant真正的门槛——这是区分数据科学家和Quant的关键。**

### 核心教材
- **Shreve** — *Stochastic Calculus for Finance II* (黄金标准)
- 替代方案: **Arguin** — *A First Course in Stochastic Calculus* (更易上手)

### 推导要求
- 对 f(S) = ln(S) 应用Itô引理，得出 -σ²/2 项
- 从Delta对冲论证推导完整Black-Scholes PDE
- 证明风险中性测度下贴现价格过程是鞅

### 编程练习
```
- 从零实现Black-Scholes定价公式
- 对比蒙特卡洛模拟结果
- 验证收敛性（提高模拟次数）
```

### 关键概念
布朗运动 `(dW)² = dt` → Itô引理 → 风险中性定价 → Greeks → Feynman-Kac定理 → Girsanov定理

---

## 并行学习：编程技能

贯穿全18个月，不能等到数学学完才开始编程。

### Python核心栈
```
数据处理:  pandas, polars (大数据集快10-50倍), numpy
科学计算:  scipy
机器学习:  xgboost, lightgbm, pytorch
优化:      cvxpy
衍生品:    QuantLib
统计:      statsmodels
回测:      backtrader, vectorbt, vnpy
数据:      yfinance (免费) → AKShare (A股) → Tushare Pro
可视化:    matplotlib, plotly, mplfinance
```

### 学习节奏
```
Month 1-2:  基础Python + NumPy/Pandas  → 能处理时间序列数据
Month 3-4:  Pandas进阶 + Matplotlib    → 能写完整回测循环
Month 5-6:  statsmodels + scipy        → 能跑回归分析和优化
Month 7-8:  scikit-learn + xgboost     → 能训练ML预测模型
Month 9+:   PyTorch + 回测引擎入门    → 能构建端到端策略
```

---

## 策略实战递进

```
第一阶段 (入门):  双均线交叉 → RSI超买超卖 → 布林带突破
第二阶段 (进阶):  ETF动量轮动 → 因子选股(Fama-French) → 配对交易
第三阶段 (高级):  多因子Alpha模型 → ML预测(GBDT/NN) → 组合优化
第四阶段 (前沿):  强化学习交易 → Transformer时序预测 → 多智能体系统
```

---

## 重要提醒

### 不要跳步
**随机微积分必须最后学。** 很多初学者直接跳到Black-Scholes，发现完全看不懂——因为他们跳过了概率论（鞅）、统计学（MLE）、线性代数（Cholesky分解）、微积分（PDE）。

### 动手比读书更重要
看完一章理论，立刻写代码实现。读完Markowitz就去写优化器，读完Shreve就去写蒙特卡洛模拟。**代码就是你的笔记本。**

### 量化面试准备
- **在线刷题**: QuantGuide.io (Quant版LeetCode), Brainstellar
- **心算训练**: Zetamac (目标50+)
- **经典书籍**: 周鑫峰 — *A Practical Guide to Quantitative Finance Interviews* (绿皮书, 200+真题)

> 下一章：[04-Academic-Research](04-Academic-Research.md) — 学术研究前沿（2025年关键论文）
