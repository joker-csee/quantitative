# 量化交易知识体系 (Quantitative Trading Knowledge Base)

> 自主构建的量化交易系统化学习资源库，覆盖 GitHub 开源库、学术研究、教学课程、行业报告、数据源、竞赛平台等 8 大渠道。

---

## 知识体系导航

| 文档 | 内容 | 适合阶段 |
|------|------|----------|
| [01-Overview](01-Overview.md) | 量化交易全景：定义、生态、职业路径、2026趋势 | 零基础入门 |
| [02-GitHub-Libraries](02-GitHub-Libraries.md) | 50+ 开源量化库全景图：回测/AI/组合优化/衍生品定价/数据API | 全阶段 |
| [03-Learning-Path](03-Learning-Path.md) | 18个月系统学习路线：数学→统计→编程→策略→实盘 | 入门-进阶 |
| [04-Academic-Research](04-Academic-Research.md) | 2025年关键论文：ML策略/LLM融合/路径签名/验证方法/情绪因子 | 进阶-研究 |
| [05-Courses-Videos](05-Courses-Videos.md) | 优质课程与视频：B站/Udacity/YouTube/BigQuant/QuantConnect | 入门-进阶 |
| [06-Industry-Insights](06-Industry-Insights.md) | 行业报告与对冲基金策略趋势（2025-2026） | 进阶-专业 |
| [07-Data-Sources](07-Data-Sources.md) | 免费与付费数据源：股票/加密货币/宏观/另类数据/合成数据 | 全阶段 |
| [08-Competitions](08-Competitions.md) | 量化竞赛与平台：WorldQuant IQC/Kaggle/QuantConnect/聚宽 | 实践 |

---

## 核心开源项目速查

```
AI/ML研究:    microsoft/qlib              ⭐39k   AI驱动的因子挖掘与选股
回测引擎:     backtrader2/backtrader       ⭐21k   学习用事件驱动回测
向量化回测:   polakowo/vectorbt            ⭐7k    向量化高速回测
实盘交易:     vnpy/vnpy                    ⭐38k   中国市场全品类
机构级交易:   nautechsystems/nautilus      ⭐21k   事件驱动高性能平台
云端多资产:   QuantConnect/Lean            ⭐18k   C#+Python 多资产引擎
加密货币:     freqtrade/freqtrade          ⭐48k   最大加密社区
强化学习:     AI4Finance-LLC/FinRL         ⭐14k   深度强化学习交易
ML for Trading: stefan-jansen/machine-learning-for-trading ⭐17k  ML交易代码+资源
组合优化:     robertmartin8/PyPortfolioOpt ⭐6k    经典有效前沿
因子分析:     stefan-jansen/alphalens-reloaded ⭐557  Alpha因子绩效分析
高盛量化:     goldmansachs/gs-quant         ⭐10k   高盛Python量化工具包
研究终端:     OpenBB-finance/OpenBBTerminal ⭐63k   开源Bloomberg替代
```

---

## 学习路径速览

```
概率论(3周) → 统计学(4周) → 线性代数(4周) → 最优化(4周) → 随机微积分(6周)
    ↓            ↓              ↓               ↓              ↓
  贝叶斯     假设检验         PCA/MVO        梯度下降       Black-Scholes
                                                    ↓
编程实践(Pandas/NumPy) ←→ 策略实战(双均线→因子→ML) ←→ 回测验证
    ↓                                                       ↓
平台对接(vnpy/QMT) ←→ 模拟盘验证 ←→ 风控系统 ←→ 实盘上线
```

---

## 推荐工具栈

```
数据获取:  yfinance + akshare + FRED API + CoinGecko
数据处理:  pandas / polars
回测引擎:  backtrader（学习）/ vectorbt（高速）/ NautilusTrader（机构）
AI/ML:     scikit-learn + xgboost + lightgbm + PyTorch
组合优化:  PyPortfolioOpt + Riskfolio-Lib
因子分析:  alphalens-reloaded
衍生品:    QuantLib-Python / FinancePy
可视化:    matplotlib + plotly + quantstats
实盘部署:  vnpy（A股）/ QMT（券商）/ NautilusTrader（全球）
```

---

> ⚠️ **风险提示**: 量化交易有显著亏损风险。历史回测不代表未来收益。所有策略代码需经过充分模拟盘验证后再考虑实盘。本知识库仅供学习研究，不构成任何投资建议。
