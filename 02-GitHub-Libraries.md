# 02 - 开源量化库全景图

> 50+ 开源量化库，涵盖回测平台、组合优化、风险管理、因子分析、数据API等全领域

## 决策矩阵：按目标选平台

| 你的目标 | 推荐平台 | 原因 |
|----------|----------|------|
| 学习量化交易 | **backtrader** → **vnpy** | 先学事件驱动概念，再练真实市场 |
| A股CTA策略 | **vnpy** | 原生CTP，无缝回测→实盘 |
| AI/ML Alpha研究 | **Qlib** | 专为因子挖掘和ML打造 |
| 深度强化学习 | **FinRL** | 标准化RL金融训练流程 |
| 低延迟/HFT | **NautilusTrader** | Rust/Cython核心，机构级 |
| 加密货币自动化 | **Freqtrade** 或 **Jesse** | 最大加密社区 |
| 云端多资产 | **QuantConnect/Lean** | 免费云层，广泛券商 |
| 策略进化/AutoML | **FinClaw** | 遗传算法驱动，零手动调参 |

## Tier 1: 全栈生产级平台

### VeighNa (vnpy) ⭐38k
- **仓库**: `vnpy/vnpy`
- **适用**: 中国A股、期货(CTP)、加密货币，完整回测到实盘链路
- **核心优势**:
  - v4.0 新增 `vnpy.alpha` AI/ML多因子模块 (Lasso/LightGBM/MLP)
  - 回测到实盘零代码切换
  - GUI回测和参数优化
  - 原生CTP/CTP Mini/XTP等30+券商接口
  - 覆盖股票、期货、期权、加密货币（国内+国际IBKR/TAP）
- **局限**: 默认单品种回测（多因子选股需自定义）；学习曲线中等（1-2周）

### NautilusTrader ⭐21k
- **仓库**: `nautechsystems/nautilus_trader`
- **适用**: 高性能、生产级算法交易，全品种
- **核心优势**:
  - Python + Cython + Rust 混合架构，低延迟执行
  - 事件驱动回测引擎，紧密镜像实盘引擎
  - 强类型安全、机构级架构设计
  - 活跃开发，广泛交易所/券商连接
- **局限**: 学习曲线更陡；设置比简单框架复杂

### QuantConnect / Lean ⭐18k
- **仓库**: `QuantConnect/Lean`
- **适用**: 云端多资产回测和实盘 (Python + C#)
- **核心优势**:
  - 成熟引擎，完善的文档和海量社区
  - 云端基础设施，免费层可用
  - 广泛券商集成 (IBKR/OANDA/Binance等)
  - 支持股票、期货、外汇、加密货币、期权
- **局限**: 云依赖可能成为约束；高级功能需付费

## Tier 2: AI/ML研究导向平台

### Microsoft Qlib ⭐39k
- **仓库**: `microsoft/qlib`
- **适用**: AI驱动的Alpha研究和因子挖掘
- **核心优势**:
  - **Alpha158/Alpha360** — 内置158-360个预计算因子
  - 时间序列数据服务比纯Pandas快10倍
  - 集成ML模型库: LSTM/LightGBM/TFT等
  - 2025年新增LLM量化研究能力
  - 完整ML流水线: 特征工程→Alpha信号→组合优化→执行模拟
- **局限**: 不适合CTA趋势跟踪策略；实盘连接较弱（需自定义桥接）；入门成本高

### FinRL ⭐14k
- **仓库**: `AI4Finance-LLC/FinRL-Library`
- **适用**: 深度强化学习自动交易
- **核心优势**:
  - 标准化RL训练流水线
  - Gym风格环境（股票/外汇/加密货币）
  - 活跃学术社区、丰富研究输出
- **局限**: RL专用，非通用回测框架；生产部署需额外工作

### FinClaw (2026新秀)
- **仓库**: `NeuZhou/finclaw`
- **适用**: AI原生策略进化（零手工调参）
- **核心优势**: 遗传算法+484内置因子+前向验证，报告年Alpha +29.1%
- **局限**: 很新，社区小，实战验证不足

## Tier 3: 回测引擎

### backtrader ⭐21k
- **仓库**: `mementum/backtrader`
- **适用**: 学习事件驱动回测概念，快速策略原型
- **核心优势**:
  - 优雅的 `Cerebro` 架构，~30行Python一个完整策略
  - 100+内置指标 + TA-Lib集成
  - 优秀文档和社区QA
- **⚠️ 严重缺陷**: 2019年后停止维护，Python 3.10+兼容性问题常见
- **结论**: 仅用于学习，不用于生产

### VectorBT ⭐7k
- **仓库**: `polakowo/vectorbt`
- **适用**: 超快向量化回测（秒级测试数千策略）
- **核心优势**:
  - 基于Pandas/NumPy全向量化 + Numba加速
  - 数据读取比事件驱动快6倍+
  - 内置超参数优化和可视化
- **局限**: 不适合复杂有状态策略；开箱无实盘交易

### PyBroker ⭐3.2k
- **仓库**: `edtechre/pybroker`
- **适用**: 内置ML的算法交易
- **核心优势**:
  - 策略内一级支持scikit-learn/XGBoost/LightGBM
  - 内置前向分析(WA)和交叉验证
  - 干净API，好文档
- **局限**: 社区较小；券商集成少于vnpy/NautilusTrader

## Tier 4: 专项平台

| 平台 | ⭐ | 专注领域 | 特色 |
|------|-----|----------|------|
| **Freqtrade** | 48k | 加密货币 | Telegram控制，大型策略市场 |
| **Jesse** | 7.6k | 加密货币 | 简洁DSL，内置回测和实盘 |
| **the0** | 199 | 自托管多语言 | 支持Python/TS/Rust/C++/C#/Scala/Haskell |
| **Kairos** | 新 | 自适应加密 | 生态策展+学习适应层 |

## 推荐工具链组合

### 学习者路径
```
backtrader (学概念, 1-2周) → VectorBT (快速筛选, 研究阶段) → vnpy (实盘, 中国市场)
```

### 研究导向
```
Qlib (因子挖掘) + VectorBT (策略筛选) + NautilusTrader (执行)
```

### A股全栈
```
AKShare/Tushare (数据) + vnpy (回测+实盘) + QMT/Ptrade (券商执行)
```

### 加密货币
```
Freqtrade/Jesse (策略) + CCXT (交易所接口)
```

> 下一章：[03-Learning-Path](03-Learning-Path.md) — 18个月系统学习路线

---

## 附录：组合优化与风险库

| 库 | ⭐ | 核心功能 |
|----|-----|----------|
| **PyPortfolioOpt** | 6k | Markowitz, Black-Litterman, HRP, CVaR优化 |
| **Riskfolio-Lib** | 4k | 风险预算, HERC, NCO, 情景分析 |
| **skfolio** | 2k | scikit-learn兼容, 12+风险度量, Copula |
| **optimalportfolios** | 新 | HCGL因子协方差+前向回测 |
| **quantstats** | 5k | 绩效分析、tear sheet、HTML报告 |
| **pyfolio-reloaded** | 1k | 组合绩效归因 |
| **empyrical** | 1k | 常用金融指标(sharpe/sortino/max_dd等) |
| **alphalens-reloaded** | 557 | Alpha因子IC分析、分层回测 |

## 附录：数据获取库

| 库 | 用途 |
|----|------|
| `yfinance` | Yahoo Finance数据 |
| `akshare` | 中国金融市场一站式 |
| `ccxt` | 100+加密交易所统一API |
| `pandas-datareader` | 多源统一接口 |
| `fredapi` | FRED宏观数据 |
| `edgartools` | SEC EDGAR AI原生提取 |
| `OpenBB` | 开源Bloomberg替代，集成100+数据源 |
