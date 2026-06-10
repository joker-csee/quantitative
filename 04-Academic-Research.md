# 04 - 学术研究前沿（2025）

> 整理 2025 年量化交易关键学术论文，按主题分类。

---

## 一、机器学习与深度学习策略

### 1. Kernel Learning for Mean-Variance Trading Strategies
- **arXiv: 2507.10701** (Jul 2025) — Futter et al.
- **贡献**: 在再生核希尔伯特空间(RKHS)中参数化动态路径依赖策略
- **关键结果**: 闭式解在资产动态存在时序依赖时显著优于经典马尔可夫方法
- **相关领域**: 核方法、均值-方差优化、路径依赖

### 2. On Evaluating Loss Functions for Stock Ranking
- **arXiv: 2510.14156** (Oct 2025) — Kwiatkowski & Jarosław
- **贡献**: 系统评估 Pointwise/Pairwise/Listwise 损失函数在 Transformer 股票排序中的效果
- **数据**: S&P 500，基于排名的投资组合选择
- **投稿**: CIKM 2025

### 3. Increase Alpha: AI-Driven Trading Framework
- **arXiv: 2509.16707** (Sep 2025) — Ghatak et al.
- **贡献**: 前馈+循环网络，约800只美股精选特征
- **关键结果**: 夏普比率 > 2.5，最大回撤 ~3%，与S&P 500 相关性接近零
- **验证**: 穿越 2025 年剧烈波动的多个市场体制

---

## 二、路径签名与数学方法

### 4. Signature Decomposition for Pair Trading
- **arXiv: 2505.05332** (May 2025) — Guo, Jin, Kuang, Qian, Wang
- **贡献**: 用粗糙路径理论中的路径签名构建配对交易策略
- **核心创新**: 将签名分解为**交互性**和**方向性**两个独立指标作为双重滤波器
- **关键结果**: 分钟级期货数据上，收益更高、回撤更低、夏普比率优于传统配对交易

---

## 三、LLM 与 AI 混合架构

### 5. LLM-Guided Evolutionary Strategy Generation (LLM-GA)
- **IEEE SMC 2025** — Zhang, Jiang, Ji, Liu, Wang, Stefanidis (西交利物浦大学)
- **贡献**: LLM 与遗传算法融合的自动策略生成
- **关键结果**:
  - 年化超额收益 12.3%
  - LLM 引导初始化提升起始策略质量 215%
  - 语义交叉减少无效策略 83.5%
- **测试**: 中国A股 2020-2024

### 6. LLM-Generated Bayesian Networks for Options Wheel Strategy
- **arXiv: 2512.01123** (Nov 2025) — Kuang & Lin
- **贡献**: LLM 构建上下文特定贝叶斯网络用于交易决策
- **关键结果**:
  - 年化收益 15.3%，夏普 1.08（基准 0.62）
  - 最大回撤 -8.2%（基准 -60%）
  - 18.75年数据，8,919笔交易，**0% 被行权率**（通过策略滚动）

---

## 四、验证方法论与回测

### 7. Interpretable Hypothesis-Driven Trading: Walk-Forward Validation
- **arXiv: 2512.12924** (Dec 2025) — Deep, Deep, Lamptey (Texas Tech University)
- **贡献**: 严谨的 Walk-Forward 验证框架，直面量化金融的**可复现性危机**
- **方法**: 100只美股(2015-2024)，5种微观结构模式，34个独立测试期
- **关键发现**: 年化收益仅 0.55% 但具有卓越的下行保护；信号仅在高波动体制下有效
- **亮点**: 诚实报告（p=0.34，不显著），代码开源

### 8. Non-Parametric Bootstrap Robust Optimization
- **arXiv: 2510.12725** (Oct 2025) — Oliveira, Guzman, Firoozye
- **贡献**: 数据驱动的不确定性集，使用经验Bootstrap重采样
- **关键结果**: 样本外表现更平滑稳定，缓解过拟合与选择偏差
- **应用**: 组合分配与时序动量

---

## 五、情绪驱动策略

### 9. PAD Theory-Based Sentiment-Enhanced Framework
- **Journal of Big Data and Computing** (2025) — Yang, Peng, Wang, Ma, Liu, Li, Li
- **贡献**: 三维情绪模型（愉悦-唤醒-支配，PAD）
- **测试**: 四种期货资产类别
- **关键结果**: 平均年化收益 298.4%，夏普比率提升 31.5%，最大回撤降低 18.2%

---

## 六、2025 年研究主题总结

| 主题 | 趋势 |
|------|------|
| **可解释性** | 从黑箱模型转向可解释、假设驱动的策略 |
| **LLM 集成** | LLM 作为模型构建者和策略生成器，而非直接决策者 |
| **验证严谨性** | Walk-Forward 测试、可复现性、诚实报告零结果成为焦点 |
| **体制感知** | 策略跨多个市场条件评估；微观结构信号仅在高波动期有效 |
| **数学方法** | 路径签名和核方法作为深度学习的替代方案崛起 |

---

## 推荐阅读清单（经典必读）

### 因子投资
- Fama & French (1993) — *Common Risk Factors in the Returns on Stocks and Bonds*
- Fama & French (2015) — *Five-Factor Asset Pricing Model*
- Carhart (1997) — *On Persistence in Mutual Fund Performance*

### 机器学习应用
- Gu, Kelly, Xiu (2020) — *Empirical Asset Pricing via Machine Learning*
- López de Prado (各篇) — 金融ML系列

### 市场微观结构
- Cont (2001) — *Empirical Properties of Asset Returns*
- Bouchaud et al. (各篇) — 市场微观结构+统计物理

### 组合优化
- Markowitz (1952) — *Portfolio Selection*
- Black & Litterman (1992) — *Global Portfolio Optimization*
- Meucci (各篇) — 风险管理+因子建模

---

## 如何追踪前沿

| 渠道 | 说明 |
|------|------|
| [arXiv q-fin](https://arxiv.org/list/q-fin/recent) | 量化金融最新预印本 |
| [SSRN Financial Economics](https://papers.ssrn.com/) | 金融经济学论文 |
| [Quantocracy](https://quantocracy.com) | 量化博客聚合 |
| [AQR Research](https://www.aqr.com/Research) | AQR学术研究 |
| [Two Sigma Insights](https://www.twosigma.com) | Two Sigma研究文章 |
| Google Scholar alerts | 关键词：quantitative trading, factor investing, alpha |

---

> 下一章：[05-Courses-Videos](05-Courses-Videos.md) — 优质课程与视频教程
