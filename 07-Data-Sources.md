# 07 - 数据源大全

> 量化交易的本质是从数据中提取信号。数据质量直接决定策略质量。

---

## 一、完全免费（无需 API Key）

| 数据源 | 覆盖范围 | 数据类型 | Python 库 |
|--------|----------|----------|-----------|
| **Yahoo Finance** | 全球股票、ETF、加密、外汇 | 日OHLCV | `yfinance` |
| **CoinGecko** | 10,000+ 加密货币 | 价格、市值、元数据 | `pycoingecko` |
| **FRED** | 850,000+ 美国宏观序列 | 利率、GDP、就业、通胀 | `fredapi` / `pandas-datareader` |
| **Fama-French** | 学术因子数据 | SMB, HML, RMW, CMA, MOM | Kenneth French 网站 |
| **AQR** | 研究因子 | QMJ, BAB, HML Devil, VME | AQR 网站下载 |
| **Binance Public** | 加密货币日/小时数据 | 批量下载 OHLCV | 直接HTTP下载 |
| **Wiki Prices** | 美股1962-2018（冻结） | 日OHLCV | Quandl (归档) |
| **NASDAQ ITCH Sample** | Tick级订单簿 | 订单簿微观结构 | 直接下载解析 |

---

## 二、免费增值 / 免费层 API

| 提供商 | 免费限制 | 强项 | Python库 |
|--------|----------|------|----------|
| **Alpha Vantage** | 25次/天 | 股票、加密、外汇、技术指标 | `alpha_vantage` |
| **Tiingo** | 1000个不同ticker/月 | 干净的股票+加密数据、新闻情绪 | `tiingo` |
| **Polygon.io** | 免费层 | 实时+历史 全资产 | `polygon-api-client` |
| **Finnhub** | 60次/分钟 | 70+交易所、新闻、内幕交易 | `finnhub-python` |
| **Twelve Data** | 800次/天 | 多资产、强加密覆盖 | `twelvedata` |
| **IEX Cloud** | 免费层 | 美股数据 | `iexfinance` |
| **Financial Modeling Prep** | 免费层 | 财务报表、比率、公司指标 | `fmpsdk` |
| **EODHD** | 有限免费 | 60+全球交易所 | `eodhd` |

---

## 三、中国市场专属

| 数据源 | 覆盖 | 特点 | Python库 |
|--------|------|------|----------|
| **AkShare** | A股、期货、期权、基金、宏观、债券 | 最全面的中国金融市场数据 | `akshare` |
| **Tushare Pro** | A股、指数、基金、期货、港股 | 社区活跃，积分制度 | `tushare` |
| **Baostock** | A股历史日K | 完全免费，无需注册 | `baostock` |
| **JoinQuant (聚宽)** | A股分钟级(2005年起)、200+因子 | 平台内免费使用 | JQData SDK |
| **Ricequant (米筐)** | A股、基金 | 平台内免费使用 | rqdatac |
| **Wind** | 全品类中国金融数据 | 机构标准，收费昂贵 | WindPy |
| **Choice** | 东方财富数据终端 | Wind替代，较便宜 | ChoicePy |
| **QMT (迅投)** | A股行情+交易 | 券商提供，实盘交易 | xtquant |

---

## 四、另类数据（Alternative Data）

| 数据源 | 类型 | 应用 |
|--------|------|------|
| **SEC EDGAR** | 公司财报、8-K、13F | NLP 文本分析 → 信号 |
| **Earnings Call Transcripts** | 财报电话会议 | 情绪分析、管理语言特征 |
| **Twitter / Reddit (WallStreetBets)** | 社交媒体 | 散户情绪指标 |
| **News Sentiment** (RavenPack/Bloomberg) | 新闻情绪 | 新闻驱动的Alpha |
| **Satellite Images** | 卫星图像 | 零售客流、原油库存、农业产量 |
| **Credit Card Transactions** | 另类消费数据 | 公司营收预测 |
| **Shipping / AIS Data** | 船舶追踪 | 大宗商品供应链 |
| **Google Trends** | 搜索量 | 消费者关注度 |
| **Kalshi / Polymarket** | 预测市场 | 事件概率 |

---

## 五、Python 数据获取生态

### 统一数据接口

| 库 | 描述 |
|----|------|
| `pandas-datareader` | 多源统一接口（FRED, Yahoo, World Bank...） |
| `ml4t-data` | 20+ 提供商适配器，统一 DataManager，DuckDB/Polars 查询 |
| `financedatabase` | 30万+ 金融工具元数据，跨7个资产类别 |
| `OpenBB` | 集成所有数据源的研究终端 |

### 专用库

| 库 | 用途 |
|----|------|
| `yfinance` | Yahoo Finance 历史数据 |
| `akshare` | 中国金融数据一站式 |
| `ccxt` | 100+ 加密货币交易所统一API |
| `edgartools` | SEC EDGAR AI原生提取 |
| `investpy` | 全球股票、ETF、指数、商品、加密 |

---

## 六、数据存储推荐架构

```
数据源(yfinance/akshare/FRED)
    ↓
原始存储 → Parquet 格式 (Polars/DuckDB)
    ↓
清洗层 → 复权调整 / 缺失值处理 / 异常值检测
    ↓
特征层 → 因子计算 / 技术指标 / 另类特征
    ↓
研究层 → Jupyter Notebook 消费
```

### 为什么 Parquet + DuckDB/Polars？

- Parquet: 列式存储，压缩率高，读取速度快5-10倍
- DuckDB: 嵌入式OLAP，可直接查询Parquet，无需服务器
- Polars: Rust实现，比Pandas快10-50倍

---

## 七、合成数据与回测数据集

| 资源 | 用途 |
|------|------|
| **Synthetic Stock Market (Heston + Jump Diffusion)** (Kaggle) | 合成市场数据，肥尾，适合压力测试 |
| **Multi-Asset Market Signals Dataset** (Kaggle) | 防泄漏特征集：OHLCV + 宏观 + 风险 + 目标 |
| **Quandl Wiki EOD Stock Data** (Kaggle) | 美股历史日线 |
| **fsynth** Python包 | 合成数据生成：Heston波动率 + Jump Diffusion |

---

## 八、快速选型指南

| 你的场景 | 推荐数据栈 |
|----------|-----------|
| **A股策略研究** | akshare + baostock + 聚宽 |
| **全球股票策略** | yfinance + Polygon.io + pandas-datareader |
| **加密货币策略** | ccxt + Binance批量 + CoinGecko |
| **宏观策略** | FRED + AQR因子 + World Bank |
| **文本/NLP策略** | edgartools + Finnhub news |
| **机构级平台** | Bloomberg/Wind + ArcticDB |
| **零成本起步** | yfinance + FRED + akashare |

---

> 下一章：[08-Competitions](08-Competitions.md) — 量化竞赛与平台
