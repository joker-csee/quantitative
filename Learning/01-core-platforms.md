# Core Quantitative Trading Platforms -- Learning Summary

> **Date:** 2026-06-04
> **Status:** Initial research notes on three major open-source quant platforms

---


## 1. Microsoft Qlib

### Architecture

Qlib is Microsoft's end-to-end AI-oriented quantitative investment platform, designed to cover the full research-to-deployment pipeline:

```
Data Layer  -->  Feature Engineering  -->  Model Training  -->  Backtesting  -->  Execution
```

- **Data Layer:** Point-in-Time (PIT) database ensures no look-ahead bias. Data is timestamp-indexed and versioned. Supports stock-level (A-shares, CSI300/500) and multi-source ingestion (Yahoo, RQData, custom CSVs). The `DataHandler` sub-layer handles normalization, filtering, and segmentation (train/valid/test splits).

- **Feature / Expression Engine:** A custom DSL (Domain-Specific Language) lets you express complex alpha factors in a single line. Example: `Ref($close, -5) / Mean($close, 20)` computes the 5-day return relative to the 20-day mean. The engine compiles these to efficient Pandas/NumPy operations.

- **Model Layer (Model Zoo):** Houses 15+ pre-built models spanning GBDT families (LightGBM, XGBoost, CatBoost), deep learning (MLP, LSTM, GRU, ALSTM, Transformer), graph networks (GATs for cross-stock attention), and hybrid ensembles (DoubleEnsemble, TabNet). Models expose a unified `fit() / predict()` interface; switching between LightGBM and a GRU is a one-line config change.

- **Portfolio / Execution Layer:** Event-driven backtesting engine with configurable slippage, commission, and market-impact models. Supports single-stock and multi-stock (cross-sectional) portfolio optimization. The `qrun` CLI and YAML-based config files enable one-command end-to-end runs.

### Key Features

- **Alpha158:** A curated set of 158 hand-crafted factors (K-line features, rolling statistics like ROC/MA/STD/BETA/RSV/Corr, lagged price relatives). Optimized for tree-based models. On CSI300 it delivers IC ~0.045-0.052 with LightGBM/XGBoost.

- **Alpha360:** 360 features built from 60 days of raw OHLCV sequences (6 base fields x 60 lags, normalized by current close). This is a "no-feature-engineering" dataset designed for RNN/Attention models. GATs and ALSTM achieve IC ~0.048-0.050.

- **qrun Automation:** YAML-based workflow configuration that chains data loading, feature engineering, model training, prediction, backtesting, and reporting into a single CLI invocation (`qrun workflow_config_lightgbm_Alpha158.yaml`).

- **AutoML / LLM Factor Mining (2024+):** An `EvolvingAgent` powered by GPT-4 automatically discovers new alpha factor expressions with IC > 0.05 via iterative genetic programming.

### Getting Started

```bash
pip install pyqlib
python -m qlib.run.get_data cn_data --region cn
```

Then either use `qrun` with a YAML config, or the Python API:

```python
from qlib.contrib.data.handler import Alpha158
from qlib.data.dataset import DatasetH
from qlib.contrib.model.gbdt import LGBMModel

handler = Alpha158(instruments="csi300", start_time="2008-01-01", end_time="2020-08-01")
dataset = DatasetH(handler=handler,
    segments={"train": ("2008-01-01", "2014-12-31"),
              "valid": ("2015-01-01", "2016-12-31"),
              "test":  ("2017-01-01", "2020-08-01")})
model = LGBMModel(loss="mse", n_estimators=100)
model.fit(dataset)
predictions = model.predict(dataset, segment="test")
```

### Learning Curve

**Prerequisites:** Solid Python, familiarity with Pandas/NumPy, basic ML (understanding of LightGBM, LSTM, train/val/test splits), basic quantitative finance concepts (IC, ICIR, Sharpe ratio, factor investing). No deep finance knowledge required for initial experiments -- the built-in Alpha158/Alpha360 datasets get you started immediately.

**Time Investment:** 1-2 days to run first benchmark. 1-2 weeks to understand the full pipeline and customize features/models. 1+ month for serious strategy research and production deployment. The 40k-word Chinese tutorial at `github.com/shizhengLi/qlib-learning` significantly accelerates the learning curve for Chinese-speaking users.

---

## 2. vnpy (VeighNa)

### Architecture

vnpy is the most comprehensive open-source quantitative trading framework in the Chinese ecosystem, organized as a three-layer, event-driven architecture:

```
[Upper] Applications (App) -- CTA Strategy, Spread Trading, Algo Trading, Option Master, Risk Manager, Portfolio
   |
[Mid] Engines (Engine) -- MainEngine, EventEngine, OmsEngine, LogEngine, EmailEngine
   |
[Lower] Gateways (Gateway) -- CTP, XTP, IB, Binance, OKX, Tiger, Futu, and 30+ other brokers
```

- **EventEngine** (`vnpy.event`): The heartbeat of the system. Maintains an event queue, timer thread, and event dispatch thread. All components communicate via typed events pushed through this engine -- a classic pub/sub decoupling pattern.

- **MainEngine**: Integrates all Gateways and Apps. Manages lifecycle: startup, data flow routing (market data from Gateway -> Engine -> Strategy -> Engine -> Gateway for orders), and shutdown.

- **CTA Strategy Engine** (`vnpy_ctastrategy`): The flagship strategy module. Provides `CtaTemplate` base class with lifecycle callbacks (`on_init`, `on_start`, `on_stop`, `on_tick`, `on_bar`), a `BarGenerator` for K-line synthesis from tick data, `ArrayManager` for rolling-window technical indicators, and GUI-based strategy management (add/remove/configure/start/stop strategies without code changes).

- **CTA Backtester** (`vnpy_ctabacktester`): Replays historical bar/tick data through the same strategy code that runs in live trading. Uses RQData (RiceQuant) for historical data download into SQLite/MongoDB. Supports multi-strategy portfolio backtesting, genetic algorithm parameter optimization, and on-chart trade visualization.

### Backtest-to-Live Transition

vnpy's core design principle is **same strategy code, same engine, different data source**. The `CtaTemplate.on_bar()` method receives bars identically whether they come from a historical replay (backtest mode) or a live market data stream (live mode). This eliminates the "rewrite strategy for production" problem. Users configure whether to connect to a live Gateway or use the backtesting data loader, and the engine handles the rest transparently.

### Broker Interfaces for A-Shares

- **XTP** (ZTS ZhongTai Securities): Ultra-low-latency A-share trading, supports reconnection
- **QDP** (Huaxin Qidian): A-share trading via Qidian counter
- **OES** (Kuanrui): A-share trading
- **Apex** (Dingdian Securities API)
- **CTP** (primarily futures, but also supports stock index futures and options on A-share indices)
- Data services: RQData (RiceQuant), TuShare, TQ (TianQin), DataYes

### CTA Strategy Example (Dual Moving Average)

```python
from vnpy_ctastrategy import CtaTemplate, BarGenerator, ArrayManager

class DoubleMaStrategy(CtaTemplate):
    author = "Trader"
    fast_window = 10
    slow_window = 20
    parameters = ["fast_window", "slow_window"]
    variables = ["fast_ma", "slow_ma"]

    def __init__(self, cta_engine, strategy_name, vt_symbol, setting):
        super().__init__(cta_engine, strategy_name, vt_symbol, setting)
        self.bg = BarGenerator(self.on_bar)
        self.am = ArrayManager()

    def on_bar(self, bar):
        self.cancel_all()
        am = self.am
        am.update_bar(bar)
        if not am.inited:
            return

        self.fast_ma = am.sma(self.fast_window, array=True)[-1]
        self.slow_ma = am.sma(self.slow_window, array=True)[-1]

        if self.fast_ma > self.slow_ma and self.pos == 0:
            self.buy(bar.close_price, 1)
        elif self.fast_ma < self.slow_ma and self.pos > 0:
            self.sell(bar.close_price, abs(self.pos))
        self.put_event()
```

### What is New in v4.0 (March 2025)

v4.0.0 is a major breaking release repositioning the project for the next decade:

- **Python 3.13** support with **No-GIL mode** on the roadmap
- **`vnpy.alpha` module**: A brand-new AI/ML multi-factor strategy suite directly inspired by Microsoft Qlib. Includes Alpha158 and Alpha101 feature sets, integrated models (Lasso, LightGBM, MLP), cross-sectional and time-series strategy templates, and a `lab` module that chains data management -> model training -> signal generation -> backtesting into a unified workflow
- **Build system modernization**: `pyproject.toml` replaces `setup.py`; `ruff` replaces `flake8`; `mypy` for static typing; `uv` for environment management; `meson-python + pybind11` for cross-platform C++ compilation
- **Logging overhaul**: `loguru` replaces stdlib `logging`
- **New data service**: MultiCharts data (`vnpy_mcdata`)
- Subsequent 4.1-4.4 releases added: ETF creation/redemption support, QuestDB time-series database, WeChat notification (iLink protocol), risk manager plugin redesign, CTP API 6.7.11, and continuous gateway migrations

### Learning Curve

**Prerequisites:** Python, basic futures/stock trading knowledge (order types, margin, PnL calculation), understanding of event-driven programming concepts. Knowledge of Chinese is highly beneficial -- most documentation and the community forum (vnpy.com) are Chinese-only.

**Time Investment:** 1 day to install and run demo strategies. 3-5 days to write a custom CTA strategy and backtest it. 2-4 weeks for live trading with real money (requires opening brokerage accounts, understanding gateway configuration, risk management setup). The GUI-based workflow significantly reduces the barrier for non-programmers.

---

## 3. backtrader

### Architecture (Cerebro = "The Brain")

Backtrader is organized around `Cerebro`, a central conductor that orchestrates all components in an orchestra-like metaphor:

| Component | Role |
|-----------|------|
| **Cerebro** | Conductor -- wires everything together and runs the event loop |
| **Data Feeds** | Sheet music -- OHLCV data streams (CSV, Pandas, Yahoo, IB, etc.) |
| **Strategies** | Musicians -- user-defined buy/sell logic in `next()` |
| **Indicators** | Instruments -- derived data streams (SMA, RSI, MACD, Bollinger, custom) |
| **Broker** | Stage manager -- simulates cash, positions, commissions, slippage |
| **Analyzers** | Critics -- post-run metrics (Sharpe, drawdown, returns, SQN, etc.) |
| **Observers** | Cameras -- record cash/value/positions per bar for plotting |

Everything in backtrader is a **Lines** object. Lines behave like a backward-only time series: `self.data.close[0]` is the current bar, `[-1]` is the previous bar, `[-5]` is five bars ago. Accessing `[1]` (a future index) is an error. This design eliminates look-ahead bias by construction.

### Event-Driven Loop

When `cerebro.run()` is called, the engine executes the following per-bar cycle:

```
1. Data Feeds advance  ->  all feeds load next bar
2. Indicators compute  ->  all dependent indicators auto-recalculate for this time point
3. prenext()           ->  strategy warm-up (indicators may still be NaN)
4. next()              ->  your main logic runs (buy/sell/close decisions)
5. Order generation    ->  strategy calls broker for order creation
6. postnext()          ->  strategy post-processing
7. Broker matching     ->  broker checks pending orders, simulates fills at bar open/close
8. notify_order()      ->  strategy receives order status updates (Submitted, Accepted, Completed, etc.)
9. notify_trade()      ->  strategy receives trade confirmations (open/close/update)
10. Observers/Analyzers update  ->  account value, drawdown, etc. recorded
11. Loop to step 1     ->  continue until all data exhausted
```

The critical insight: **strategy `next()` runs BEFORE broker matching**, so when you call `self.buy()` you are creating an order. That order is filled in the **same step's** broker matching phase, and you are notified in the **next** bar's cycle via `notify_order()`. Thus you must track `self.order` to avoid sending duplicate orders while one is pending.
### Complete Strategy Example (SMA Crossover)

```python
import backtrader as bt
from datetime import datetime

class SmaCross(bt.Strategy):
    params = dict(pfast=10, pslow=30)

    def __init__(self):
        self.fast_sma = bt.indicators.SimpleMovingAverage(
            self.data.close, period=self.params.pfast)
        self.slow_sma = bt.indicators.SimpleMovingAverage(
            self.data.close, period=self.params.pslow)
        self.crossover = bt.indicators.CrossOver(self.fast_sma, self.slow_sma)
        self.order = None

    def next(self):
        if self.order:
            return
        if not self.position:
            if self.crossover > 0:
                self.order = self.buy()
        elif self.crossover < 0:
            self.order = self.close()

    def notify_order(self, order):
        if order.status in [order.Completed, order.Canceled, order.Margin]:
            self.order = None

cerebro = bt.Cerebro()
cerebro.addstrategy(SmaCross)
data = bt.feeds.YahooFinanceData(dataname="AAPL",
                                  fromdate=datetime(2019,1,1),
                                  todate=datetime(2020,12,31))
cerebro.adddata(data)
cerebro.broker.setcash(100000.0)
cerebro.addsizer(bt.sizers.PercentSizer, percents=90)
cerebro.run()
cerebro.plot()
```

This example demonstrates the complete pipeline: data feed -> strategy (with indicators) -> order execution -> visualization, all in roughly 25 lines.

### Limitations and Project Status

Backtrader was the dominant Python backtesting framework for many years, but it has significant drawbacks that have led the community to migrate away:

1. **Abandoned / Maintenance Mode:** Core development ceased around 2018. The original author (Daniel Rodriguez / @mementum) is no longer active. The last release (v1.9.78.123, April 2023) was a copyright/year bump. The GitHub Issues tab is disabled. Community forks (backtrader2, backtrader-slim) focus on bug fixes and Python version compatibility rather than new features.

2. **Extreme Performance Problems:** The event-driven, bar-by-bar loop is inherently slow. A benchmark on 505 S&P 500 stocks (10 years of daily data) showed backtrader taking **2 hours 15 minutes** versus **12 seconds** for VectorBT -- a ~675x difference. This makes any form of hyperparameter optimization (grid search, walk-forward) impractical on portfolios larger than a handful of stocks.

3. **High Memory Usage:** The Lines system keeps all historical data in memory. The same benchmark showed 3.8 GB memory consumption versus 1.2 GB for VectorBT.

4. **Limited Built-in Analysis:** Sharpe ratio, max drawdown, and other standard metrics require manual coding or third-party plugins. No built-in walk-forward optimization, cross-validation, or multi-timeframe portfolio tools.

5. **No Multi-Asset Portfolio Support:** Each strategy operates on a single data feed; running strategies across a universe of stocks requires manual iteration or workarounds.

6. **Code Quality Concerns:** The codebase has been described by practitioners as dated and difficult to extend. The tight coupling between components makes it hard to swap out the broker, data feed, or execution model.

### Learning Curve

**Prerequisites:** Python fundamentals. No ML/AI prerequisites -- backtrader is a pure rules-based framework. Understanding of basic technical analysis (SMA, RSI, MACD) is helpful but not required.

**Time Investment:** 2-4 hours to run the first SMA crossover backtest. 2-3 days to write a moderately complex strategy with custom indicators and analyzers. 1-2 weeks for deep proficiency. Backtrader's educational value is excellent -- the explicit event loop, Lines system, and Cerebro architecture teach you how backtesting engines work under the hood. Even if you eventually migrate to faster tools (VectorBT, Zipline-Reloaded, or custom engines), the concepts learned here are transferable.

**Verdict:** Best used as a **learning tool** and for **small-scale strategy prototyping** (single instrument, daily frequency, less than 5 years of data). Not recommended for production portfolio-level backtesting or high-frequency strategies.

---

## Comparative Summary

| Dimension | Microsoft Qlib | vnpy (VeighNa) | backtrader |
|-----------|---------------|----------------|------------|
| **Primary Focus** | AI/ML factor investing | Full-stack live trading + backtesting | Backtesting education and prototyping |
| **Architecture** | Data-Handler-Model-Portfolio pipeline | Event-driven Gateway-Engine-App layers | Cerebro event-driven loop |
| **ML Support** | Built-in (15+ models, AutoML, LLM) | Alpha module (v4.0+, Qlib-inspired) | None (rules-based only) |
| **Live Trading** | No | Yes (30+ broker gateways) | Limited (IB only, abandoned integration) |
| **A-Share Support** | Built-in data | Native (CTP, XTP, QDP, OES) | None |
| **Performance** | Good (vectorized + GPU) | Moderate (event-driven, single process) | Poor (event-driven, bar-by-bar, no JIT) |
| **Community** | Active Microsoft + academic | Very active Chinese community | Dormant / archived |
| **Language** | English + Chinese docs | Primarily Chinese | English |
| **Best For** | ML-driven alpha research | Chinese market live trading | Learning backtesting fundamentals |
| **Latest Version** | Active (2025) | v4.4.0 (2025) | v1.9.78.123 (2023, frozen) |

---


## Key Resources

### Qlib
- GitHub: <https://github.com/microsoft/qlib>
- Chinese Tutorial (40k words): <https://github.com/shizhengLi/qlib-learning>
- Model Benchmarks: <https://github.com/hugo2046/qlib-ddb>
- DeepWiki: <https://deepwiki.com/microsoft/qlib>

### vnpy
- GitHub: <https://github.com/vnpy/vnpy>
- Official Forum: <https://www.vnpy.com/forum>
- v4.0 Announcement: <https://www.vnpy.com/forum/topic/33716>
- Tutorial Blog Series (2025): <https://www.cnblogs.com/kingkaixuan/>

### backtrader
- GitHub: <https://github.com/mementum/backtrader>
- Official Documentation: <https://www.backtrader.com/docu/>
- Community Fork (slim): <https://github.com/dennisdeh/backtrader-slim>
- Source Code Deep Dive (2025): <https://blog.csdn.net/u011091936/article/details/149385273>
