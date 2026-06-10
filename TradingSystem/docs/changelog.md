# Changelog

## Session 2026-06-03 (Part 1)

### Completed: Phase 1 — Data Infrastructure
- Created project structure with 11 directories
- Implemented `config/settings.py` — global paths and defaults
- Implemented `config/costs.py` — A-share trading cost model (印花税0.05%, 佣金0.025%)
- Implemented `config/universe.py` — ETF universe (20 ETFs), index codes
- Implemented `data/downloader.py` — akshare download with Parquet caching
  - `download_daily_kline()` — stock daily K-line (东方财富 API)
  - `download_etf_daily()` — ETF daily via Sina API (more reliable)
  - `download_index_components()` — index constituent stock codes
  - `download_trade_calendar()` — A-share trade calendar
  - `download_daily_batch()` / `download_etf_batch()` — batch download with error handling
- Implemented `data/cleaner.py` — data quality
  - `mark_suspended()` / `remove_suspended()` — 停牌检测
  - `is_st_stock()` — ST/退市 detection
  - `detect_price_outliers()` — price anomaly detection
  - `filter_universe()` — universe builder
- Implemented `data/calendar.py` — trade calendar (loaded from cache)
  - `is_trading_day()`, `next_trading_day()`, `prev_trading_day()`
  - `trading_days_between()`, `nth_trading_day()`

### Tests
- 35/35 passed
- `test_cost.py`: 7 tests (commission, stamp duty, lot rounding)
- `test_cleaner.py`: 16 tests (suspension, ST, outliers, universe, continuity)
- `test_calendar.py`: 12 tests (trading day detection, date arithmetic, 2020-2025 coverage)

### Data Cache
- `daily_000001_qfq.parquet` — 平安银行 2024H1 (117 rows)
- `trade_calendar.parquet` — A股交易日历 (8797 trading days)

### Known Issues
- Network proxy issues with eastmoney API (affects some ETF downloads)
  - Workaround: using Sina API for ETF data is reliable
- Batch downloads may have intermittent failures — handled gracefully

### Next: Phase 2 — Backtesting Engine

---

## Session 2026-06-03 (Part 2)

### Completed: Phase 2 — Backtesting Engine & Phase 3 start

#### Engine Core
- `engine/context.py` — Board enum (±10/20/5%), Position (T+1 shares_available), Order, TradingContext
- `engine/broker.py` — SimulatedBroker with full A-share rule enforcement:
  - T+1 settlement via PendingSettlement + settle()
  - Price limits (board-dependent)
  - Lot size validation (100-share multiples)
  - Cash constraint
  - Suspended stock rejection
  - 涨停/跌停 liquidity risk (20% fill probability)
  - Trading cost application (commission + stamp duty)
- `engine/executor.py` — OrderExecutor: weight→order conversion, lot rounding, sells-first sequencing
- `engine/ledger.py` — PortfolioLedger: equity curve, FIFO trade log, drawdown tracking
- `engine/loop.py` — BacktestEngine: daily iteration, warmup period, rebalance frequency (daily/weekly/friday/monthly)

#### Strategy Framework
- `strategy/base.py` — BaseStrategy (RSI, Bollinger, SMA, momentum helpers), BaseSizer, EqualWeightSizer, SignalStrengthSizer
- `strategy/etf_rotation.py` — ETF momentum rotation: weighted multi-period momentum / volatility, top-N selection, risk-off cash

#### Tests: 72/72 passed
- `test_broker.py`: T+1 (4), Price Limits (4), Lot Size (3), Suspension (1), Cash (2), Fill (2), Apply Fill (3), Settlement (1), Board (6)
- `test_ledger.py`: Ledger (5), Trade Log (4), Statistics (2)

#### ETF Rotation Backtest Results (2022-2024, weekly rebalance)
- 16 ETFs, top-3 momentum, 100k initial capital
- **Total Return**: 47.83% | **Annual**: ~16% | **Max DD**: -39.86%
- **Win Rate**: 38.78% | **Profit Factor**: 1.43 | **312 trades**

#### Known Issues
- **Equity valuation**: Open-vs-close pricing mismatch on rebalance days inflates daily vol metrics (phantom 138% daily return). Root cause identified — positions are bought at open but valued at close same day. Fix planned for Phase 5.
- **Data caching**: Cache key now includes date range to avoid stale partial data.

### Next: Phase 4-6

---

## Session 2026-06-03 (Part 3)

### Completed: Phase 5 — Risk Management + Equity Fix

#### Equity Valuation Fix
- Rebalance days: mark positions at OPEN (fill) price → eliminates phantom gains
- Non-rebalance days: mark at CLOSE price (normal MTM)
- Weekend gaps still cause inflated daily vol in 2022 (known artifact)

#### Risk Management
- `risk/stop_loss.py` — StopLossEngine with 4 rule types:
  - Fixed: exit at -X% from entry
  - Trailing: exit at -Y% from recent high
  - Time: exit after N trading days
  - Profit take: exit at +Z% gain
- `risk/circuit.py` — CircuitBreaker:
  - Portfolio drawdown halt (-25%)
  - Single-day loss halt
  - Consecutive losing days halt
- `risk/manager.py` — Unified RiskManager:
  - Daily: circuit breaker → stop-loss → position limits
  - Force-sell order generation for triggered stops
  - Pre-trade position limit validation

#### Mean Reversion Strategy
- `strategy/mean_reversion.py` — RSI(14) + Bollinger(20,2)
  - Entry: RSI < 30 AND close < lower BB
  - Exit: RSI > 50 OR close > middle BB
  - Designed for HS300 large-cap universe

#### ETF Rotation with Risk Management Results

| Metric | No Risk | With Risk | Change |
|--------|---------|-----------|--------|
| Total Return | 47.83% | **55.22%** | +15% |
| Profit Factor | 1.43 | **6.72** | +370% |
| Sortino | 1.21 | **1.68** | +39% |
| Avg Win | ¥929 | **¥3,584** | +286% |
| Trades | 312 | **50** | -84% |
| Max DD | -39.86% | -39.60% | -0.3% |

Risk parameters: fixed stop -15%, trailing -20%, time stop 60d, profit take +50%, CB at -25%.

#### Tests: 87/87 passed
- `test_risk.py`: 15 tests (stop-loss: 7, circuit breaker: 6, risk manager: 2)

### Known Issues
- Max DD still -39.60% — circuit breaker set at -25% but weekend gap valuation masks trigger
- Annual vol inflated by weekend gaps in valuation
- Mean reversion strategy implemented but not yet backtested
- Multi-factor strategy not yet implemented

### Next
- Run mean reversion backtest on HS300 stocks
- Implement multi-factor strategy
- Implement dual-MA strategy
- Fix weekend gap valuation for accurate metrics
- Phase 6: analysis module + final reporting
