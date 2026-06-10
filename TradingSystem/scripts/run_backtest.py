"""Run ETF rotation backtest with real A-share ETF data."""

import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import date

from data.downloader import DataDownloader
from data.calendar import TradeCalendar
from engine.loop import BacktestEngine, BacktestConfig
from engine.broker import SimulatedBroker
from engine.executor import OrderExecutor
from strategy.etf_rotation import ETFRotationStrategy
from strategy.base import EqualWeightSizer
from config.costs import DEFAULT_COST
from risk.manager import RiskManager, RiskConfig


def main():
    print("=" * 60)
    print("A-SHARE ETF ROTATION BACKTEST")
    print("=" * 60)

    # 1. Download ETF data
    etf_codes = [
        "510300", "510500", "159915", "588000", "510050",  # broad
        "512880", "512480", "159995", "515790",             # sector
        "512010", "159928", "512690", "512660", "512800",   # sector
        "510880", "512100",                                  # style/broad
    ]

    print("\n[1/4] Downloading ETF data...")
    dl = DataDownloader()
    data_map = {}
    for code in etf_codes:
        try:
            df = dl.download_etf_daily(code, start="20200101", end="20250601", force=True)
            if len(df) > 60:
                data_map[code] = df
                print(f"  {code}: {len(df)} rows")
        except Exception as e:
            print(f"  {code}: SKIP ({e})")

    if len(data_map) < 3:
        print("ERROR: Not enough ETF data downloaded.")
        return

    print(f"\n  Downloaded {len(data_map)} ETFs")

    # 2. Set up engine
    print("\n[2/4] Setting up backtest engine...")
    cal = TradeCalendar()
    broker = SimulatedBroker(seed=42)
    executor = OrderExecutor(DEFAULT_COST)
    engine = BacktestEngine(calendar=cal, broker=broker, executor=executor)

    # 3. Set up strategy
    print("\n[3/4] Configuring strategy...")
    strategy = ETFRotationStrategy(
        etf_codes=list(data_map.keys()),
        lookback_short=20,
        lookback_medium=60,
        lookback_long=120,
        vol_window=60,
        top_n=3,
        risk_off_threshold=0.0,
        weight_scheme="equal",
    )
    sizer = EqualWeightSizer(max_weight=0.35, max_positions=3)

    config = BacktestConfig(
        initial_capital=100_000.0,
        start_date=date(2022, 1, 1),
        end_date=date(2024, 12, 31),
        max_positions=3,
        rebalance_freq="friday",  # Weekly rebalance on Fridays
    )

    # 4. Run backtest with risk management
    print("\n[4/4] Running backtest with risk management...")
    # Trend-following: wider stops to let winners run
    risk_mgr = RiskManager(RiskConfig(
        max_portfolio_drawdown=0.25,
        max_single_position_pct=0.40,
        max_total_positions=5,
        fixed_stop_pct=0.15,
        trailing_stop_pct=0.20,
        time_stop_days=60,
        profit_take_pct=0.50,
    ), initial_equity=config.initial_capital)
    result = engine.run(strategy, sizer, data_map, config,
                        risk_manager=risk_mgr)

    # 5. Print results
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    m = result.metrics
    print(f"  Total Return:    {m.get('total_return', 0):>10.2%}")
    print(f"  Annual Return:   {m.get('annual_return', 0):>10.2%}")
    print(f"  Annual Vol:      {m.get('annual_volatility', 0):>10.2%}")
    print(f"  Sharpe Ratio:    {m.get('sharpe_ratio', 0):>10.2f}")
    print(f"  Sortino Ratio:   {m.get('sortino_ratio', 0):>10.2f}")
    print(f"  Max Drawdown:    {m.get('max_drawdown', 0):>10.2%}")
    print(f"  Calmar Ratio:    {m.get('calmar_ratio', 0):>10.2f}")
    print(f"  Total Trades:    {m.get('total_trades', 0):>10.0f}")
    print(f"  Win Rate:        {m.get('win_rate', 0):>10.2%}")
    print(f"  Avg Win:         {m.get('avg_win', 0):>10.2f}")
    print(f"  Avg Loss:        {m.get('avg_loss', 0):>10.2f}")
    print(f"  Profit Factor:   {m.get('profit_factor', 0):>10.2f}")
    print(f"  Avg Hold Days:   {m.get('avg_holding_days', 0):>10.1f}")
    print(f"  Final Equity:    {m.get('final_equity', 0):>10.2f}")
    print(f"  Total PnL:       {m.get('total_net_pnl', 0):>10.2f}")

    # Equity curve preview
    eq = result.equity_curve
    if not eq.empty:
        print(f"\n  Equity curve: {len(eq)} trading days")
        print(f"  Start: {eq.iloc[0]['date']}  Equity: {eq.iloc[0]['total_equity']:,.0f}")
        print(f"  End:   {eq.iloc[-1]['date']}  Equity: {eq.iloc[-1]['total_equity']:,.0f}")

    # Trade log preview
    tl = result.trade_log
    if not tl.empty:
        print(f"\n  Trade log: {len(tl)} trades")
        print(f"  Best trade:  {tl['net_pnl_pct'].max():.2%}")
        print(f"  Worst trade: {tl['net_pnl_pct'].min():.2%}")

    print("\nDone.")


if __name__ == "__main__":
    main()
