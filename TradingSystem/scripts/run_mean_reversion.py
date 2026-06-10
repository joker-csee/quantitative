"""Run mean reversion backtest on HS300 stocks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from datetime import date
from data.downloader import DataDownloader
from data.calendar import TradeCalendar
from data.cleaner import DataCleaner
from engine.loop import BacktestEngine, BacktestConfig
from engine.broker import SimulatedBroker
from engine.executor import OrderExecutor
from strategy.mean_reversion import MeanReversionStrategy
from strategy.base import EqualWeightSizer
from config.costs import DEFAULT_COST
from risk.manager import RiskManager, RiskConfig


def main():
    print("=" * 60)
    print("MEAN REVERSION BACKTEST (HS300)")
    print("=" * 60)

    dl = DataDownloader()
    cal = TradeCalendar()

    # Download HS300 components
    print("\n[1/3] Downloading HS300 stock data...")
    try:
        hs300 = dl.download_index_components("000300")
    except Exception:
        # Fallback: use a curated list of liquid large-caps
        hs300 = [
            "600519", "000858", "000001", "600036", "601318",
            "600276", "000333", "600900", "601166", "000002",
            "600030", "601012", "600887", "000568", "600809",
            "002415", "000725", "601888", "600585", "000651",
        ]
        print(f"  Using fallback list: {len(hs300)} stocks")
    print(f"  Universe: {len(hs300)} stocks")

    # Download subset for speed (HS300 most liquid large-caps)
    stock_subset = hs300[:30]
    print(f"  Downloading {len(stock_subset)} stocks...")
    data_map = {}
    for i, sym in enumerate(stock_subset):
        try:
            df = dl.download_daily_kline(sym, start="20200101", end="20250601")
            if len(df) > 200:
                data_map[sym] = df
        except Exception:
            pass
        if (i + 1) % 10 == 0:
            print(f"    {i+1}/{len(stock_subset)} ({len(data_map)} ok)")

    print(f"  Downloaded {len(data_map)} stocks")

    if len(data_map) < 5:
        print("Not enough data. Aborting.")
        return

    # Set up engine
    print("\n[2/3] Setting up engine...")
    engine = BacktestEngine(
        calendar=cal,
        broker=SimulatedBroker(seed=42),
        executor=OrderExecutor(DEFAULT_COST),
    )

    strategy = MeanReversionStrategy(
        symbols=list(data_map.keys()),
        rsi_period=14,
        rsi_oversold=30.0,
        rsi_exit=50.0,
        bb_period=20,
        bb_std=2.0,
        max_hold_days=10,
        stop_loss=-0.05,
        max_positions=10,
        position_weight=0.05,
    )
    sizer = EqualWeightSizer(max_weight=0.10, max_positions=10)

    risk_mgr = RiskManager(RiskConfig(
        max_portfolio_drawdown=0.20,
        max_single_position_pct=0.10,
        fixed_stop_pct=0.05,
        trailing_stop_pct=0.08,
        time_stop_days=10,
        profit_take_pct=0.15,
    ), initial_equity=100_000.0)

    config = BacktestConfig(
        initial_capital=100_000.0,
        start_date=date(2022, 1, 1),
        end_date=date(2024, 12, 31),
        max_positions=10,
        rebalance_freq="daily",
    )

    # Run
    print("\n[3/3] Running backtest...")
    result = engine.run(strategy, sizer, data_map, config, risk_manager=risk_mgr)

    # Results
    m = result.metrics
    print("\n" + "=" * 60)
    print("MEAN REVERSION RESULTS")
    print("=" * 60)
    print(f"  Total Return:    {m['total_return']:>10.2%}")
    print(f"  Annual Return:   {m['annual_return']:>10.2%}")
    print(f"  Sharpe:          {m['sharpe_ratio']:>10.2f}")
    print(f"  Sortino:         {m['sortino_ratio']:>10.2f}")
    print(f"  Max Drawdown:    {m['max_drawdown']:>10.2%}")
    print(f"  Total Trades:    {m['total_trades']:>10.0f}")
    print(f"  Win Rate:        {m['win_rate']:>10.2%}")
    print(f"  Avg Win:         {m['avg_win']:>10.2f}")
    print(f"  Avg Loss:        {m['avg_loss']:>10.2f}")
    print(f"  Profit Factor:   {m['profit_factor']:>10.2f}")
    print(f"  Avg Hold Days:   {m['avg_holding_days']:>10.1f}")

    tl = result.trade_log
    if not tl.empty:
        print(f"\n  Best:  {tl.iloc[tl['net_pnl'].idxmax()]['symbol']} "
              f"¥{tl['net_pnl'].max():,.0f}")
        print(f"  Worst: {tl.iloc[tl['net_pnl'].idxmin()]['symbol']} "
              f"¥{tl['net_pnl'].min():,.0f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
