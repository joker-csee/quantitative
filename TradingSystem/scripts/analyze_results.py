"""Comprehensive backtest analysis and reporting."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from datetime import date

from data.downloader import DataDownloader
from data.calendar import TradeCalendar
from engine.loop import BacktestEngine, BacktestConfig
from engine.broker import SimulatedBroker
from engine.executor import OrderExecutor
from strategy.etf_rotation import ETFRotationStrategy, compute_etf_momentum_table
from strategy.base import EqualWeightSizer
from config.costs import DEFAULT_COST
from config.universe import ETF_NAMES


def run():
    dl = DataDownloader()
    cal = TradeCalendar()

    codes = [
        "510300", "510500", "159915", "588000", "510050",
        "512880", "512480", "159995", "515790",
        "512010", "159928", "512690", "512660", "512800",
        "510880", "512100",
    ]

    print("Downloading ETF data...")
    data_map = {}
    for c in codes:
        df = dl.download_etf_daily(c, start="20200101", end="20250601")
        if len(df) > 200:
            data_map[c] = df
    print(f"  {len(data_map)} ETFs loaded\n")

    # ---- Run backtest ----
    engine = BacktestEngine(calendar=cal, broker=SimulatedBroker(seed=42),
                             executor=OrderExecutor(DEFAULT_COST))
    strategy = ETFRotationStrategy(etf_codes=list(data_map.keys()), top_n=3)
    sizer = EqualWeightSizer(max_weight=0.35, max_positions=3)
    config = BacktestConfig(
        start_date=date(2022, 1, 1), end_date=date(2024, 12, 31),
        max_positions=3, rebalance_freq="friday",
    )
    result = engine.run(strategy, sizer, data_map, config)

    eq = result.equity_curve
    tl = result.trade_log
    m = result.metrics

    # ---- DETAILED REPORT ----

    print("=" * 70)
    print("  ETF MOMENTUM ROTATION — COMPREHENSIVE BACKTEST REPORT")
    print("=" * 70)
    d0, d1 = eq.iloc[0]['date'], eq.iloc[-1]['date']
    print(f"  Period: {d0} → {d1}")
    print(f"  Trading Days: {len(eq)}  |  Universe: {len(data_map)} ETFs  |  Top-3 Weekly")
    print()

    # 1. PERFORMANCE
    print("─── 1. PERFORMANCE METRICS ───")
    print(f"  Initial Capital:     ¥{config.initial_capital:,.0f}")
    print(f"  Final Equity:        ¥{m['final_equity']:,.2f}")
    print(f"  Total Return:        {m['total_return']:.2%}")
    print(f"  Annual Return:       {m['annual_return']:.2%}")
    print(f"  Annual Volatility:   {m['annual_volatility']:.2%}")
    print(f"  Sharpe Ratio:        {m['sharpe_ratio']:.2f}")
    print(f"  Sortino Ratio:       {m['sortino_ratio']:.2f}")
    print(f"  Calmar Ratio:        {m['calmar_ratio']:.2f}")
    print(f"  Max Drawdown:        {m['max_drawdown']:.2%}")
    print(f"  Max DD Duration:     {_max_dd_duration(eq)} days")

    # 2. TRADE ANALYSIS
    print("\n─── 2. TRADE ANALYSIS ───")
    print(f"  Total Trades:        {m['total_trades']}")
    print(f"  Win Rate:            {m['win_rate']:.2%}")
    print(f"  Avg Win:             ¥{m['avg_win']:,.2f}")
    print(f"  Avg Loss:            ¥{m['avg_loss']:,.2f}")
    print(f"  Profit Factor:       {m['profit_factor']:.2f}")
    print(f"  Avg Holding Days:    {m['avg_holding_days']:.1f}")

    if not tl.empty:
        print(f"\n  Best Trade:  {tl.iloc[tl['net_pnl'].idxmax()]['symbol']} "
              f"¥{tl['net_pnl'].max():,.0f} ({tl['net_pnl_pct'].max():.1%})")
        print(f"  Worst Trade: {tl.iloc[tl['net_pnl'].idxmin()]['symbol']} "
              f"¥{tl['net_pnl'].min():,.0f} ({tl['net_pnl_pct'].min():.1%})")

    # 3. YEARLY BREAKDOWN
    print("\n─── 3. YEARLY BREAKDOWN ───")
    eq["year"] = eq["date"].apply(lambda d: d.year if hasattr(d, 'year') else pd.Timestamp(d).year)
    for yr, grp in eq.groupby("year"):
        yr_ret = (grp["total_equity"].iloc[-1] / grp["total_equity"].iloc[0] - 1)
        yr_dd = grp["drawdown"].min()
        yr_vol = grp["daily_return"].std() * np.sqrt(252)
        print(f"  {yr}:  Return {yr_ret:>8.2%}  MaxDD {yr_dd:>8.2%}  Vol {yr_vol:>7.2%}")

    # 4. MONTHLY HEATMAP (text-based)
    print("\n─── 4. MONTHLY RETURNS ───")
    dates = pd.to_datetime(eq["date"])
    eq["month"] = dates.dt.month
    eq["year_month"] = dates.dt.to_period("M")
    monthly = eq.groupby("year_month").agg(
        start_equity=("total_equity", "first"),
        end_equity=("total_equity", "last"),
    )
    monthly["return"] = monthly["end_equity"] / monthly["start_equity"] - 1

    pos_months = (monthly["return"] > 0).sum()
    print(f"  Positive Months: {pos_months}/{len(monthly)} "
          f"({pos_months/len(monthly):.1%})")
    print(f"  Best Month:  {monthly['return'].idxmax()}  "
          f"({monthly['return'].max():.2%})")
    print(f"  Worst Month: {monthly['return'].idxmin()}  "
          f"({monthly['return'].min():.2%})")

    # 5. ETF SELECTION ANALYSIS
    print("\n─── 5. ETF SELECTION FREQUENCY ───")
    if not tl.empty:
        symbol_counts = tl["symbol"].value_counts()
        for sym in symbol_counts.head(10).index:
            name = ETF_NAMES.get(sym, sym)
            count = symbol_counts[sym]
            avg_ret = tl[tl["symbol"] == sym]["net_pnl_pct"].mean()
            print(f"  {sym} {name:<12s}: {count:>4d} trades, avg return {avg_ret:>7.2%}")

    # 6. CURRENT MOMENTUM (as of end date)
    print("\n─── 6. MOMENTUM TABLE (as of 2024-12-31) ───")
    mom = compute_etf_momentum_table(data_map, date(2024, 12, 31),
                                      etf_codes=list(data_map.keys()))
    for _, row in mom.head(5).iterrows():
        print(f"  {row['code']} {row['name']:<12s}: "
              f"score={row['score']:>7.3f}  "
              f"20d={row['ret_20']:.2%}  60d={row['ret_60']:.2%}  "
              f"120d={row['ret_120']:.2%}")

    print("\n" + "=" * 70)
    print("  Analysis complete.")
    print("=" * 70)


def _max_dd_duration(eq: pd.DataFrame) -> int:
    """Approximate max drawdown duration in trading days."""
    peak_idx = 0
    max_duration = 0
    for i in range(1, len(eq)):
        if eq["total_equity"].iloc[i] >= eq["total_equity"].iloc[peak_idx]:
            peak_idx = i
        else:
            duration = i - peak_idx
            if duration > max_duration:
                max_duration = duration
    return max_duration


if __name__ == "__main__":
    run()
