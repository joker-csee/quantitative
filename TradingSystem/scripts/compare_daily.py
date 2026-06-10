"""Compare daily mean-reversion + weekly momentum vs weekly-only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import date
import numpy as np
import pandas as pd
from data.downloader import DataDownloader
from data.calendar import TradeCalendar
from engine.loop import BacktestEngine, BacktestConfig
from engine.broker import SimulatedBroker
from engine.executor import OrderExecutor
from strategy.adaptive import AdaptiveStrategy
from strategy.daily_reversal import DailyReversalStrategy
from strategy.rsi2_daily import RSI2DailyStrategy
from strategy.base import EqualWeightSizer
from config.costs import DEFAULT_COST
from risk.manager import RiskManager, RiskConfig


def run_backtest(name, strategy, sizer, data_map, config, risk_cfg):
    engine = BacktestEngine(calendar=TradeCalendar(), broker=SimulatedBroker(seed=42),
                             executor=OrderExecutor(DEFAULT_COST))
    rm = RiskManager(risk_cfg, initial_equity=config.initial_capital)
    r = engine.run(strategy, sizer, data_map, config, risk_manager=rm)
    return r.metrics, r.equity_curve, r.trade_log



def main():
    dl = DataDownloader()
    eq_codes = [
        "510300", "510500", "159915", "588000", "510050",
        "512880", "512480", "159995", "515790",
        "512010", "159928", "512690", "512660", "512800",
        "510880", "512100",
    ]
    bond_codes = ["511010", "511260", "511880"]
    data_map = {}
    for c in eq_codes + bond_codes:
        df = dl.download_etf_daily(c, start="20200101", end="20250601")
        if len(df) > 200:
            data_map[c] = df
    print(f"Universe: {len(data_map)} ETFs")

    # === WEEKLY STRATEGY (baseline) ===
    weekly_cfg = BacktestConfig(
        start_date=date(2022, 1, 1), end_date=date(2024, 12, 31),
        max_positions=3, rebalance_freq="friday",
        initial_capital=70_000,  # 70% of capital
    )
    rc_weekly = RiskConfig(max_portfolio_drawdown=0.30, max_single_position_pct=0.40,
                           fixed_stop_pct=0.20, trailing_stop_pct=0.25, time_stop_days=80)

    weekly_s = AdaptiveStrategy(
        equity_etfs=eq_codes, bond_etfs=bond_codes,
        market_index="510300", ma_period=40,
        lookback_short=10, lookback_medium=40, lookback_long=80,
        top_n=3, oversold_threshold=-0.03,
    )

    print("\n[1/3] Running weekly AdaptiveStrategy (70% capital)...")
    w_m, w_eq, w_tl = run_backtest(
        "Weekly MA40", weekly_s, EqualWeightSizer(max_weight=0.35, max_positions=3),
        data_map, weekly_cfg, rc_weekly,
    )

    # === DAILY STRATEGY ===
    daily_cfg = BacktestConfig(
        start_date=date(2022, 1, 1), end_date=date(2024, 12, 31),
        max_positions=5, rebalance_freq="daily",
        initial_capital=30_000,  # 30% of capital
    )
    rc_daily = RiskConfig(max_portfolio_drawdown=0.30, max_single_position_pct=0.10,
                          fixed_stop_pct=0.02, trailing_stop_pct=0.03, time_stop_days=5)

    daily_s = DailyReversalStrategy(
        symbols=eq_codes,
        drop_threshold_3d=-0.03, drop_threshold_5d=-0.05,
        rsi_oversold=30.0, bb_period=20, bb_std=2.0,
        target_profit=0.02, stop_loss=-0.02, max_hold_days=5,
        max_positions=5, position_pct=0.05, max_total_exposure=0.25,
        min_market_deviation=-0.10,
    )

    print("[2/3] Running daily Mean-Reversion strategy (30% capital)...")
    d_m, d_eq, d_tl = run_backtest(
        "Daily Reversal", daily_s, EqualWeightSizer(max_weight=0.06, max_positions=5),
        data_map, daily_cfg, rc_daily,
    )

    # === COMBINED ===
    print("[3/3] Combining results...")
    # Align equity curves by date and sum
    w_eq_indexed = w_eq.set_index("date") if not w_eq.empty else pd.DataFrame()
    d_eq_indexed = d_eq.set_index("date") if not d_eq.empty else pd.DataFrame()

    if not w_eq_indexed.empty and not d_eq_indexed.empty:
        combined = pd.DataFrame(index=w_eq_indexed.index)
        combined["weekly_equity"] = w_eq_indexed["total_equity"]
        combined["daily_equity"] = d_eq_indexed["total_equity"].reindex(
            w_eq_indexed.index, method="ffill"
        ).fillna(30_000)
        combined["total_equity"] = combined["weekly_equity"] + combined["daily_equity"] - 30_000
        combined["weekly_ret"] = combined["weekly_equity"].pct_change()
        combined["daily_ret"] = combined["daily_equity"].pct_change()
        combined["total_ret"] = combined["total_equity"].pct_change()

        # Metrics for combined
        total_ret = combined["total_equity"].iloc[-1] / 100_000 - 1
        total_rets = combined["total_ret"].dropna()
        ann_ret = (1 + total_ret) ** (252 / len(total_rets)) - 1
        ann_vol = total_rets.std() * np.sqrt(252)
        sharpe = (total_rets.mean() / total_rets.std()) * np.sqrt(252) if total_rets.std() > 0 else 0
        downside = total_rets[total_rets < 0]
        sortino = (total_rets.mean() / downside.std()) * np.sqrt(252) if len(downside) > 0 and downside.std() > 0 else 0
        peak = combined["total_equity"].cummax()
        dd = (combined["total_equity"] - peak) / peak
        max_dd = dd.min()

        # Trade counts
        weekly_trades = len(w_tl) if not w_tl.empty else 0
        daily_trades = len(d_tl) if not d_tl.empty else 0
        weekly_wr = (w_tl["net_pnl"] > 0).mean() if not w_tl.empty and "net_pnl" in w_tl.columns else 0
        daily_wr = (d_tl["net_pnl"] > 0).mean() if not d_tl.empty and "net_pnl" in d_tl.columns else 0

        # Yearly breakdown
        combined["year"] = combined.index.map(lambda d: d.year if hasattr(d, "year") else pd.Timestamp(d).year)

        # Print
        print(f"\n{'='*80}")
        print(f"  COMBINED STRATEGY — Weekly Momentum + Daily Mean-Reversion")
        print(f"  Period: 2022-2024 | Capital: 100,000 CNY (70k weekly + 30k daily)")
        print(f"{'='*80}")
        print(f"\n{'Strategy':<30s} {'Return':>10s} {'Sharpe':>8s} {'Sortino':>8s} {'MaxDD':>8s} {'Trades':>7s} {'WinRate':>8s}")
        print("-" * 85)
        print(f"{'Weekly MA40 (70%)':<30s} {w_m['total_return']:>9.2%} {w_m['sharpe_ratio']:>7.2f} "
              f"{w_m['sortino_ratio']:>7.2f} {w_m['max_drawdown']:>7.2%} {weekly_trades:>7.0f} {weekly_wr:>7.2%}")
        print(f"{'Daily Reversal (30%)':<30s} {d_m['total_return']:>9.2%} {d_m['sharpe_ratio']:>7.2f} "
              f"{d_m['sortino_ratio']:>7.2f} {d_m['max_drawdown']:>7.2%} {daily_trades:>7.0f} {daily_wr:>7.2%}")
        print(f"{'COMBINED':<30s} {total_ret:>9.2%} {sharpe:>7.2f} {sortino:>7.2f} "
              f"{max_dd:>7.2%} {weekly_trades+daily_trades:>7.0f}")

        print(f"\n  Yearly Breakdown (Combined):")
        for yr, grp in combined.groupby("year"):
            yr_ret = grp["total_equity"].iloc[-1] / grp["total_equity"].iloc[0] - 1
            yr_dd = (grp["total_equity"] - grp["total_equity"].cummax()).min() / grp["total_equity"].cummax().max()
            w_ret = grp["weekly_equity"].iloc[-1] / grp["weekly_equity"].iloc[0] - 1
            d_ret = grp["daily_equity"].iloc[-1] / grp["daily_equity"].iloc[0] - 1
            print(f"    {yr}: Total={yr_ret:>7.2%}  Weekly={w_ret:>7.2%}  Daily={d_ret:>7.2%}  MaxDD={yr_dd:>7.2%}")

        # Correlation
        common = combined.dropna(subset=["weekly_ret", "daily_ret"])
        corr = common["weekly_ret"].corr(common["daily_ret"])
        print(f"\n  Weekly-Daily Return Correlation: {corr:.3f}")
        print(f"  (Lower correlation = better diversification)")

        # Benchmarks
        print(f"\n  HS300 B&H: -19.40%")
        print(f"  Weekly-only (100k): +{(w_m['total_return'] * 70/100 + 0 * 30/100):.2%}")
        print(f"  Combined: {total_ret:.2%}")

        if total_ret > w_m["total_return"]:
            delta = total_ret - w_m["total_return"]
            print(f"\n  ★ Daily strategy adds +{delta:.2%} through diversification")
        else:
            print(f"\n  Daily strategy standalone: {d_m['total_return']:.2%}")

    else:
        print("Error: Empty equity curves")


if __name__ == "__main__":
    main()
