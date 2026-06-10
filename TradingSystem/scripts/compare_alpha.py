"""Before/After comparison: Alpha-enhanced vs Original AdaptiveStrategy."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import date
import numpy as np
from data.downloader import DataDownloader
from data.calendar import TradeCalendar
from engine.loop import BacktestEngine, BacktestConfig
from engine.broker import SimulatedBroker
from engine.executor import OrderExecutor
from strategy.adaptive import AdaptiveStrategy
from strategy.alpha_enhanced import AlphaEnhancedStrategy
from strategy.base import EqualWeightSizer
from config.costs import DEFAULT_COST
from risk.manager import RiskManager, RiskConfig


def run(label, strategy, data_map, rc):
    cfg = BacktestConfig(start_date=date(2022, 1, 1), end_date=date(2024, 12, 31),
                         max_positions=3, rebalance_freq="friday")
    sz = EqualWeightSizer(max_weight=0.35, max_positions=3)
    engine = BacktestEngine(calendar=TradeCalendar(), broker=SimulatedBroker(seed=42),
                             executor=OrderExecutor(DEFAULT_COST))
    rm = RiskManager(rc, initial_equity=100_000)
    r = engine.run(strategy, sz, data_map, cfg, risk_manager=rm)
    return r.metrics, r.equity_curve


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
    print(f"Universe: {len(data_map)} ETFs ({len(eq_codes)} equity + {len(bond_codes)} bond)")

    rc = RiskConfig(max_portfolio_drawdown=0.30, max_single_position_pct=0.40,
                    fixed_stop_pct=0.20, trailing_stop_pct=0.25, time_stop_days=80)

    base_params = dict(
        equity_etfs=eq_codes, bond_etfs=bond_codes,
        market_index="510300", ma_period=60,
        lookback_short=10, lookback_medium=40, lookback_long=80,
        top_n=3, oversold_threshold=-0.03,
    )

    strategies = [
        ("ORIGINAL (无Alpha)", AdaptiveStrategy(**base_params)),
        ("ORIGINAL MA40", AdaptiveStrategy(**{**base_params, "ma_period": 40})),
        ("Alpha v2 MA60 (动态权重)", AlphaEnhancedStrategy(**base_params)),
        ("Alpha v2 MA40 (动态权重)", AlphaEnhancedStrategy(**{**base_params, "ma_period": 40})),
        ("Alpha v2 MA40 os-5%", AlphaEnhancedStrategy(**{**base_params, "ma_period": 40, "oversold_threshold": -0.05})),
    ]

    print(f"\n{'='*90}")
    print(f"  ALPHA INTEGRATION — BEFORE/AFTER COMPARISON")
    print(f"  Period: 2022-2024 | Capital: 100,000 CNY")
    print(f"{'='*90}")
    print(f"\n{'Strategy':<35s} {'Return':>8s} {'Annual':>8s} {'Sortino':>7s} "
          f"{'MaxDD':>8s} {'PF':>7s} {'WinRate':>8s} {'Trades':>7s} {'Alpha':>6s}")
    print("-" * 100)

    results = []
    orig_total_return = None
    for label, s in strategies:
        m, eq = run(label, s, data_map, rc)
        if orig_total_return is None:
            orig_total_return = m["total_return"]
        alpha = m["total_return"] - orig_total_return
        results.append((label, m, eq))

        print(f"{label:<35s} {m['total_return']:>7.2%} {m['annual_return']:>7.2%} "
              f"{m['sortino_ratio']:>6.2f} {m['max_drawdown']:>7.2%} "
              f"{m['profit_factor']:>6.2f} {m['win_rate']:>7.2%} "
              f"{m['total_trades']:>7.0f} {alpha:>+6.2%}")

    # Yearly breakdown for best
    best_label, best_m, best_eq = max(results, key=lambda x: x[1]["total_return"])
    _, orig_m, orig_eq = results[0]

    print(f"\n{'='*90}")
    print(f"  YEARLY BREAKDOWN")
    print(f"{'='*90}")

    for name, eq_df in [("ORIGINAL", orig_eq), (best_label, best_eq)]:
        eq_df = eq_df.copy()
        eq_df["year"] = eq_df["date"].apply(lambda d: d.year)
        print(f"\n  {name}:")
        for yr, grp in eq_df.groupby("year"):
            yr_ret = grp["total_equity"].iloc[-1] / grp["total_equity"].iloc[0] - 1
            yr_dd = grp["drawdown"].min()
            active = (grp["num_positions"] > 0).mean()
            print(f"    {yr}: Return={yr_ret:>8.2%}  MaxDD={yr_dd:>8.2%}  Active={active:.0%}")

    print(f"\n{'='*90}")
    print(f"  IMPROVEMENT SUMMARY")
    print(f"{'='*90}")
    ret_delta = best_m["total_return"] - orig_m["total_return"]
    dd_delta = abs(best_m["max_drawdown"]) - abs(orig_m["max_drawdown"])
    print(f"  Best: {best_label}")
    print(f"  Return improvement:  {ret_delta:+.2%}")
    print(f"  Drawdown change:     {dd_delta:+.2%}")
    print(f"  Sortino change:      {best_m['sortino_ratio'] - orig_m['sortino_ratio']:+.2f}")
    print(f"  PF change:           {best_m['profit_factor'] - orig_m['profit_factor']:+.2f}")
    print(f"  HS300 B&H: -19.40%")


if __name__ == "__main__":
    main()
