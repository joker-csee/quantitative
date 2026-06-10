"""Optimized backtest: vol-target sizing + bond ETFs + parameter grid search."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import date
import itertools

from data.downloader import DataDownloader
from data.calendar import TradeCalendar
from engine.loop import BacktestEngine, BacktestConfig
from engine.broker import SimulatedBroker
from engine.executor import OrderExecutor
from strategy.etf_rotation import ETFRotationStrategy
from strategy.base import EqualWeightSizer, VolTargetSizer
from config.costs import DEFAULT_COST
from risk.manager import RiskManager, RiskConfig


def run_one(name, strategy, sizer, data_map, config, risk_config):
    """Run a single backtest and return metrics dict."""
    cal = TradeCalendar()
    engine = BacktestEngine(
        calendar=cal, broker=SimulatedBroker(seed=42),
        executor=OrderExecutor(DEFAULT_COST)
    )
    risk_mgr = RiskManager(risk_config, initial_equity=config.initial_capital)
    result = engine.run(strategy, sizer, data_map, config, risk_manager=risk_mgr)
    m = result.metrics
    return {
        "name": name,
        "total_return": m["total_return"],
        "annual_return": m["annual_return"],
        "sharpe": m["sharpe_ratio"],
        "sortino": m["sortino_ratio"],
        "max_dd": m["max_drawdown"],
        "win_rate": m["win_rate"],
        "profit_factor": m["profit_factor"],
        "trades": m["total_trades"],
    }


def main():
    print("=" * 70)
    print("  OPTIMIZED BACKTEST — Vol Target + Bond ETFs + Grid Search")
    print("=" * 70)

    # ---- Load Data (expanded universe with bond ETFs) ----
    dl = DataDownloader()
    all_codes = [
        "510300", "510500", "159915", "588000", "510050", "512100",
        "512880", "512480", "159995", "515790",
        "512010", "159928", "512690", "512660", "512800",
        "510880", "511010", "511260", "511880",
        "513100", "513500",
    ]

    print("\n[1/3] Loading ETF data (incl. bond/money market)...")
    data_map = {}
    for c in all_codes:
        df = dl.download_etf_daily(c, start="20200101", end="20250601")
        if len(df) > 200:
            data_map[c] = df
            print(f"  {c}: {len(df)} rows")
    print(f"  Total: {len(data_map)} ETFs")

    eq_codes = [c for c in data_map if c not in ("511010", "511260", "511880")]
    bond_codes = [c for c in data_map if c in ("511010", "511260", "511880")]
    print(f"  Equity: {len(eq_codes)}, Bond/MM: {len(bond_codes)}")

    base_config = BacktestConfig(
        initial_capital=100_000.0,
        start_date=date(2022, 1, 1),
        end_date=date(2024, 12, 31),
        max_positions=3,
        rebalance_freq="friday",
    )

    # Risk config — tighter circuit breaker
    risk_cfg = RiskConfig(
        max_portfolio_drawdown=0.20,   # Tighter CB at -20%
        max_daily_loss=0.05,
        max_single_position_pct=0.40,
        max_total_positions=5,
        fixed_stop_pct=0.15,
        trailing_stop_pct=0.20,
        time_stop_days=60,
        profit_take_pct=0.50,
    )

    # ---- Experiment 1: Sizer comparison ----
    print("\n" + "=" * 70)
    print("  EXPERIMENT 1: Position Sizing Comparison")
    print("=" * 70)

    e1_results = []

    # Baseline: equal weight
    s1 = ETFRotationStrategy(etf_codes=eq_codes, top_n=3)
    r1 = run_one("Equal Weight", s1, EqualWeightSizer(max_weight=0.35, max_positions=3),
                 data_map, base_config, risk_cfg)
    e1_results.append(r1)

    # Vol-targeted: equity only
    s2 = ETFRotationStrategy(etf_codes=eq_codes, top_n=3)
    r2 = run_one("Vol Target (equity only)", s2,
                 VolTargetSizer(target_vol=0.15, max_weight=0.40, max_positions=3),
                 data_map, base_config, risk_cfg)
    e1_results.append(r2)

    # Equal weight + bond ETFs
    s3 = ETFRotationStrategy(etf_codes=list(data_map.keys()), top_n=3)
    r3 = run_one("Equal + Bond ETFs", s3, EqualWeightSizer(max_weight=0.35, max_positions=3),
                 data_map, base_config, risk_cfg)
    e1_results.append(r3)

    # Vol-targeted + bond ETFs
    s4 = ETFRotationStrategy(etf_codes=list(data_map.keys()), top_n=3)
    r4 = run_one("Vol Target + Bond ETFs", s4,
                 VolTargetSizer(target_vol=0.15, max_weight=0.40, max_positions=3),
                 data_map, base_config, risk_cfg)
    e1_results.append(r4)

    # Print comparison
    print(f"\n{'Config':<30s} {'Return':>8s} {'Sharpe':>7s} {'Sortino':>7s} "
          f"{'MaxDD':>8s} {'PF':>7s} {'Trades':>7s}")
    print("-" * 75)
    for r in e1_results:
        print(f"{r['name']:<30s} {r['total_return']:>7.2%} {r['sharpe']:>6.2f} "
              f"{r['sortino']:>6.2f} {r['max_dd']:>7.2%} {r['profit_factor']:>6.2f} "
              f"{r['trades']:>7.0f}")

    # ---- Experiment 2: Grid Search (Equal + Bond baseline) ----
    print("\n" + "=" * 70)
    print("  EXPERIMENT 2: Parameter Grid Search (Equal + Bond)")
    print("=" * 70)

    lookback_combos = [
        (20, 60, 120),   # baseline
        (10, 40, 80),    # shorter
        (30, 90, 180),   # longer
        (20, 60, 90),    # short medium
    ]
    top_ns = [2, 3, 4]

    best_result = None
    best_score = -999
    e2_results = []

    for (ls, lm, ll), tn in itertools.product(lookback_combos, top_ns):
        s = ETFRotationStrategy(
            etf_codes=list(data_map.keys()),
            lookback_short=ls, lookback_medium=lm, lookback_long=ll,
            top_n=tn, weight_scheme="equal",
        )
        sz = EqualWeightSizer(max_weight=1.0 / tn, max_positions=tn)
        r = run_one(f"({ls},{lm},{ll})_top{tn}", s, sz, data_map, base_config, risk_cfg)
        e2_results.append(r)

        # Score: Sortino ratio (rewards return per downside risk)
        score = r["sortino"]
        if score > best_score:
            best_score = score
            best_result = r

    # Print grid search top results
    e2_sorted = sorted(e2_results, key=lambda x: x["sortino"], reverse=True)
    print(f"\nTop 5 by Sortino ratio:")
    print(f"{'Config':<25s} {'Return':>8s} {'Sortino':>7s} {'MaxDD':>7s} {'PF':>7s}")
    print("-" * 60)
    for r in e2_sorted[:5]:
        print(f"{r['name']:<25s} {r['total_return']:>7.2%} {r['sortino']:>6.2f} "
              f"{r['max_dd']:>6.2%} {r['profit_factor']:>6.2f}")

    # ---- Best config summary ----
    print("\n" + "=" * 70)
    print("  BEST CONFIGURATION")
    print("=" * 70)
    print(f"  Config:    {best_result['name']}")
    print(f"  Return:    {best_result['total_return']:.2%}")
    print(f"  Sortino:   {best_result['sortino']:.2f}")
    print(f"  Max DD:    {best_result['max_dd']:.2%}")
    print(f"  PF:        {best_result['profit_factor']:.2f}")
    print(f"  Trades:    {best_result['trades']}")
    print(f"  Win Rate:  {best_result['win_rate']:.2%}")

    # Baseline comparison
    print(f"\n  vs Baseline (Equal, equity-only):")
    base = e1_results[0]
    dd_improve = abs(base["max_dd"]) - abs(best_result["max_dd"])
    ret_improve = best_result["total_return"] - base["total_return"]
    print(f"    Return Δ:  {ret_improve:+.2%}")
    print(f"    MaxDD Δ:   {dd_improve:+.2%}")
    print(f"    Sortino Δ: {best_result['sortino'] - base['sortino']:+.2f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
