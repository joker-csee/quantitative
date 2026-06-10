"""Final consolidated report: compare all strategies."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import date
from data.downloader import DataDownloader
from data.calendar import TradeCalendar
from engine.loop import BacktestEngine, BacktestConfig
from engine.broker import SimulatedBroker
from engine.executor import OrderExecutor
from strategy.etf_rotation import ETFRotationStrategy
from strategy.dual_ma import DualMAStrategy
from strategy.base import EqualWeightSizer
from config.costs import DEFAULT_COST
from risk.manager import RiskManager, RiskConfig


def run_strategy(name, strategy, sizer, data_map, config, risk_config):
    print(f"\n{'='*60}")
    print(f"  Running: {name}")
    print(f"{'='*60}")
    risk_mgr = RiskManager(risk_config, initial_equity=config.initial_capital)
    cal = TradeCalendar()
    engine = BacktestEngine(calendar=cal, broker=SimulatedBroker(seed=42),
                             executor=OrderExecutor(DEFAULT_COST))
    result = engine.run(strategy, sizer, data_map, config, risk_manager=risk_mgr)
    m = result.metrics
    print(f"  Return={m['total_return']:.2%}  Ann={m['annual_return']:.2%}  "
          f"Sharpe={m['sharpe_ratio']:.2f}  Sortino={m['sortino_ratio']:.2f}  "
          f"MaxDD={m['max_drawdown']:.2%}  WinRate={m['win_rate']:.2%}  "
          f"PF={m['profit_factor']:.2f}  Trades={m['total_trades']}")
    return result


def main():
    print("=" * 70)
    print("  FINAL CONSOLIDATED BACKTEST REPORT")
    print("  Period: 2022-2024  |  Capital: 100,000 CNY")
    print("=" * 70)

    dl = DataDownloader()

    # ---- Load Data ----
    print("\n[Loading data...]")
    etf_codes = [
        "510300", "510500", "159915", "588000", "510050",
        "512880", "512480", "159995", "515790",
        "512010", "159928", "512690", "512660", "512800",
        "510880", "512100",
    ]
    data_map = {}
    for c in etf_codes:
        df = dl.download_etf_daily(c, start="20200101", end="20250601")
        if len(df) > 200:
            data_map[c] = df
    print(f"  {len(data_map)} ETFs loaded")

    base_config = BacktestConfig(
        initial_capital=100_000.0,
        start_date=date(2022, 1, 1),
        end_date=date(2024, 12, 31),
        max_positions=3,
        rebalance_freq="friday",
    )

    results = {}

    # ---- Strategy 1: ETF Momentum Rotation ----
    s1 = ETFRotationStrategy(
        etf_codes=list(data_map.keys()), top_n=3,
        weight_scheme="equal",
    )
    sz1 = EqualWeightSizer(max_weight=0.35, max_positions=3)
    rc1 = RiskConfig(
        max_portfolio_drawdown=0.25,
        max_single_position_pct=0.40,
        fixed_stop_pct=0.15, trailing_stop_pct=0.20,
        time_stop_days=60, profit_take_pct=0.50,
    )
    results["ETF Momentum"] = run_strategy(
        "ETF Momentum Rotation", s1, sz1, data_map, base_config, rc1
    )

    # ---- Strategy 2: Dual MA on HS300 ETF ----
    s2 = DualMAStrategy(symbols=["510300"], ma_fast=5, ma_slow=20, use_weekly=True)
    sz2 = EqualWeightSizer(max_weight=1.0, max_positions=1)
    rc2 = RiskConfig(
        max_portfolio_drawdown=0.25,
        max_single_position_pct=1.0,
        fixed_stop_pct=0.15, trailing_stop_pct=0.20,
        time_stop_days=200, profit_take_pct=1.0,
    )
    dm_config = BacktestConfig(
        initial_capital=100_000.0,
        start_date=date(2022, 1, 1),
        end_date=date(2024, 12, 31),
        max_positions=1,
        rebalance_freq="weekly",
    )
    # Dual MA only needs 510300
    results["Dual MA (Weekly)"] = run_strategy(
        "Dual MA Crossover (HS300)", s2, sz2,
        {"510300": data_map["510300"]}, dm_config, rc2
    )

    # ---- Strategy 3: Buy & Hold HS300 (benchmark) ----
    print(f"\n{'='*60}")
    print(f"  Benchmark: Buy & Hold HS300 ETF")
    print(f"{'='*60}")
    hs300 = data_map["510300"]
    hs300 = hs300[(hs300["date"] >= "2022-01-01") & (hs300["date"] <= "2024-12-31")]
    if len(hs300) > 0:
        bh_start = hs300["close"].iloc[0]
        bh_end = hs300["close"].iloc[-1]
        bh_ret = bh_end / bh_start - 1
        bh_years = 3.0
        bh_ann = (1 + bh_ret) ** (1/bh_years) - 1
        print(f"  Start: {bh_start:.2f}  End: {bh_end:.2f}")
        print(f"  Total Return: {bh_ret:.2%}  Annual: {bh_ann:.2%}")
    else:
        bh_ret = 0.0
        print("  No data")

    # ---- Summary Table ----
    print(f"\n{'='*70}")
    print("  STRATEGY COMPARISON SUMMARY")
    print(f"{'='*70}")
    print(f"{'Strategy':<30s} {'Return':>8s} {'Annual':>8s} {'Sharpe':>7s} "
          f"{'Sortino':>7s} {'MaxDD':>8s} {'WinRate':>8s} {'PF':>7s}")
    print("-" * 70)

    for name, r in results.items():
        m = r.metrics
        print(f"{name:<30s} {m['total_return']:>7.2%} {m['annual_return']:>7.2%} "
              f"{m['sharpe_ratio']:>6.2f} {m['sortino_ratio']:>6.2f} "
              f"{m['max_drawdown']:>7.2%} {m['win_rate']:>7.2%} "
              f"{m['profit_factor']:>6.2f}")

    print(f"{'Buy & Hold HS300':<30s} {bh_ret:>7.2%} {bh_ann:>7.2%}")
    print("-" * 70)

    print("\nDone.")


if __name__ == "__main__":
    main()
