"""Compare Original vs Upgraded strategy — full backtest with all improvements."""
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
from strategy.upgraded import UpgradedStrategy
from strategy.base import EqualWeightSizer
from config.costs import DEFAULT_COST
from risk.manager import RiskManager, RiskConfig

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

engine = BacktestEngine(
    calendar=TradeCalendar(), broker=SimulatedBroker(seed=42),
    executor=OrderExecutor(DEFAULT_COST))
cfg = BacktestConfig(
    start_date=date(2022, 1, 1), end_date=date(2024, 12, 31),
    max_positions=3, rebalance_freq="friday")
rc = RiskConfig(
    max_portfolio_drawdown=0.30, max_single_position_pct=0.40,
    fixed_stop_pct=0.20, trailing_stop_pct=0.25, time_stop_days=80)

base_params = dict(
    equity_etfs=eq_codes, bond_etfs=bond_codes,
    market_index="510300", top_n=3, oversold_threshold=-0.03)

print(f"\n{'='*85}")
print(f"  UPGRADED STRATEGY — Multi-Factor Ensemble + Meta-Labeling + Dynamic Sizing")
print(f"{'='*85}")
print(f"\n{'Strategy':<45s} {'Return':>8s} {'Sortino':>7s} {'MaxDD':>8s} {'PF':>7s} {'WinRate':>8s} {'Trades':>7s}")
print("-" * 95)

results = []

# 1. Baseline
s1 = AdaptiveStrategy(**base_params, ma_period=40,
                      lookback_short=10, lookback_medium=40, lookback_long=80)
r1 = engine.run(s1, EqualWeightSizer(max_weight=0.35, max_positions=3), data_map, cfg,
                RiskManager(rc, initial_equity=100_000))
m1 = r1.metrics
results.append(("ORIGINAL MA40 (baseline)", m1))

# 2. Upgraded: Multi-Factor + Ensemble (no meta-labeling yet)
s2 = UpgradedStrategy(**base_params, ma_period=40, meta_window=0,
                      sizing_mode="fixed", base_position_pct=0.30)
r2 = engine.run(s2, EqualWeightSizer(max_weight=0.35, max_positions=3), data_map, cfg,
                RiskManager(rc, initial_equity=100_000))
results.append(("UPGRADED: Multi-Factor + Ensemble", r2.metrics))

# 3. Upgraded: Full (Multi-Factor + Ensemble + Meta-Labeling + Dynamic Sizing)
s3 = UpgradedStrategy(**base_params, ma_period=40,
                      meta_window=15, meta_min_win_rate=0.30,
                      sizing_mode="kelly", base_position_pct=0.30)
r3 = engine.run(s3, EqualWeightSizer(max_weight=0.35, max_positions=3), data_map, cfg,
                RiskManager(rc, initial_equity=100_000))
results.append(("UPGRADED: Full (Meta+Kelly+Ensemble)", r3.metrics))

# 4. Upgraded with MA ensemble
s4 = UpgradedStrategy(**base_params, ma_period=50,
                      meta_window=20, meta_min_win_rate=0.35,
                      sizing_mode="kelly", base_position_pct=0.30)
r4 = engine.run(s4, EqualWeightSizer(max_weight=0.35, max_positions=3), data_map, cfg,
                RiskManager(rc, initial_equity=100_000))
results.append(("UPGRADED: MA50 + Meta(0.35) + Kelly", r4.metrics))

# Print table
for label, m in results:
    print(f"{label:<45s} {m['total_return']:>7.2%} {m['sortino_ratio']:>6.2f} "
          f"{m['max_drawdown']:>7.2%} {m['profit_factor']:>6.2f} "
          f"{m['win_rate']:>7.2%} {m['total_trades']:>7.0f}")

# Best vs baseline
best_label, best_m = max(results[1:], key=lambda x: x[1]["total_return"])
base_label, base_m = results[0]
delta_ret = best_m["total_return"] - base_m["total_return"]
delta_dd = abs(base_m["max_drawdown"]) - abs(best_m["max_drawdown"])
delta_sortino = best_m["sortino_ratio"] - base_m["sortino_ratio"]
delta_pf = best_m["profit_factor"] - base_m["profit_factor"]
delta_wr = best_m["win_rate"] - base_m["win_rate"]

print(f"\n{'='*85}")
print(f"  BEST UPGRADE: {best_label}")
print(f"{'='*85}")
print(f"  Return delta:    {delta_ret:+.2%}")
print(f"  Drawdown delta:  {delta_dd:+.2%} (positive = improvement)")
print(f"  Sortino delta:   {delta_sortino:+.2f}")
print(f"  Profit Factor:   {delta_pf:+.2f}")
print(f"  Win Rate delta:  {delta_wr:+.2%}")
print(f"  HS300 B&H: -19.40%")
