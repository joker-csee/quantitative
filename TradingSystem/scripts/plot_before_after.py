"""Before/After comparison charts: Weekly-only vs Weekly+Gap Trading."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

from data.downloader import DataDownloader
from data.calendar import TradeCalendar
from engine.loop import BacktestEngine, BacktestConfig
from engine.broker import SimulatedBroker
from engine.executor import OrderExecutor
from strategy.adaptive import AdaptiveStrategy
from strategy.gap_trading import GapTradingStrategy
from strategy.base import EqualWeightSizer
from config.costs import DEFAULT_COST
from risk.manager import RiskManager, RiskConfig

OUT = Path(__file__).resolve().parent.parent / "output"
OUT.mkdir(exist_ok=True)


def main():
    dl = DataDownloader()
    eq_codes = [
        "510300", "510500", "159915", "588000", "510050",
        "512880", "512480", "159995", "515790",
        "512010", "159928", "512690", "512660", "512800",
        "510880", "512100",
    ]
    bond_codes = ["511010", "511260", "511880"]
    gap_codes = ["510300", "510050", "512880", "159915", "512100", "512480", "510500"]

    data_map = {}
    for c in set(eq_codes + bond_codes + gap_codes):
        df = dl.download_etf_daily(c, start="20200101", end="20250601")
        if len(df) > 200:
            data_map[c] = df

    engine = BacktestEngine(
        calendar=TradeCalendar(), broker=SimulatedBroker(seed=42),
        executor=OrderExecutor(DEFAULT_COST))

    # === BEFORE: Weekly-only (100% capital) ===
    w_full_cfg = BacktestConfig(
        start_date=date(2022, 1, 1), end_date=date(2024, 12, 31),
        max_positions=3, rebalance_freq="friday", initial_capital=100_000)
    w_rc = RiskConfig(max_portfolio_drawdown=0.30, max_single_position_pct=0.40,
                      fixed_stop_pct=0.20, trailing_stop_pct=0.25, time_stop_days=80)
    w_s = AdaptiveStrategy(
        equity_etfs=eq_codes, bond_etfs=bond_codes,
        market_index="510300", ma_period=40,
        lookback_short=10, lookback_medium=40, lookback_long=80,
        top_n=3, oversold_threshold=-0.03)
    w_r = engine.run(w_s, EqualWeightSizer(max_weight=0.35, max_positions=3),
                     data_map, w_full_cfg, RiskManager(w_rc, initial_equity=100_000))

    # === AFTER: Core-Satellite (70% Weekly + 30% Gap) ===
    w70_cfg = BacktestConfig(
        start_date=date(2022, 1, 1), end_date=date(2024, 12, 31),
        max_positions=3, rebalance_freq="friday", initial_capital=70_000)
    w70_r = engine.run(w_s, EqualWeightSizer(max_weight=0.35, max_positions=3),
                       data_map, w70_cfg, RiskManager(w_rc, initial_equity=70_000))

    g_cfg = BacktestConfig(
        start_date=date(2022, 1, 1), end_date=date(2024, 12, 31),
        max_positions=3, rebalance_freq="daily", initial_capital=30_000)
    g_rc = RiskConfig(max_portfolio_drawdown=0.30, max_single_position_pct=0.15,
                      fixed_stop_pct=0.02, trailing_stop_pct=0.03, time_stop_days=3)
    g_s = GapTradingStrategy(
        symbols=gap_codes, gap_down_pct=-0.02, gap_up_pct=0.015,
        target_profit=0.03, stop_loss=-0.02)
    g_r = engine.run(g_s, EqualWeightSizer(max_weight=0.15, max_positions=3),
                     data_map, g_cfg, RiskManager(g_rc, initial_equity=30_000))

    # Combine
    w_eq = w70_r.equity_curve.set_index("date")
    g_eq = g_r.equity_curve.set_index("date")
    before_eq = w_r.equity_curve.set_index("date")

    combined = pd.DataFrame(index=w_eq.index)
    combined["weekly"] = w_eq["total_equity"]
    combined["gap"] = g_eq["total_equity"].reindex(w_eq.index, method="ffill").fillna(30_000)
    combined["total"] = combined["weekly"] + combined["gap"] - 30_000
    combined["before"] = before_eq["total_equity"]
    combined["w_ret"] = combined["weekly"].pct_change()
    combined["g_ret"] = combined["gap"].pct_change()
    combined["t_ret"] = combined["total"].pct_change()
    combined["b_ret"] = combined["before"].pct_change()

    # Metrics
    total_ret = combined["total"].iloc[-1] / 100_000 - 1
    before_ret = combined["before"].iloc[-1] / 100_000 - 1
    delta_ret = total_ret - before_ret
    trets = combined["t_ret"].dropna()
    brets = combined["b_ret"].dropna()
    sharpe_before = (brets.mean() / brets.std()) * np.sqrt(252) if brets.std() > 0 else 0
    sharpe_after = (trets.mean() / trets.std()) * np.sqrt(252) if trets.std() > 0 else 0
    dd_before = ((combined["before"] - combined["before"].cummax()) / combined["before"].cummax()).min()
    dd_after = ((combined["total"] - combined["total"].cummax()) / combined["total"].cummax()).min()
    corr = combined[["w_ret", "g_ret"]].dropna().corr().iloc[0, 1]

    wm = w_r.metrics
    gm = g_r.metrics
    dates = pd.to_datetime(combined.index)

    # ============================================================
    # FIGURE 1: Main Before/After Dashboard
    # ============================================================
    fig = plt.figure(figsize=(22, 18))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.30)

    # 1.1 Equity curves overlay (top full width)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates, combined["before"], color="#3498db", linewidth=2.2, label="BEFORE: Weekly MA40 Only")
    ax1.plot(dates, combined["total"], color="#e74c3c", linewidth=2.2, label="AFTER: Weekly(70%) + Gap(30%)")
    ax1.axhline(y=100_000, color="gray", linewidth=0.5, linestyle="--", alpha=0.4)
    # Fill between
    ax1.fill_between(dates, combined["before"], combined["total"],
                     where=combined["total"] >= combined["before"],
                     alpha=0.15, color="green", label="Outperformance")
    ax1.fill_between(dates, combined["before"], combined["total"],
                     where=combined["total"] < combined["before"],
                     alpha=0.15, color="red", label="Underperformance")
    ax1.set_title("Portfolio Equity: Before vs After Adding Gap Trading Strategy",
                  fontsize=14, fontweight="bold")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # 1.2 Cumulative delta
    ax2 = fig.add_subplot(gs[1, 0])
    delta = (combined["total"] - combined["before"]) / 100_000 * 100
    ax2.fill_between(dates, 0, delta, where=delta >= 0, alpha=0.4, color="green")
    ax2.fill_between(dates, 0, delta, where=delta < 0, alpha=0.4, color="red")
    ax2.plot(dates, delta, color="#2c3e50", linewidth=1)
    ax2.set_title(f"Cumulative Delta (Net: {delta_ret:+.2%})", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Delta %")
    ax2.grid(True, alpha=0.3)

    # 1.3 Drawdown comparison
    ax3 = fig.add_subplot(gs[1, 1])
    dd_b = (combined["before"] - combined["before"].cummax()) / combined["before"].cummax() * 100
    dd_a = (combined["total"] - combined["total"].cummax()) / combined["total"].cummax() * 100
    ax3.fill_between(dates, 0, dd_b, alpha=0.4, color="#3498db", label=f"Before (MaxDD={dd_before:.1%})")
    ax3.fill_between(dates, 0, dd_a, alpha=0.4, color="#e74c3c", label=f"After (MaxDD={dd_after:.1%})")
    ax3.set_title("Drawdown Comparison", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Drawdown %")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # 1.4 Return scatter (weekly vs gap)
    ax4 = fig.add_subplot(gs[1, 2])
    common = combined[["w_ret", "g_ret"]].dropna()
    ax4.scatter(common["w_ret"] * 100, common["g_ret"] * 100,
                alpha=0.3, s=15, c="#8e44ad", edgecolors="none")
    ax4.axhline(y=0, color="gray", linewidth=0.5)
    ax4.axvline(x=0, color="gray", linewidth=0.5)
    # Add regression line
    if len(common) > 2:
        z = np.polyfit(common["w_ret"] * 100, common["g_ret"] * 100, 1)
        x_line = np.array([common["w_ret"].min(), common["w_ret"].max()]) * 100
        ax4.plot(x_line, np.polyval(z, x_line), color="red", linewidth=1.5, linestyle="--")
    ax4.set_title(f"Return Correlation: r={corr:.3f}", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Weekly Strategy Daily Return %")
    ax4.set_ylabel("Gap Strategy Daily Return %")
    ax4.grid(True, alpha=0.3)

    # 2.1 Metrics comparison table
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.axis("off")
    metrics_text = (
        f"PERFORMANCE METRICS\n"
        f"{'='*30}\n"
        f"              BEFORE     AFTER\n"
        f"{'-'*30}\n"
        f"Return:     {before_ret:>7.2%}   {total_ret:>7.2%}\n"
        f"Sharpe:     {sharpe_before:>7.2f}    {sharpe_after:>7.2f}\n"
        f"MaxDD:      {dd_before:>7.2%}   {dd_after:>7.2%}\n"
        f"WinRate:    {wm['win_rate']:>7.2%}   —\n"
        f"PF:         {wm['profit_factor']:>7.2f}    —\n"
        f"{'-'*30}\n"
        f"Delta:      {delta_ret:+.2%}\n"
        f"Corr(w,g):  {corr:.3f}\n"
        f"HS300 B&H:  -19.40%"
    )
    ax5.text(0.05, 0.95, metrics_text, transform=ax5.transAxes, fontsize=10,
             verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    # 2.2 Strategy allocation pie
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.pie([70, 30], labels=["Weekly MA40\nMomentum", "Gap Trading\nDaily"],
            colors=["#3498db", "#e74c3c"], autopct="%1.0f%%",
            startangle=90, explode=(0, 0.05),
            textprops={"fontsize": 10})
    ax6.set_title("Capital Allocation", fontsize=12, fontweight="bold")

    # 2.3 Gap strategy characteristics
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis("off")
    gap_text = (
        f"GAP TRADING STRATEGY\n"
        f"{'='*28}\n"
        f"Entry: Gap Down -2% or\n"
        f"       Gap Up +1.5%+Volume\n"
        f"Exit:  Target +3% / Stop -2%\n"
        f"       Max Hold 3 Days\n"
        f"{'-'*28}\n"
        f"Trades:     {gm['total_trades']}\n"
        f"Win Rate:   {gm['win_rate']:.1%}\n"
        f"Profit Factor: {gm['profit_factor']:.2f}\n"
        f"Max DD:     {gm['max_drawdown']:.1%}"
    )
    ax7.text(0.05, 0.95, gap_text, transform=ax7.transAxes, fontsize=10,
             verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="lavender", alpha=0.8))

    fig.suptitle(
        f"Strategy Optimization: Adding Gap Trading to Weekly Momentum\n"
        f"2022-2024 | Return Delta: {delta_ret:+.2%} | "
        f"Sharpe: {sharpe_before:.2f} -> {sharpe_after:.2f} | "
        f"Correlation: {corr:.3f}",
        fontsize=12, fontweight="bold", y=1.01)

    fig.savefig(OUT / "before_after_dashboard.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved: before_after_dashboard.png")

    # ============================================================
    # FIGURE 2: Three-component decomposition
    # ============================================================
    fig2, (ax_t, ax_c) = plt.subplots(2, 1, figsize=(22, 10),
                                       gridspec_kw={"height_ratios": [3, 1]})

    # Top: Three equity curves
    ax_t.plot(dates, combined["before"] / 1000, color="#3498db", linewidth=2,
              label="BEFORE: Weekly MA40 (100%)")
    ax_t.plot(dates, combined["total"] / 1000, color="#e74c3c", linewidth=2,
              label="AFTER: Weekly(70%) + Gap(30%)")
    ax_t.plot(dates, combined["weekly"] / 1000 * (100/70), color="#2ecc71",
              linewidth=1, alpha=0.5, linestyle="--",
              label="Weekly MA40 scaled to 100%")
    ax_t.plot(dates, combined["gap"] / 1000, color="#f39c12", linewidth=1.5,
              alpha=0.7, label="Gap Trading (30k pool)")
    ax_t.axhline(y=100, color="gray", linewidth=0.5, linestyle="--", alpha=0.3)
    ax_t.set_title("Strategy Decomposition: Weekly vs Gap vs Combined",
                   fontsize=14, fontweight="bold")
    ax_t.set_ylabel("Portfolio Value (k CNY)")
    ax_t.legend(loc="upper left", fontsize=9, ncol=2)
    ax_t.grid(True, alpha=0.3)

    # Bottom: Gap strategy trade markers
    g_tl = g_r.trade_log
    if not g_tl.empty:
        for _, t in g_tl.iterrows():
            entry_d = pd.Timestamp(t["entry_date"])
            exit_d = pd.Timestamp(t["exit_date"])
            pnl = t["net_pnl"]
            color = "#2ecc71" if pnl > 0 else "#e74c3c"
            ax_c.hlines(0, entry_d, exit_d, color=color, alpha=0.6, linewidth=2)
            ax_c.scatter(exit_d, 0, color=color, s=20 if abs(pnl) > 100 else 8, alpha=0.7)
    ax_c.set_title(f"Gap Trading Activity ({gm['total_trades']} trades, {gm['win_rate']:.0%} win rate)",
                   fontsize=12, fontweight="bold")
    ax_c.set_xlabel("Date")
    ax_c.set_yticks([])
    ax_c.grid(True, alpha=0.3, axis="x")

    fig2.tight_layout()
    fig2.savefig(OUT / "strategy_decomposition.png", dpi=150,
                 bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print("Saved: strategy_decomposition.png")

    # ============================================================
    # FIGURE 3: Yearly comparison
    # ============================================================
    fig3, axes = plt.subplots(1, 3, figsize=(22, 7))
    combined["year"] = combined.index.map(lambda d: d.year)

    for i, yr in enumerate([2022, 2023, 2024]):
        ax = axes[i]
        yr_data = combined[combined["year"] == yr]
        yr_dates = pd.to_datetime(yr_data.index)

        ax.plot(yr_dates, yr_data["before"], color="#3498db", linewidth=2, label="Before")
        ax.plot(yr_dates, yr_data["total"], color="#e74c3c", linewidth=2, label="After")

        b_ret = yr_data["before"].iloc[-1] / yr_data["before"].iloc[0] - 1
        a_ret = yr_data["total"].iloc[-1] / yr_data["total"].iloc[0] - 1
        delta = a_ret - b_ret

        ax.set_title(f"{yr}\nBefore: {b_ret:+.2%}  After: {a_ret:+.2%}  "
                     f"(Delta: {delta:+.2%})", fontsize=11, fontweight="bold")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig3.suptitle("Year-by-Year: Before vs After", fontsize=14, fontweight="bold")
    fig3.tight_layout()
    fig3.savefig(OUT / "yearly_comparison.png", dpi=150,
                 bbox_inches="tight", facecolor="white")
    plt.close(fig3)
    print("Saved: yearly_comparison.png")

    print(f"\nDone! Charts in {OUT}/")
    print(f"  Before return: {before_ret:.2%}  After return: {total_ret:.2%}  "
          f"Delta: {delta_ret:+.2%}")


if __name__ == "__main__":
    main()
