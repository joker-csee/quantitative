"""Generate comprehensive visualizations for the optimized ETF momentum strategy."""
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

from data.downloader import DataDownloader
from data.calendar import TradeCalendar
from engine.loop import BacktestEngine, BacktestConfig
from engine.broker import SimulatedBroker
from engine.executor import OrderExecutor
from strategy.etf_rotation import ETFRotationStrategy
from strategy.base import EqualWeightSizer
from config.costs import DEFAULT_COST
from config.universe import ETF_NAMES
from risk.manager import RiskManager, RiskConfig

# ---- Chinese font setup ----
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def run_backtest():
    """Run the optimized backtest."""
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

    engine = BacktestEngine(
        calendar=TradeCalendar(),
        broker=SimulatedBroker(seed=42),
        executor=OrderExecutor(DEFAULT_COST),
    )
    strategy = ETFRotationStrategy(
        etf_codes=list(data_map.keys()),
        top_n=3,
        lookback_short=10,
        lookback_medium=40,
        lookback_long=80,
    )
    sizer = EqualWeightSizer(max_weight=0.35, max_positions=3)
    config = BacktestConfig(
        start_date=date(2022, 1, 1),
        end_date=date(2024, 12, 31),
        max_positions=3,
        rebalance_freq="friday",
    )
    rc = RiskConfig(
        max_portfolio_drawdown=0.99,
        max_single_position_pct=0.40,
        fixed_stop_pct=0.15,
        trailing_stop_pct=0.20,
        time_stop_days=60,
    )
    risk_mgr = RiskManager(rc, initial_equity=100_000)
    result = engine.run(strategy, sizer, data_map, config, risk_manager=risk_mgr)
    return result, data_map


def make_report(result, data_map):
    """Generate comprehensive visual report."""
    eq = result.equity_curve
    tl = result.trade_log
    m = result.metrics

    eq["date_dt"] = pd.to_datetime(eq["date"])

    # Fetch benchmark
    bench = data_map.get("510300")
    if bench is not None:
        bench = bench[(bench["date"] >= "2022-01-01") & (bench["date"] <= "2024-12-31")]
        bench = bench.set_index("date")
        bench["bench_equity"] = 100_000 * bench["close"] / bench["close"].iloc[0]
    else:
        bench = None

    # ---- FIGURE 1: Main Dashboard ----
    fig = plt.figure(figsize=(20, 24))
    gs = GridSpec(4, 2, figure=fig, hspace=0.35, wspace=0.25)

    # 1.1: Equity Curve (top-left, full width)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.fill_between(eq["date_dt"], 100_000, eq["total_equity"],
                     alpha=0.15, color="green", label="Positive Return")
    ax1.plot(eq["date_dt"], eq["total_equity"], color="#1a5276", linewidth=1.5, label="Portfolio")
    if bench is not None:
        ax1.plot(bench.index, bench["bench_equity"], color="gray", linewidth=1, alpha=0.7,
                 label="HS300 Buy & Hold (-19.4%)")
    ax1.axhline(y=100_000, color="black", linewidth=0.5, linestyle="--", alpha=0.3)
    peak_val = eq["total_equity"].max()
    dd_start = eq.loc[eq["total_equity"].idxmax(), "date_dt"]
    ax1.annotate(f"Peak: {peak_val:,.0f}", xy=(dd_start, peak_val),
                 xytext=(dd_start, peak_val * 1.08), ha="center", fontsize=9,
                 arrowprops=dict(arrowstyle="->", color="gray"))
    ax1.set_title("Portfolio Equity Curve (策略净值曲线)", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Portfolio Value (CNY)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # 1.2: Drawdown
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.fill_between(eq["date_dt"], eq["drawdown"] * 100, 0,
                     color="red", alpha=0.3)
    ax2.plot(eq["date_dt"], eq["drawdown"] * 100, color="darkred", linewidth=1)
    ax2.set_title("Drawdown (回撤)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Drawdown %")
    ax2.axhline(y=-20, color="orange", linestyle="--", linewidth=0.8, alpha=0.5, label="-20%")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # 1.3: Daily Returns Distribution
    ax3 = fig.add_subplot(gs[1, 1])
    rets = eq["daily_return"].dropna()
    rets_clipped = rets.clip(-0.05, 0.05)
    ax3.hist(rets_clipped * 100, bins=80, color="steelblue", edgecolor="white", alpha=0.8)
    ax3.axvline(x=0, color="black", linewidth=0.8)
    ax3.axvline(x=rets.mean() * 100, color="red", linestyle="--", linewidth=1.2,
                label=f"Mean: {rets.mean()*100:.2f}%")
    ax3.set_title("Daily Returns Distribution (日收益分布)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Daily Return %")
    ax3.set_ylabel("Frequency")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)

    # 2.1: Annual Performance Bar Chart
    ax4 = fig.add_subplot(gs[2, 0])
    eq["year"] = eq["date_dt"].dt.year
    years = sorted(eq["year"].unique())
    annual_rets = []
    annual_dds = []
    for yr in years:
        yr_eq = eq[eq["year"] == yr]
        ret = yr_eq["total_equity"].iloc[-1] / yr_eq["total_equity"].iloc[0] - 1
        dd = yr_eq["drawdown"].min()
        annual_rets.append(ret * 100)
        annual_dds.append(dd * 100)

    x = np.arange(len(years))
    w = 0.35
    bars1 = ax4.bar(x - w/2, annual_rets, w, color="steelblue", label="Return %")
    bars2 = ax4.bar(x + w/2, annual_dds, w, color="salmon", label="Max DD %")
    for bar, val in zip(bars1, annual_rets):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{val:+.1f}%", ha="center", fontsize=9, fontweight="bold")
    for bar, val in zip(bars2, annual_dds):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 1,
                 f"{val:.1f}%", ha="center", fontsize=8)
    ax4.set_xticks(x)
    ax4.set_xticklabels([str(y) for y in years])
    ax4.set_title("Annual Returns & Drawdown (年度收益/回撤)", fontsize=12, fontweight="bold")
    ax4.legend(fontsize=8)
    ax4.axhline(y=0, color="black", linewidth=0.5)
    ax4.grid(True, alpha=0.3, axis="y")

    # 2.2: Monthly Returns Heatmap
    ax5 = fig.add_subplot(gs[2, 1])
    eq["year_month"] = eq["date_dt"].dt.to_period("M")
    monthly = eq.groupby("year_month").agg(
        start=("total_equity", "first"),
        end=("total_equity", "last"),
    )
    monthly["ret"] = (monthly["end"] / monthly["start"] - 1) * 100
    monthly["year"] = monthly.index.year
    monthly["month"] = monthly.index.month

    heatmap_data = monthly.pivot(index="year", columns="month", values="ret")
    im = ax5.imshow(heatmap_data.values, cmap="RdYlGn", aspect="auto",
                    vmin=-10, vmax=10)
    ax5.set_xticks(range(12))
    ax5.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                         "Jul","Aug","Sep","Oct","Nov","Dec"], fontsize=8)
    ax5.set_yticks(range(len(heatmap_data.index)))
    ax5.set_yticklabels(heatmap_data.index, fontsize=9)
    for i in range(len(heatmap_data.index)):
        for j in range(12):
            val = heatmap_data.values[i, j]
            if not np.isnan(val):
                ax5.text(j, i, f"{val:.1f}%", ha="center", va="center",
                         fontsize=7, fontweight="bold",
                         color="black" if abs(val) < 5 else "white")
    ax5.set_title("Monthly Returns Heatmap (月度收益热力图)", fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax5, shrink=0.8, label="Return %")

    # 3.1: ETF Selection Over Time
    ax6 = fig.add_subplot(gs[3, 0])
    if not tl.empty:
        tl["date_dt"] = pd.to_datetime(tl["entry_date"])
        tl["month"] = tl["date_dt"].dt.to_period("M")
        selected_monthly = tl.groupby(["month", "symbol"]).size().unstack(fill_value=0)
        # Show top 8 ETFs by total usage
        top_etfs = tl["symbol"].value_counts().head(8).index
        selected_top = selected_monthly[top_etfs] if not selected_monthly.empty else pd.DataFrame()

        if not selected_top.empty:
            colors = plt.cm.tab10(np.linspace(0, 1, len(top_etfs)))
            bottom = np.zeros(len(selected_top))
            for i, etf in enumerate(top_etfs):
                vals = selected_top[etf].values
                name = ETF_NAMES.get(etf, etf)
                ax6.bar(range(len(vals)), vals, bottom=bottom, color=colors[i],
                        alpha=0.85, label=name, width=1.0)
                bottom += vals
            ax6.set_xticks(range(0, len(selected_top), max(1, len(selected_top)//6)))
            ax6.set_xticklabels([str(m) for m in selected_top.index[::max(1, len(selected_top)//6)]],
                                rotation=45, fontsize=7)
            ax6.set_title("ETF Selection Over Time (选股变迁)", fontsize=12, fontweight="bold")
            ax6.set_ylabel("Trade Count")
            ax6.legend(fontsize=7, ncol=2, loc="upper left")
            ax6.grid(True, alpha=0.3, axis="y")

    # 3.2: Trade P&L Scatter
    ax7 = fig.add_subplot(gs[3, 1])
    if not tl.empty:
        tl_sorted = tl.sort_values("net_pnl_pct")
        colors_pnl = ["#d73027" if x < 0 else "#1a9850" for x in tl_sorted["net_pnl_pct"]]
        ax7.barh(range(len(tl_sorted)), tl_sorted["net_pnl_pct"] * 100, color=colors_pnl, alpha=0.8)
        ax7.axvline(x=0, color="black", linewidth=0.8)
        wins = (tl["net_pnl"] > 0).sum()
        tot = len(tl)
        ax7.set_title(f"Trade P&L Distribution ({wins}/{tot} wins, {wins/tot:.0%})",
                      fontsize=12, fontweight="bold")
        ax7.set_xlabel("Net P&L %")
        ax7.set_ylabel("Trade #")

    fig.suptitle(
        "ETF Momentum Rotation Strategy — Performance Report\n"
        f"2022-2024 | Return: {m['total_return']:.1%} | "
        f"Sharpe: {m['sharpe_ratio']:.2f} | Sortino: {m['sortino_ratio']:.2f} | "
        f"MaxDD: {m['max_drawdown']:.1%} | Profit Factor: {m['profit_factor']:.1f}",
        fontsize=11, fontweight="bold", y=0.98,
    )

    fig.text(0.5, 0.015,
             "Risk Warning: Past performance does not guarantee future results. "
             "This is a research backtest, not investment advice. "
             "Generated by A-Share Quant Trading System.",
             ha="center", fontsize=8, color="gray", style="italic")

    path = OUTPUT_DIR / "strategy_report.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")

    # ---- FIGURE 2: ETF Momentum Heatmap ----
    fig2, ax_mom = plt.subplots(figsize=(18, 8))
    from strategy.etf_rotation import compute_etf_momentum_table
    mom_dates = pd.date_range("2022-06-01", "2024-12-31", freq="M")
    top_etfs = ["510300", "159915", "512880", "512480", "512800", "510880", "511010"]
    mom_matrix = pd.DataFrame(index=mom_dates, columns=top_etfs, dtype=float)
    for d in mom_dates:
        mt = compute_etf_momentum_table(data_map, d.date(), etf_codes=top_etfs)
        for _, row in mt.iterrows():
            if row["code"] in mom_matrix.columns:
                mom_matrix.loc[d, row["code"]] = row["score"]

    im2 = ax_mom.imshow(mom_matrix.T.values, cmap="RdYlGn", aspect="auto",
                        vmin=-3, vmax=5)
    ax_mom.set_xticks(range(0, len(mom_dates), 2))
    ax_mom.set_xticklabels([d.strftime("%Y-%m") for d in mom_dates[::2]], rotation=45, fontsize=7)
    ax_mom.set_yticks(range(len(top_etfs)))
    ax_mom.set_yticklabels([ETF_NAMES.get(e, e) for e in top_etfs], fontsize=10)
    for i in range(len(top_etfs)):
        for j in range(len(mom_dates)):
            val = mom_matrix.values.T[i, j]
            if not np.isnan(val):
                ax_mom.text(j, i, f"{val:.1f}", ha="center", va="center",
                            fontsize=6, color="black" if abs(val) < 3 else "white")
    ax_mom.set_title("ETF Momentum Score Heatmap (动量热力图)\nGreen=Strong Momentum, Red=Weak/Negative",
                     fontsize=13, fontweight="bold")
    plt.colorbar(im2, ax=ax_mom, shrink=0.8, label="Momentum Score")

    path2 = OUTPUT_DIR / "momentum_heatmap.png"
    fig2.savefig(path2, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print(f"Saved: {path2}")


if __name__ == "__main__":
    print("Running backtest...")
    result, data_map = run_backtest()
    print("Generating charts...")
    make_report(result, data_map)
    print("Done. Charts saved to output/")
