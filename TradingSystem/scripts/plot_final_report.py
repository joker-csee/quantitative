"""Final report charts: K-line + equity curve + regime analysis."""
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
import mplfinance as mpf

from data.downloader import DataDownloader
from data.calendar import TradeCalendar
from engine.loop import BacktestEngine, BacktestConfig
from engine.broker import SimulatedBroker
from engine.executor import OrderExecutor
from strategy.adaptive import AdaptiveStrategy
from strategy.base import EqualWeightSizer
from config.costs import DEFAULT_COST
from config.universe import ETF_NAMES
from risk.manager import RiskManager, RiskConfig

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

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
    data_map = {}
    for c in eq_codes + bond_codes:
        df = dl.download_etf_daily(c, start="20200101", end="20250601")
        if len(df) > 200:
            data_map[c] = df

    # === Run Backtest ===
    engine = BacktestEngine(
        calendar=TradeCalendar(), broker=SimulatedBroker(seed=42),
        executor=OrderExecutor(DEFAULT_COST))
    s = AdaptiveStrategy(
        equity_etfs=eq_codes, bond_etfs=bond_codes,
        market_index="510300", ma_period=60,
        lookback_short=10, lookback_medium=40, lookback_long=80,
        top_n=3, oversold_threshold=-0.03)
    sz = EqualWeightSizer(max_weight=0.35, max_positions=3)
    cfg = BacktestConfig(start_date=date(2022, 1, 1), end_date=date(2024, 12, 31),
                         max_positions=3, rebalance_freq="friday")
    rc = RiskConfig(max_portfolio_drawdown=0.30, max_single_position_pct=0.40,
                    fixed_stop_pct=0.20, trailing_stop_pct=0.25, time_stop_days=80)
    rm = RiskManager(rc, initial_equity=100000)
    result = engine.run(s, sz, data_map, cfg, risk_manager=rm)

    eq = result.equity_curve
    tl = result.trade_log
    m = result.metrics
    eq["date_dt"] = pd.to_datetime(eq["date"])

    # Market data
    hs300 = data_map["510300"]
    hs300 = hs300[(hs300["date"] >= "2022-01-01") & (hs300["date"] <= "2024-12-31")].copy()
    hs300["date_dt"] = pd.to_datetime(hs300["date"])

    # ================================================================
    # FIGURE 1: K-LINE + Strategy Overlay (THE key chart)
    # ================================================================
    # Prepare OHLC data for mplfinance
    kline_df = hs300.set_index("date_dt")[["open", "high", "low", "close", "volume"]].copy()
    # Resample to weekly for cleaner K-line
    kline_w = kline_df.resample("W").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna()

    # Build trade markers for mplfinance
    if not tl.empty:
        tl["entry_dt"] = pd.to_datetime(tl["entry_date"])
        tl["exit_dt"] = pd.to_datetime(tl["exit_date"])

    # Create mplfinance plot with equity overlay
    apds = []

    # MA lines on K-line
    kline_w["ma20"] = kline_w["close"].rolling(5).mean()   # ~20d in weeks
    kline_w["ma60"] = kline_w["close"].rolling(15).mean()  # ~60d in weeks
    apds.append(mpf.make_addplot(kline_w["ma20"], color="orange", width=1, label="MA20"))
    apds.append(mpf.make_addplot(kline_w["ma60"], color="blue", width=1.5, label="MA60"))

    fig1, axes = mpf.plot(
        kline_w, type="candle", style="charles",
        volume=True, addplot=apds,
        title="\nHS300 Weekly K-Line (2022-2024) + Strategy Signals",
        ylabel="HS300 Price", ylabel_lower="Volume",
        figsize=(22, 12), returnfig=True,
        warn_too_much_data=200,
    )
    ax_kline = axes[0]
    ax_kline.legend(["MA20", "MA60"], loc="upper left", fontsize=8)

    # Mark trade entry zones on K-line
    if not tl.empty:
        entry_dates = tl["entry_dt"].unique()
        for ed in entry_dates:
            ew = ed - pd.Timedelta(days=ed.weekday())  # snap to week start
            if ew in kline_w.index:
                ax_kline.axvline(x=ew, color="green", alpha=0.15, linewidth=0.5)

    # Add regime background colors
    hs300_w = hs300.set_index("date_dt").resample("W").agg({
        "close": "last", "open": "first", "high": "max", "low": "min", "volume": "sum"
    }).dropna()
    hs300_w["ma60"] = hs300_w["close"].rolling(15).mean()

    for i in range(len(hs300_w)):
        if i >= 15 and hs300_w.index[i] in kline_w.index:
            c = hs300_w["close"].iloc[i]
            ma = hs300_w["ma60"].iloc[i]
            if not pd.isna(ma) and ma > 0:
                dev = (c - ma) / ma
                if dev > 0:
                    color = "green"
                elif dev < -0.03:
                    color = "orange"
                else:
                    color = "red"
                ax_kline.axvspan(
                    hs300_w.index[i], hs300_w.index[i],
                    alpha=0.08, color=color, linewidth=0
                )
    ax_kline.set_title(
        "HS300 Weekly K-Line | Green=Uptrend Orange=Oversold Red=Defensive",
        fontsize=11, fontweight="bold")

    fig1.savefig(OUT / "kline_strategy.png", dpi=150, bbox_inches="tight",
                 facecolor="white")
    plt.close(fig1)
    print("Saved: kline_strategy.png")

    # ================================================================
    # FIGURE 2: Comprehensive Dashboard
    # ================================================================
    fig2 = plt.figure(figsize=(22, 20))
    gs = GridSpec(3, 3, figure=fig2, hspace=0.4, wspace=0.3)

    # 2.1 Equity Curve (top, full width)
    ax1 = fig2.add_subplot(gs[0, :])
    ax1.fill_between(eq["date_dt"], 100_000, eq["total_equity"],
                     where=eq["total_equity"] >= 100_000,
                     alpha=0.15, color="green")
    ax1.fill_between(eq["date_dt"], 100_000, eq["total_equity"],
                     where=eq["total_equity"] < 100_000,
                     alpha=0.15, color="red")
    ax1.plot(eq["date_dt"], eq["total_equity"], color="#1a5276", linewidth=1.8,
             label="Adaptive Strategy")
    # Benchmark
    bench_eq = 100_000 * hs300["close"] / hs300["close"].iloc[0]
    ax1.plot(hs300["date_dt"], bench_eq, color="gray", linewidth=1, alpha=0.6,
             label="HS300 Buy & Hold (-19.4%)")
    ax1.axhline(y=100_000, color="black", linewidth=0.5, linestyle="--", alpha=0.3)
    ax1.set_title("Portfolio Equity Curve (策略净值 vs 基准)", fontsize=14, fontweight="bold")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Annotate key points
    for d_str, label, offset in [
        ("2022-04-27", "Oversold\nBounce", 5000),
        ("2022-10-31", "2nd Bounce", 3000),
        ("2024-02-05", "3rd Bounce", -8000),
        ("2024-09-30", "Policy Rally", 5000),
    ]:
        d = pd.Timestamp(d_str)
        if d in eq["date_dt"].values:
            idx = eq["date_dt"].searchsorted(d)
            if idx < len(eq):
                val = eq["total_equity"].iloc[idx]
                ax1.annotate(label, xy=(d, val), xytext=(d, val + offset),
                            ha="center", fontsize=9, fontweight="bold",
                            arrowprops=dict(arrowstyle="->", color="#e74c3c"))

    # 2.2 Drawdown
    ax2 = fig2.add_subplot(gs[1, 0])
    ax2.fill_between(eq["date_dt"], eq["drawdown"] * 100, 0, color="#e74c3c", alpha=0.3)
    ax2.plot(eq["date_dt"], eq["drawdown"] * 100, color="darkred", linewidth=1)
    ax2.set_title("Drawdown (回撤)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("%")
    ax2.grid(True, alpha=0.3)

    # 2.3 Yearly Returns Bar
    ax3 = fig2.add_subplot(gs[1, 1])
    eq["year"] = eq["date_dt"].dt.year
    years_data = {}
    for yr, grp in eq.groupby("year"):
        years_data[yr] = {
            "strat": grp["total_equity"].iloc[-1] / grp["total_equity"].iloc[0] - 1,
            "dd": grp["drawdown"].min(),
        }
    # Add market benchmark
    for yr in years_data:
        yh = hs300[hs300["date_dt"].dt.year == yr]
        if len(yh) > 0:
            years_data[yr]["bench"] = yh["close"].iloc[-1] / yh["close"].iloc[0] - 1

    yrs = list(years_data.keys())
    x = np.arange(len(yrs))
    w = 0.25
    strat_vals = [years_data[y]["strat"] * 100 for y in yrs]
    bench_vals = [years_data[y].get("bench", 0) * 100 for y in yrs]
    dd_vals = [years_data[y]["dd"] * 100 for y in yrs]

    ax3.bar(x - w, strat_vals, w, color="steelblue", label="Strategy")
    ax3.bar(x, bench_vals, w, color="gray", alpha=0.5, label="HS300")
    ax3.bar(x + w, dd_vals, w, color="salmon", label="MaxDD")

    for i, (s_val, b_val) in enumerate(zip(strat_vals, bench_vals)):
        ax3.text(i - w, s_val + 0.5, f"{s_val:+.0f}%", ha="center", fontsize=9, fontweight="bold")
        ax3.text(i, b_val + 0.3, f"{b_val:+.0f}%", ha="center", fontsize=7, color="gray")
    ax3.set_xticks(x)
    ax3.set_xticklabels([str(y) for y in yrs])
    ax3.set_title("Yearly Return vs Benchmark", fontsize=12, fontweight="bold")
    ax3.legend(fontsize=8)
    ax3.axhline(y=0, color="black", linewidth=0.5)
    ax3.grid(True, alpha=0.3, axis="y")

    # 2.4 Monthly Heatmap
    ax4 = fig2.add_subplot(gs[1, 2])
    eq["ym"] = eq["date_dt"].dt.to_period("M")
    monthly = eq.groupby("ym").agg(
        s=("total_equity", "first"), e=("total_equity", "last"))
    monthly["ret"] = (monthly["e"] / monthly["s"] - 1) * 100
    monthly["y"] = monthly.index.year
    monthly["m"] = monthly.index.month
    hm = monthly.pivot(index="y", columns="m", values="ret")
    im = ax4.imshow(hm.values, cmap="RdYlGn", aspect="auto", vmin=-8, vmax=8)
    ax4.set_xticks(range(12))
    ax4.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"], fontsize=8)
    ax4.set_yticks(range(len(hm.index)))
    ax4.set_yticklabels(hm.index, fontsize=9)
    for i in range(len(hm.index)):
        for j in range(12):
            v = hm.values[i, j]
            if not np.isnan(v):
                ax4.text(j, i, f"{v:.1f}%", ha="center", va="center",
                        fontsize=6.5, fontweight="bold",
                        color="black" if abs(v) < 5 else "white")
    ax4.set_title("Monthly Returns Heatmap", fontsize=12, fontweight="bold")
    plt.colorbar(im, ax=ax4, shrink=0.85)

    # 2.5 Trade P&L scatter
    ax5 = fig2.add_subplot(gs[2, 0])
    if not tl.empty:
        tl_s = tl.sort_values("net_pnl_pct")
        colors = ["#27ae60" if x >= 0 else "#e74c3c" for x in tl_s["net_pnl_pct"]]
        ax5.barh(range(len(tl_s)), tl_s["net_pnl_pct"] * 100, color=colors, alpha=0.85)
        ax5.axvline(x=0, color="black", linewidth=0.8)
        wins = (tl["net_pnl"] > 0).sum()
        ax5.set_title(f"Trade P&L ({wins}/{len(tl)} wins, {wins/len(tl):.0%})",
                      fontsize=12, fontweight="bold")
        ax5.set_xlabel("Net P&L %")
        ax5.set_ylabel("Trade #")
        ax5.grid(True, alpha=0.3, axis="x")

    # 2.6 Regime distribution
    ax6 = fig2.add_subplot(gs[2, 1])
    # Classify each day's regime from market data
    hs300["ma60"] = hs300["close"].rolling(60).mean()
    hs300["deviation"] = (hs300["close"] - hs300["ma60"]) / hs300["ma60"]
    regimes = []
    for _, row in hs300.iterrows():
        if pd.isna(row["deviation"]):
            regimes.append("warmup")
        elif row["deviation"] < -0.03:
            regimes.append("oversold")
        elif row["deviation"] > 0:
            regimes.append("uptrend")
        else:
            regimes.append("defensive")
    hs300["regime"] = regimes
    valid = hs300[hs300["regime"] != "warmup"]
    counts = valid["regime"].value_counts()
    colors_r = {"uptrend": "#27ae60", "oversold": "#f39c12", "defensive": "#e74c3c"}
    ax6.pie(counts.values, labels=[f"{k}\n({v}d, {v/len(valid):.0%})"
            for k, v in counts.items()],
            colors=[colors_r.get(k, "gray") for k in counts.index],
            autopct="", startangle=90)
    ax6.set_title("Market Regime Distribution (体制分布)", fontsize=12, fontweight="bold")

    # 2.7 Strategy logic diagram
    ax7 = fig2.add_subplot(gs[2, 2])
    ax7.axis("off")
    logic_text = (
        "STRATEGY LOGIC\n"
        "──────────────\n"
        "1. HS300 > MA60 ?\n"
        "   YES → UPTREND\n"
        "   Pick Top-3 ETF by\n"
        "   10/40/80d momentum\n"
        "   Risk-adjusted equal weight\n\n"
        "2. HS300 < MA60-3% ?\n"
        "   YES → OVERSOLD BOUNCE\n"
        "   Buy discounted high-beta\n"
        "   ETFs with RSI < 35\n"
        "   Half-size positions\n\n"
        "3. Otherwise → DEFENSIVE\n"
        "   Rotate to bond ETFs\n"
        "   or cash if bonds falling\n\n"
        "ALL: -20% stop / -25% trail\n"
        "     80-day max hold"
    )
    ax7.text(0.05, 0.95, logic_text, transform=ax7.transAxes, fontsize=9,
             verticalalignment="top", fontfamily="monospace",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    # SUPER TITLE
    fig2.suptitle(
        f"Adaptive Multi-Regime Strategy — Backtest Report\n"
        f"2022-2024 | Return: +{m['total_return']:.1%} | "
        f"Sortino: {m['sortino_ratio']:.2f} | MaxDD: {m['max_drawdown']:.1%} | "
        f"Profit Factor: {m['profit_factor']:.2f} | "
        f"HS300: -19.4% → Alpha: +{m['total_return'] + 0.194:.1%}",
        fontsize=11, fontweight="bold", y=1.01)

    fig2.savefig(OUT / "dashboard.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig2)
    print("Saved: dashboard.png")

    # ================================================================
    # FIGURE 3: Regime Timeline
    # ================================================================
    fig3, (ax_t, ax_r) = plt.subplots(2, 1, figsize=(22, 9), sharex=True,
                                       gridspec_kw={"height_ratios": [3, 1]})

    ax_t.plot(hs300["date_dt"], hs300["close"], color="black", linewidth=1, label="HS300")
    ax_t.plot(hs300["date_dt"], hs300["ma60"], color="blue", linewidth=1.2,
              alpha=0.7, label="MA60")

    # Color regime background
    prev_r = None
    start_d = None
    for _, row in hs300.iterrows():
        r = row["regime"]
        d = row["date_dt"]
        if r != prev_r:
            if prev_r and start_d:
                c = {"uptrend": "green", "oversold": "orange", "defensive": "red"}.get(prev_r, "white")
                ax_t.axvspan(start_d, d, alpha=0.1, color=c)
            start_d = d
            prev_r = r
    if prev_r and start_d:
        c = {"uptrend": "green", "oversold": "orange", "defensive": "red"}.get(prev_r, "white")
        ax_t.axvspan(start_d, hs300["date_dt"].iloc[-1], alpha=0.1, color=c)

    ax_t.set_title("Market Regime Timeline (体制时间线)", fontsize=14, fontweight="bold")
    ax_t.legend(loc="upper left")
    ax_t.set_ylabel("HS300 Price")
    ax_t.grid(True, alpha=0.3)

    # Regime bar at bottom
    regime_num = []
    for _, row in hs300.iterrows():
        r = row["regime"]
        regime_num.append({"uptrend": 1, "oversold": 0.5, "defensive": 0, "warmup": -1}[r])
    ax_r.fill_between(hs300["date_dt"], 0, regime_num,
                      where=np.array(regime_num) > 0.5, color="green", alpha=0.5)
    ax_r.fill_between(hs300["date_dt"], 0, regime_num,
                      where=(np.array(regime_num) <= 0.5) & (np.array(regime_num) > 0),
                      color="orange", alpha=0.5)
    ax_r.fill_between(hs300["date_dt"], 0, regime_num,
                      where=np.array(regime_num) <= 0, color="red", alpha=0.5)
    ax_r.set_yticks([0, 0.5, 1])
    ax_r.set_yticklabels(["Defensive\n(Bonds)", "Oversold\n(Bounce)", "Uptrend\n(Equity)"])
    ax_r.set_ylabel("Regime")
    ax_r.grid(True, alpha=0.3, axis="y")

    fig3.tight_layout()
    fig3.savefig(OUT / "regime_timeline.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig3)
    print("Saved: regime_timeline.png")

    # Create HTML viewer
    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="UTF-8">
<title>Strategy Report</title>
<style>
body{{font-family:-apple-system,sans-serif;max-width:1400px;margin:0 auto;padding:20px;background:#1a1a2e;color:#eee}}
h1{{text-align:center;color:#e94560;font-size:28px}}
h2{{color:#0f3460;background:#16213e;padding:10px 20px;border-radius:6px}}
.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}}
.metric{{background:linear-gradient(135deg,#16213e,#0f3460);border-radius:10px;padding:18px;text-align:center;border:1px solid #e9456040}}
.metric .val{{font-size:28px;font-weight:bold;color:#e94560}}
.metric .lbl{{font-size:11px;color:#8899aa;margin-top:4px}}
.chart{{background:#16213e;border-radius:10px;margin:20px 0;padding:15px;border:1px solid #e9456020}}
.chart img{{width:100%;border-radius:6px}}
.chart .cap{{color:#8899aa;font-size:13px;margin-top:8px;text-align:center}}
.green{{color:#2ecc71}}.red{{color:#e74c3c}}.yellow{{color:#f39c12}}
</style></head><body>
<h1>Adaptive Multi-Regime — Strategy Report</h1>
<p style="text-align:center;color:#8899aa">2022-2024 Backtest | 16 Equity + 3 Bond ETFs | HS300 MA60 Trend Filter</p>

<div class="metrics">
<div class="metric"><div class="val green">+{m['total_return']:.1%}</div><div class="lbl">Total Return</div></div>
<div class="metric"><div class="val">{m['annual_return']:.1%}</div><div class="lbl">Annual Return</div></div>
<div class="metric"><div class="val">{m['sortino_ratio']:.2f}</div><div class="lbl">Sortino Ratio</div></div>
<div class="metric"><div class="val">{m['profit_factor']:.2f}</div><div class="lbl">Profit Factor</div></div>
<div class="metric"><div class="val red">{m['max_drawdown']:.1%}</div><div class="lbl">Max Drawdown</div></div>
<div class="metric"><div class="val">{m['win_rate']:.0%}</div><div class="lbl">Win Rate</div></div>
<div class="metric"><div class="val">{m['total_trades']}</div><div class="lbl">Total Trades</div></div>
<div class="metric"><div class="val green">+{m['total_return']+0.194:.1%}</div><div class="lbl">Alpha vs HS300</div></div>
</div>

<div class="chart"><img src="kline_strategy.png"><div class="cap">
Fig 1: HS300 Weekly K-Line with Strategy Overlay — Green=Uptrend (Equity) Orange=Oversold (Bounce) Red=Defensive (Bonds)
</div></div>

<div class="chart"><img src="dashboard.png"><div class="cap">
Fig 2: Comprehensive Dashboard — Equity Curve, Drawdown, Yearly Returns, Monthly Heatmap, Trade P&L, Regime Distribution, Strategy Logic
</div></div>

<div class="chart"><img src="regime_timeline.png"><div class="cap">
Fig 3: Market Regime Timeline — Shows how the strategy switched between equity momentum (green), oversold bounce (orange), and bond/cash (red) across the 3-year backtest
</div></div>

<h2>Strategy Logic</h2>
<pre style="background:#0f3460;padding:20px;border-radius:10px;color:#a8d8ea;line-height:1.8">
IF HS300 > MA60 →  UPTREND:  Buy Top-3 ETFs by 10/40/80-day risk-adjusted momentum
IF HS300 < MA60-3% → OVERSOLD: Buy discounted high-beta ETFs (RSI < 35), half-size
ELSE →              DEFENSIVE: Rotate to bond ETFs or cash

ALL positions: -20% fixed stop / -25% trailing stop / 80-day time stop
</pre>

<p style="text-align:center;color:#666;font-size:11px;margin-top:30px">
⚠ Risk Warning: Past performance does not guarantee future results. This is a research backtest.
</p>
</body></html>"""

    html_path = OUT / "final_report.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"Saved: {html_path}")


if __name__ == "__main__":
    main()
