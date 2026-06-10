"""Automated strategy runner for virtual account.

Usage:
    python -m live.runner status     # Show account status
    python -m live.runner run        # Execute weekly rebalance
    python -m live.runner reset      # Reset account
    python -m live.runner daily      # Record daily snapshot (no trading)
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.downloader import DataDownloader
from data.calendar import TradeCalendar
from strategy.knn_alpha import KNNEnsembleAlpha
from strategy.base import EqualWeightSizer
from config.costs import DEFAULT_COST
from config.universe import ETF_NAMES
from live.account import VirtualAccount, STATE_FILE

# Strategy configuration (KNN Ensemble Alpha — best verified config)
EQUITY_ETFS = [
    "510300", "510500", "159915", "588000", "510050",
    "512880", "512480", "159995", "515790",
    "512010", "159928", "512690", "512660", "512800",
    "510880", "512100",
]
BOND_ETFS = ["511010", "511260", "511880"]
ALL_ETFS = EQUITY_ETFS + BOND_ETFS
MARKET_INDEX = "510300"


class StrategyRunner:
    """Weekly strategy execution engine."""

    def __init__(self, account: Optional[VirtualAccount] = None):
        self.account = account or VirtualAccount.load()
        self.calendar = TradeCalendar()
        self.downloader = DataDownloader()
        self.strategy = KNNEnsembleAlpha(
            equity_etfs=EQUITY_ETFS,
            bond_etfs=BOND_ETFS,
            market_index=MARKET_INDEX,
            ma_period=40,
            k_neighbors=15,
            require_momentum_agree=False,
            w_regime=0.35, w_vol=0.30, w_momentum=0.35,
            top_n=3,
            oversold_threshold=-0.03,
        )

    def load_market_data(self) -> dict[str, pd.DataFrame]:
        """Download latest ETF data."""
        data_map = {}
        for c in ALL_ETFS:
            df = self.downloader.download_etf_daily(
                c, start="20240101", end="20260630", force=True
            )
            if len(df) > 50:
                data_map[c] = df
        return data_map

    def get_latest_trading_day(self) -> date:
        """Get the most recent trading day."""
        today = date.today()
        return self.calendar.prev_trading_day(today)

    def get_next_trading_day(self) -> date:
        """Get next trading day (for execution)."""
        today = date.today()
        return self.calendar.nth_trading_day(today, 1)

    def is_rebalance_day(self, d: Optional[date] = None) -> bool:
        """Check if today is a Friday (weekly rebalance day)."""
        d = d or date.today()
        return d.weekday() == 4  # Friday

    def run_weekly_rebalance(self) -> str:
        """Execute the weekly strategy: compute signals, generate orders, execute.

        Returns a report string.
        """
        lines = []
        today = self.get_latest_trading_day()
        next_td = self.get_next_trading_day()

        lines.append(f"Rebalance Date: {today} -> Execution: {next_td}")
        lines.append("")

        # Load data
        data_map = self.load_market_data()
        if len(data_map) < 15:
            lines.append("ERROR: Insufficient market data")
            return "\n".join(lines)

        # Market regime
        regime = self.strategy._classify_regime(today, data_map)
        deviation = self.strategy._market_deviation(today, data_map)

        lines.append(f"Market: HS300 @ {self._hs300_price(today, data_map):.2f}")
        lines.append(f"Regime: {regime.upper()} (deviation={deviation:+.2%})")
        lines.append("")

        # Get target signals
        signals = self.strategy.compute_full_signals(
            self._make_context(today, data_map), data_map
        )

        # Current positions
        current_holdings = set(self.account.positions.keys())
        target_holdings = set(signals.keys()) if signals else set()

        # Determine sells (exit positions not in target)
        sells = current_holdings - target_holdings
        # Determine buys (enter targets not currently held)
        buys = target_holdings - current_holdings

        # 1. Sell
        for sym in sells:
            pos = self.account.get_position(sym)
            if pos["available"] > 0:
                price = self._get_price(sym, today, data_map)
                if price > 0:
                    result = self.account.submit_sell(sym, pos["available"], price, today)
                    if result["status"] == "filled":
                        name = ETF_NAMES.get(sym, sym)
                        lines.append(
                            f"SELL {sym} {name:<12s} x{pos['available']} "
                            f"@ {price:.3f} = {pos['available']*price:,.0f}"
                        )
                    else:
                        lines.append(f"SELL {sym} REJECTED: {result.get('reason')}")

        # 2. Buy
        if signals:
            # Equal weight allocation
            n_positions = len(signals) if signals else 3
            weight = 0.90 / n_positions  # 90% allocation, split equally
            available_cash = self.account.cash * 0.95  # Reserve 5% for costs

            for sym in buys:
                price = self._get_price(sym, today, data_map)
                if price <= 0:
                    continue
                target_value = available_cash * weight / len(buys) if buys else available_cash / n_positions
                raw_shares = int(target_value / price)
                shares = (raw_shares // 100) * 100  # Round to lot
                if shares >= 100:
                    result = self.account.submit_buy(sym, shares, price, today)
                    if result["status"] == "filled":
                        name = ETF_NAMES.get(sym, sym)
                        lines.append(
                            f"BUY  {sym} {name:<12s} x{shares} "
                            f"@ {price:.3f} = {shares*price:,.0f}"
                        )
                    else:
                        lines.append(f"BUY  {sym} REJECTED: {result.get('reason')}")

            # Rebalance existing: align with equal weight for held targets
            for sym in target_holdings & current_holdings:
                pos = self.account.get_position(sym)
                price = self._get_price(sym, today, data_map)
                if price <= 0:
                    continue
                current_value = pos["shares"] * price
                target_value = available_cash * weight / n_positions
                diff = target_value - current_value

                if diff > 500:  # Need to buy more (>500 CNY threshold)
                    raw_shares = int(diff / price)
                    shares = (raw_shares // 100) * 100
                    if shares >= 100:
                        result = self.account.submit_buy(sym, shares, price, today)
                        if result["status"] == "filled":
                            lines.append(f"ADD  {sym} x{shares} @ {price:.3f}")
                elif diff < -500:  # Need to sell some
                    raw_shares = int(-diff / price)
                    shares = min((raw_shares // 100) * 100, pos["available"])
                    if shares >= 100:
                        result = self.account.submit_sell(sym, shares, price, today)
                        if result["status"] == "filled":
                            lines.append(f"TRIM {sym} x{shares} @ {price:.3f}")

        if not sells and not buys:
            lines.append("No changes needed — positions already aligned.")

        # T+1 settlement
        self.account.settle()

        # Record daily snapshot
        prices = self._get_all_prices(today, data_map)
        self.account.record_daily(prices, today)
        self.account.save()

        lines.append("")
        lines.append(f"Cash: {self.account.cash:,.2f}")
        lines.append(f"Equity: {self.account.total_equity:,.2f}")
        lines.append(f"Return: {self.account.total_return:+.2%}")

        return "\n".join(lines)

    def run_daily_snapshot(self) -> str:
        """Record daily equity without trading."""
        today = self.get_latest_trading_day()
        data_map = self.load_market_data()
        prices = self._get_all_prices(today, data_map)
        snap = self.account.record_daily(prices, today)
        self.account.save()
        return f"Daily snapshot: {snap['date']} Equity={snap['total_equity']:,.2f} Return={snap['return']:+.2%}"

    # ================================================================
    # HELPERS
    # ================================================================

    def _hs300_price(self, today: date, data_map: dict) -> float:
        df = data_map.get(MARKET_INDEX)
        if df is not None:
            hist = df[df["date"] < pd.Timestamp(today)]
            if len(hist) > 0:
                return float(hist["close"].iloc[-1])
        return 0.0

    def _get_price(self, symbol: str, today: date, data_map: dict) -> float:
        df = data_map.get(symbol)
        if df is not None:
            hist = df[df["date"] < pd.Timestamp(today)]
            if len(hist) > 0:
                return float(hist["close"].iloc[-1])
        return 0.0

    def _get_all_prices(self, today: date, data_map: dict) -> dict[str, float]:
        prices = {}
        for sym in ALL_ETFS:
            p = self._get_price(sym, today, data_map)
            if p > 0:
                prices[sym] = p
        return prices

    def _make_context(self, today: date, data_map: dict):
        """Build minimal TradingContext for signal generation."""
        from engine.context import TradingContext
        prices = self._get_all_prices(today, data_map)
        return TradingContext(
            date=today,
            calendar=self.calendar,
            prices=prices,
            open_prices=prices,
            prev_close=prices,
        )


# ================================================================
# CLI
# ================================================================

def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"

    if cmd == "reset":
        acct = VirtualAccount()
        acct.save()
        print("Account reset. Initial capital: 100,000 CNY")

    elif cmd == "status":
        acct = VirtualAccount.load()
        print(acct.status_report())

    elif cmd == "daily":
        runner = StrategyRunner()
        print(runner.run_daily_snapshot())

    elif cmd in ("run", "rebalance"):
        acct = VirtualAccount.load()
        runner = StrategyRunner(acct)
        print(runner.run_weekly_rebalance())

    elif cmd == "run-force":
        # Force run regardless of day
        acct = VirtualAccount.load()
        runner = StrategyRunner(acct)
        print(runner.run_weekly_rebalance())

    else:
        print("Usage: python -m live.runner [status|run|daily|reset|run-force]")


if __name__ == "__main__":
    main()
