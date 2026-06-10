"""Virtual trading account with A-share rule enforcement.

Persists state to JSON for session continuity.
Tracks: cash, positions, orders, trade history, daily snapshots.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from config.costs import DEFAULT_COST, CostConfig

STATE_FILE = Path(__file__).resolve().parent / "account_state.json"


class VirtualAccount:
    """Simulated A-share brokerage account with T+1 settlement."""

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        cost_config: Optional[CostConfig] = None,
        name: str = "KNN Alpha Virtual",
    ):
        self.name = name
        self.cost = cost_config or DEFAULT_COST
        self.initial_capital = initial_capital

        # State
        self.cash: float = initial_capital
        self.positions: dict[str, dict] = {}  # symbol -> {shares, available, avg_cost}
        self.orders: list[dict] = []           # order history
        self.trades: list[dict] = []           # closed trade history
        self.daily_snapshots: list[dict] = []  # end-of-day equity records
        self.created_at = date.today().isoformat()
        self.last_updated = date.today().isoformat()

    # ================================================================
    # POSITION MANAGEMENT
    # ================================================================

    def get_position(self, symbol: str) -> dict:
        """Return position dict or empty dict."""
        return self.positions.get(symbol, {"shares": 0, "available": 0, "avg_cost": 0.0})

    @property
    def total_positions_value(self) -> float:
        """Sum of position market values (using last known close prices)."""
        total = 0.0
        for sym, pos in self.positions.items():
            if "last_price" in pos:
                total += pos["shares"] * pos["last_price"]
        return total

    @property
    def total_equity(self) -> float:
        return self.cash + self.total_positions_value

    @property
    def total_return(self) -> float:
        return (self.total_equity - self.initial_capital) / self.initial_capital

    def update_prices(self, prices: dict[str, float]) -> None:
        """Update last known close prices for positions."""
        for sym, price in prices.items():
            if sym in self.positions:
                self.positions[sym]["last_price"] = price

    # ================================================================
    # ORDER & TRADE EXECUTION
    # ================================================================

    def submit_buy(
        self, symbol: str, shares: int, limit_price: float,
        trade_date: Optional[date] = None
    ) -> dict:
        """Submit a BUY order. Executes immediately at limit_price in virtual mode."""
        if shares % self.cost.lot_size != 0:
            return {"status": "rejected", "reason": f"Shares {shares} not multiple of {self.cost.lot_size}"}
        if shares <= 0:
            return {"status": "rejected", "reason": "Shares must be positive"}

        trade_value = shares * limit_price
        cost = self.cost.buy_cost(trade_value)
        total = trade_value + cost

        if total > self.cash:
            return {"status": "rejected", "reason": f"Insufficient cash: need {total:.2f}, have {self.cash:.2f}"}

        # Execute
        td = trade_date or date.today()
        self.cash -= total

        if symbol not in self.positions:
            self.positions[symbol] = {"shares": 0, "available": 0, "avg_cost": 0.0, "last_price": limit_price}
        pos = self.positions[symbol]
        old_cost = pos["avg_cost"] * pos["shares"]
        pos["shares"] += shares
        pos["avg_cost"] = (old_cost + trade_value) / pos["shares"] if pos["shares"] > 0 else 0.0
        # T+1: shares NOT available until next trading day
        pos["last_price"] = limit_price

        order = {
            "symbol": symbol, "side": "BUY", "shares": shares,
            "price": limit_price, "cost": cost, "date": td.isoformat(),
            "status": "filled", "order_id": len(self.orders) + 1,
        }
        self.orders.append(order)
        self.last_updated = td.isoformat()
        return order

    def submit_sell(
        self, symbol: str, shares: int, limit_price: float,
        trade_date: Optional[date] = None
    ) -> dict:
        """Submit a SELL order. Only available (T+1 settled) shares can be sold."""
        if shares % self.cost.lot_size != 0:
            return {"status": "rejected", "reason": f"Shares {shares} not multiple of {self.cost.lot_size}"}

        pos = self.positions.get(symbol, {})
        available = pos.get("available", 0)
        if shares > available:
            return {"status": "rejected", "reason": f"T+1: only {available} shares available (requested {shares})"}

        trade_value = shares * limit_price
        cost = self.cost.sell_cost(trade_value)
        proceeds = trade_value - cost

        td = trade_date or date.today()
        self.cash += proceeds
        pos["shares"] -= shares
        pos["available"] -= shares

        # Record closed trade
        entry_cost = pos["avg_cost"]
        gross_pnl = shares * (limit_price - entry_cost)
        net_pnl = gross_pnl - cost

        self.trades.append({
            "symbol": symbol, "side": "SELL", "shares": shares,
            "entry_price": entry_cost, "exit_price": limit_price,
            "gross_pnl": gross_pnl, "net_pnl": net_pnl,
            "exit_date": td.isoformat(),
        })

        # Clean up empty position
        if pos["shares"] <= 0:
            del self.positions[symbol]

        order = {
            "symbol": symbol, "side": "SELL", "shares": shares,
            "price": limit_price, "cost": cost, "date": td.isoformat(),
            "status": "filled", "order_id": len(self.orders) + 1,
        }
        self.orders.append(order)
        self.last_updated = td.isoformat()
        return order

    # ================================================================
    # T+1 SETTLEMENT (call daily)
    # ================================================================

    def settle(self) -> None:
        """Process T+1: make all shares available for next-day sale."""
        for pos in self.positions.values():
            pos["available"] = pos["shares"]

    # ================================================================
    # DAILY SNAPSHOT
    # ================================================================

    def record_daily(self, prices: dict[str, float], d: Optional[date] = None) -> dict:
        """Record end-of-day equity snapshot."""
        self.update_prices(prices)
        td = d or date.today()
        snap = {
            "date": td.isoformat(),
            "cash": round(self.cash, 2),
            "position_value": round(self.total_positions_value, 2),
            "total_equity": round(self.total_equity, 2),
            "return": round(self.total_return, 4),
            "positions": len(self.positions),
        }
        self.daily_snapshots.append(snap)
        self.last_updated = td.isoformat()
        return snap

    # ================================================================
    # PERSISTENCE
    # ================================================================

    def save(self, path: Optional[Path] = None) -> None:
        """Save account state to JSON."""
        p = path or STATE_FILE
        state = {
            "name": self.name,
            "initial_capital": self.initial_capital,
            "created_at": self.created_at,
            "last_updated": self.last_updated,
            "cash": self.cash,
            "positions": self.positions,
            "orders": self.orders[-100:],  # Keep last 100 orders
            "trades": self.trades[-200:],  # Keep last 200 trades
            "daily_snapshots": self.daily_snapshots[-365:],  # Keep last year
        }
        p.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "VirtualAccount":
        """Load account from JSON, or create new one."""
        p = path or STATE_FILE
        if not p.exists():
            return cls()
        data = json.loads(p.read_text(encoding="utf-8"))
        acct = cls(
            initial_capital=data["initial_capital"],
            name=data.get("name", "Virtual"),
        )
        acct.created_at = data.get("created_at", acct.created_at)
        acct.last_updated = data.get("last_updated", acct.last_updated)
        acct.cash = data["cash"]
        acct.positions = data.get("positions", {})
        acct.orders = data.get("orders", [])
        acct.trades = data.get("trades", [])
        acct.daily_snapshots = data.get("daily_snapshots", [])
        return acct

    # ================================================================
    # REPORTING
    # ================================================================

    def status_report(self) -> str:
        """Multi-line status report string."""
        lines = [
            f"{'='*55}",
            f"  {self.name} — Virtual Account Status",
            f"{'='*55}",
            f"  Created:    {self.created_at}",
            f"  Updated:    {self.last_updated}",
            f"  Cash:       {self.cash:>12,.2f}",
            f"  Positions:  {self.total_positions_value:>12,.2f}",
            f"  Total:      {self.total_equity:>12,.2f}",
            f"  Return:     {self.total_return:>11.2%}",
            f"  Trades:     {len(self.trades)}",
            f"  Orders:     {len(self.orders)}",
            f"{'='*55}",
        ]
        if self.positions:
            lines.append(f"  {'Symbol':<10s} {'Shares':>8s} {'Avail':>8s} {'Price':>8s} {'Value':>10s}")
            lines.append(f"  {'-'*48}")
            for sym, pos in self.positions.items():
                price = pos.get("last_price", 0)
                value = pos["shares"] * price
                lines.append(
                    f"  {sym:<10s} {pos['shares']:>8d} {pos['available']:>8d} "
                    f"{price:>8.3f} {value:>10,.0f}"
                )
        else:
            lines.append(f"  No open positions.")
        lines.append(f"{'='*55}")

        if self.trades:
            recent = self.trades[-5:]
            lines.append(f"\n  Recent Trades:")
            for t in reversed(recent):
                pnl = t["net_pnl"]
                marker = "+" if pnl > 0 else "-"
                lines.append(
                    f"    {marker} {t['symbol']} x{t['shares']}  "
                    f"entry={t['entry_price']:.3f} exit={t['exit_price']:.3f}  "
                    f"PnL={pnl:+.2f}"
                )

        return "\n".join(lines)
