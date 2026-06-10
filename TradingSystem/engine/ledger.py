"""Portfolio ledger: tracks equity, positions, trades, and cash across time.

Produces the equity curve and trade log that feed into performance analysis.
"""

from __future__ import annotations

from datetime import date
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from engine.context import Order, OrderSide, OrderStatus
from config.costs import CostConfig, DEFAULT_COST


@dataclass
class TradeRecord:
    """A completed round-trip trade (buy then sell)."""
    symbol: str
    entry_date: date
    exit_date: date
    shares: int
    entry_price: float
    exit_price: float
    buy_cost: float
    sell_cost: float
    gross_pnl: float
    net_pnl: float
    net_pnl_pct: float
    holding_days: int


@dataclass
class DailyRecord:
    """Snapshot of portfolio state on a single trading day."""
    date: date
    cash: float
    position_value: float
    total_equity: float
    daily_return: float = 0.0
    num_positions: int = 0
    peak_equity: float = 0.0
    drawdown: float = 0.0


class PortfolioLedger:
    """Track portfolio state day by day. Produces equity curve + trade log."""

    def __init__(self, initial_capital: float = 100_000.0,
                 cost_config: Optional[CostConfig] = None):
        self.initial_capital = initial_capital
        self.cost = cost_config or DEFAULT_COST
        self.daily_records: list[DailyRecord] = []
        self.trades: list[TradeRecord] = []
        self._peak_equity: float = initial_capital
        # Track open positions for trade reconstruction
        # key: symbol -> list of (entry_date, shares, avg_cost) lots
        self._open_lots: dict[str, list[tuple[date, int, float]]] = {}

    def record_daily(self, date: date, cash: float,
                     positions: dict, prices: dict[str, float]) -> DailyRecord:
        """Record portfolio state at end of day."""
        pos_value = sum(
            pos.shares * prices.get(sym, 0.0)
            for sym, pos in positions.items()
        )
        total = cash + pos_value

        # Compute daily return
        if self.daily_records:
            prev = self.daily_records[-1].total_equity
            daily_ret = (total - prev) / prev if prev > 0 else 0.0
        else:
            daily_ret = (total - self.initial_capital) / self.initial_capital

        # Drawdown
        if total > self._peak_equity:
            self._peak_equity = total
        dd = (total - self._peak_equity) / self._peak_equity if self._peak_equity > 0 else 0.0

        rec = DailyRecord(
            date=date,
            cash=cash,
            position_value=pos_value,
            total_equity=total,
            daily_return=daily_ret,
            num_positions=len(positions),
            peak_equity=self._peak_equity,
            drawdown=dd,
        )
        self.daily_records.append(rec)
        return rec

    def record_fill(self, order: Order) -> None:
        """Record a filled order for trade reconstruction."""
        if order.status != OrderStatus.FILLED or order.fill_price is None:
            return

        if order.side == OrderSide.BUY:
            if order.symbol not in self._open_lots:
                self._open_lots[order.symbol] = []
            # Record individual lot for FIFO matching
            cost_share = order.fill_price + self.cost.buy_cost(
                order.quantity * order.fill_price
            ) / order.quantity
            self._open_lots[order.symbol].append(
                (order.fill_date or order.submit_date, order.quantity, cost_share)
            )

        elif order.side == OrderSide.SELL:
            # FIFO deplete lots to create trade records
            if order.symbol not in self._open_lots:
                return
            remaining = order.quantity
            lots = self._open_lots[order.symbol]
            sell_cost = self.cost.sell_cost(order.quantity * order.fill_price)

            while remaining > 0 and lots:
                entry_date, lot_shares, entry_cost = lots[0]
                matched = min(remaining, lot_shares)
                buy_cost_portion = (
                    self.cost.buy_cost(matched * entry_cost)
                    if lot_shares > 0 else 0
                )
                sell_cost_portion = sell_cost * (matched / order.quantity)

                gross = matched * (order.fill_price - entry_cost)
                net = gross - buy_cost_portion - sell_cost_portion
                net_pct = net / (matched * entry_cost) if entry_cost > 0 else 0.0

                self.trades.append(TradeRecord(
                    symbol=order.symbol,
                    entry_date=entry_date,
                    exit_date=order.fill_date or order.submit_date,
                    shares=matched,
                    entry_price=entry_cost,
                    exit_price=order.fill_price,
                    buy_cost=buy_cost_portion,
                    sell_cost=sell_cost_portion,
                    gross_pnl=gross,
                    net_pnl=net,
                    net_pnl_pct=net_pct,
                    holding_days=(
                        (order.fill_date or order.submit_date) - entry_date
                    ).days,
                ))

                remaining -= matched
                if matched >= lot_shares:
                    lots.pop(0)
                else:
                    lots[0] = (entry_date, lot_shares - matched, entry_cost)

            # Clean up empty symbol
            if not lots:
                del self._open_lots[order.symbol]

    # ---- data export ----

    def get_equity_curve(self) -> pd.DataFrame:
        """Return the daily equity curve as a DataFrame."""
        if not self.daily_records:
            return pd.DataFrame()
        return pd.DataFrame([
            {
                "date": r.date,
                "cash": r.cash,
                "position_value": r.position_value,
                "total_equity": r.total_equity,
                "daily_return": r.daily_return,
                "num_positions": r.num_positions,
                "peak_equity": r.peak_equity,
                "drawdown": r.drawdown,
            }
            for r in self.daily_records
        ])

    def get_trade_log(self) -> pd.DataFrame:
        """Return the trade log as a DataFrame."""
        if not self.trades:
            return pd.DataFrame()
        return pd.DataFrame([
            {
                "symbol": t.symbol,
                "entry_date": t.entry_date,
                "exit_date": t.exit_date,
                "shares": t.shares,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "gross_pnl": t.gross_pnl,
                "net_pnl": t.net_pnl,
                "net_pnl_pct": t.net_pnl_pct,
                "holding_days": t.holding_days,
            }
            for t in self.trades
        ])

    @property
    def total_trades(self) -> int:
        return len(self.trades)

    @property
    def winning_trades(self) -> int:
        return sum(1 for t in self.trades if t.net_pnl > 0)

    @property
    def win_rate(self) -> float:
        return self.winning_trades / len(self.trades) if self.trades else 0.0

    @property
    def total_net_pnl(self) -> float:
        return sum(t.net_pnl for t in self.trades)

    @property
    def final_equity(self) -> float:
        if not self.daily_records:
            return self.initial_capital
        return self.daily_records[-1].total_equity

    @property
    def total_return(self) -> float:
        return (self.final_equity - self.initial_capital) / self.initial_capital
