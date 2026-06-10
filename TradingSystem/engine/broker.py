"""Simulated A-share broker enforcing T+1, price limits, lot size, costs.

Every order goes through validation. Rejected orders are returned with
a reason; filled orders update the TradingContext.

Key enforcement:
  - T+1: Buy shares only available for sale on NEXT trading day.
  - Price limits: Orders outside ±limit_pct are rejected.
  - Lot size: Orders not in multiples of 100 shares are rejected.
  - 涨停/跌停 liquidity risk: 20% fill probability at limit.
"""

from __future__ import annotations

import random
from datetime import date
from typing import Optional

from engine.context import (
    Order, OrderSide, OrderStatus, Position, PendingSettlement,
    TradingContext, Board,
)
from config.costs import CostConfig, DEFAULT_COST


class SimulatedBroker:
    """Simulate a Chinese brokerage with full A-share rule enforcement."""

    def __init__(self, cost_config: Optional[CostConfig] = None,
                 fill_prob_at_limit: float = 0.20,
                 seed: Optional[int] = 42):
        self.cost = cost_config or DEFAULT_COST
        self.fill_prob_at_limit = fill_prob_at_limit
        self._rng = random.Random(seed)
        self._next_order_id = 1

    # ---- order submission ----

    def submit_order(self, order: Order, ctx: TradingContext) -> Order:
        """Validate an order against A-share rules. Returns order with
        status=FILLED or status=REJECTED+reject_reason."""
        order.order_id = self._next_order_id
        self._next_order_id += 1

        # Rule 1: Lot size (整手, 100 shares)
        if order.quantity % self.cost.lot_size != 0:
            order.status = OrderStatus.REJECTED
            order.reject_reason = (
                f"Quantity {order.quantity} not a multiple of "
                f"{self.cost.lot_size}"
            )
            return order

        # Rule 2: Quantity must be positive
        if order.quantity <= 0:
            order.status = OrderStatus.REJECTED
            order.reject_reason = "Quantity must be positive"
            return order

        # Rule 3: Stock must not be suspended today
        if ctx.is_suspended(order.symbol):
            order.status = OrderStatus.REJECTED
            order.reject_reason = f"{order.symbol} is suspended today"
            return order

        # Rule 4: Price limit check
        prev_close = ctx.get_prev_close(order.symbol)
        if prev_close > 0 and order.limit_price is not None:
            limit_down, limit_up = self._price_limits(
                prev_close, order.board
            )
            if order.limit_price > limit_up:
                order.status = OrderStatus.REJECTED
                order.reject_reason = (
                    f"Limit price {order.limit_price:.2f} exceeds "
                    f"upper limit {limit_up:.2f} (prev close {prev_close:.2f})"
                )
                return order
            if order.limit_price < limit_down:
                order.status = OrderStatus.REJECTED
                order.reject_reason = (
                    f"Limit price {order.limit_price:.2f} below "
                    f"lower limit {limit_down:.2f} (prev close {prev_close:.2f})"
                )
                return order

        # Rule 5: SELL — must have enough AVAILABLE shares (T+1)
        if order.side == OrderSide.SELL:
            available = ctx.shares_available(order.symbol)
            if order.quantity > available:
                order.status = OrderStatus.REJECTED
                order.reject_reason = (
                    f"T+1 constraint: {order.quantity} shares requested "
                    f"but only {available} available for sale"
                )
                return order

        # Rule 6: BUY — must have enough cash
        if order.side == OrderSide.BUY:
            estimated_cost = order.quantity * (
                order.limit_price or ctx.get_open_price(order.symbol)
            ) + self.cost.buy_cost(
                order.quantity * (order.limit_price or ctx.get_open_price(order.symbol))
            )
            if estimated_cost > ctx.cash:
                order.status = OrderStatus.REJECTED
                order.reject_reason = (
                    f"Insufficient cash: need {estimated_cost:.2f} "
                    f"but have {ctx.cash:.2f}"
                )
                return order

        # All rules passed — order is PENDING (fills at open price later)
        order.status = OrderStatus.PENDING
        return order

    # ---- order filling ----

    def fill_order(self, order: Order, ctx: TradingContext) -> Order:
        """Attempt to fill a pending order at today's open price.

        If the open price is at the daily limit in the trading direction:
        - BUY at 涨停: only fills with P(fill_prob_at_limit)
        - SELL at 跌停: only fills with P(fill_prob_at_limit)
        """
        if order.status != OrderStatus.PENDING:
            return order

        open_price = ctx.get_open_price(order.symbol)
        if open_price <= 0:
            order.status = OrderStatus.REJECTED
            order.reject_reason = f"No valid open price for {order.symbol}"
            return order

        prev_close = ctx.get_prev_close(order.symbol)
        limit_down, limit_up = self._price_limits(prev_close, order.board)

        # Check limit-lock liquidity
        if order.side == OrderSide.BUY and open_price >= limit_up:
            if self._rng.random() > self.fill_prob_at_limit:
                order.status = OrderStatus.EXPIRED
                order.reject_reason = (
                    f"涨停板 liquidity: {order.symbol} at upper limit {limit_up:.2f}"
                )
                return order
        elif order.side == OrderSide.SELL and open_price <= limit_down:
            if self._rng.random() > self.fill_prob_at_limit:
                order.status = OrderStatus.EXPIRED
                order.reject_reason = (
                    f"跌停板 liquidity: {order.symbol} at lower limit {limit_down:.2f}"
                )
                return order

        # Fill at open price
        order.fill_price = open_price
        order.fill_date = ctx.date
        order.status = OrderStatus.FILLED
        return order

    # ---- position update ----

    def apply_fill(self, order: Order, ctx: TradingContext) -> TradingContext:
        """Apply a filled order to the trading context (mutating positions/cash)."""
        if order.status != OrderStatus.FILLED or order.fill_price is None:
            return ctx

        trade_value = order.quantity * order.fill_price

        if order.side == OrderSide.BUY:
            cost = self.cost.buy_cost(trade_value)
            ctx.cash -= (trade_value + cost)

            # Update position
            if order.symbol not in ctx.positions:
                ctx.positions[order.symbol] = Position(
                    symbol=order.symbol, board=order.board
                )
            pos = ctx.positions[order.symbol]
            total_cost_old = pos.avg_cost * pos.shares
            pos.shares += order.quantity
            pos.avg_cost = (
                (total_cost_old + trade_value + cost) / pos.shares
                if pos.shares > 0 else 0.0
            )
            # T+1: shares_available does NOT increase until next trading day
            # Record pending settlement
            next_td = ctx.calendar.nth_trading_day(ctx.date, 1)
            ctx.pending_settlements.append(PendingSettlement(
                symbol=order.symbol,
                shares=order.quantity,
                settle_date=next_td,
            ))

        elif order.side == OrderSide.SELL:
            cost = self.cost.sell_cost(trade_value)
            ctx.cash += (trade_value - cost)

            pos = ctx.positions[order.symbol]
            pos.shares -= order.quantity
            pos.shares_available -= order.quantity
            # Remove empty positions
            if pos.shares <= 0:
                del ctx.positions[order.symbol]

        return ctx

    # ---- settlement ----

    def settle(self, ctx: TradingContext) -> TradingContext:
        """Process T+1 settlements: make shares available that were
        bought on the previous trading day."""
        for settlement in ctx.pending_settlements[:]:
            if settlement.settle_date <= ctx.date:
                if settlement.symbol in ctx.positions:
                    pos = ctx.positions[settlement.symbol]
                    pos.shares_available += settlement.shares
                ctx.pending_settlements.remove(settlement)
        return ctx

    # ---- helpers ----

    @staticmethod
    def _price_limits(prev_close: float, board: Board) -> tuple[float, float]:
        """Return (limit_down, limit_up) rounded to 2 decimals."""
        if prev_close <= 0:
            return (0.0, float("inf"))
        pct = board.limit_pct
        limit_up = round(prev_close * (1 + pct), 2)
        limit_down = round(prev_close * (1 - pct), 2)
        return (max(limit_down, 0.01), limit_up)

    @staticmethod
    def theoretical_open(ctx: TradingContext, symbol: str) -> float:
        """Default execution model: use today's open price."""
        return ctx.get_open_price(symbol)

    @staticmethod
    def get_board(code: str, is_st: bool = False) -> Board:
        """Determine board type from stock code."""
        return Board.from_symbol(code, is_st)
