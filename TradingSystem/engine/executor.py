"""Order executor: converts target portfolio weights into concrete orders.

Handles:
  - Lot size rounding (floor to 100-share multiples)
  - Sells-first-then-buys sequencing (free cash before buying)
  - Cash reservation for trading costs
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

from engine.context import Order, OrderSide, TradingContext, Board
from config.costs import CostConfig, DEFAULT_COST


@dataclass
class ExecutionPlan:
    """Result of computing orders from target weights."""
    date: date
    target_weights: dict[str, float]       # target allocation per symbol
    sells: list[Order]                      # sell orders (execute first)
    buys: list[Order]                       # buy orders (execute after sells)
    notes: list[str]                        # execution notes / warnings


class OrderExecutor:
    """Convert target weights into executable orders."""

    def __init__(self, cost_config: Optional[CostConfig] = None):
        self.cost = cost_config or DEFAULT_COST

    def compute_orders(
        self,
        target_weights: dict[str, float],
        ctx: TradingContext,
        max_positions: int = 20,
        min_weight: float = 0.01,
    ) -> ExecutionPlan:
        """Compute buy/sell orders to move from current positions to target.

        Args:
            target_weights: {symbol: target_weight} where weights sum to <= 1.0
            ctx: Current trading context
            max_positions: Cap on number of holdings
            min_weight: Minimum target weight to consider (skip tiny positions)
        """
        notes: list[str] = []
        total_equity = ctx.total_equity

        # Filter: keep top N by weight, remove weights below threshold
        filtered = {
            s: w for s, w in sorted(
                target_weights.items(), key=lambda x: x[1], reverse=True
            )[:max_positions]
            if w >= min_weight
        }

        # Ensure weights don't exceed 1.0
        total_w = sum(filtered.values())
        if total_w > 1.0:
            notes.append(f"Weight sum {total_w:.3f} > 1.0, rescaling")
            filtered = {s: w / total_w for s, w in filtered.items()}

        # Current weights
        current_weights = {}
        for sym, pos in ctx.positions.items():
            w = pos.shares * ctx.get_price(sym) / total_equity if total_equity > 0 else 0
            if w > 0.001:  # only track > 0.1%
                current_weights[sym] = w

        # Determine sells: positions to reduce or exit
        sells: list[Order] = []
        all_symbols = set(current_weights.keys()) | set(filtered.keys())
        available_cash_after_sells = ctx.cash  # Will be updated iteratively

        for sym in all_symbols:
            curr_w = current_weights.get(sym, 0.0)
            target_w = filtered.get(sym, 0.0)
            diff_w = curr_w - target_w

            if diff_w > 0.001:  # Reduce position
                sell_value = diff_w * total_equity
                price = ctx.get_open_price(sym)
                if price <= 0:
                    notes.append(f"Skip sell {sym}: no valid price")
                    continue
                raw_shares = sell_value / price
                # Cap by T+1 available shares (can't sell what hasn't settled)
                max_sellable = ctx.shares_available(sym)
                raw_shares = min(raw_shares, max_sellable)
                shares = self.cost.round_down_to_lot(raw_shares)
                if shares > 0:
                    sells.append(Order(
                        symbol=sym,
                        side=OrderSide.SELL,
                        quantity=shares,
                        submit_date=ctx.date,
                        board=self._get_board(sym),
                        limit_price=price,
                    ))
                    available_cash_after_sells += shares * price * 0.995  # approximate after costs

        # Determine buys: positions to add or increase
        buys: list[Order] = []
        for sym, target_w in filtered.items():
            curr_w = current_weights.get(sym, 0.0)
            diff_w = target_w - curr_w

            if diff_w > 0.001:  # Increase position
                buy_value = diff_w * total_equity
                # Cap buy value by available cash
                if buy_value > available_cash_after_sells * 0.95:
                    buy_value = available_cash_after_sells * 0.95
                    if buy_value <= 0:
                        notes.append(f"Skip buy {sym}: no cash available")
                        continue
                price = ctx.get_open_price(sym)
                if price <= 0:
                    notes.append(f"Skip buy {sym}: no valid price")
                    continue
                raw_shares = buy_value / price
                shares = self.cost.round_down_to_lot(raw_shares)
                if shares > 0:
                    buys.append(Order(
                        symbol=sym,
                        side=OrderSide.BUY,
                        quantity=shares,
                        submit_date=ctx.date,
                        board=self._get_board(sym),
                        limit_price=price,
                    ))
                    available_cash_after_sells -= shares * price * 1.005  # approximate after costs

        return ExecutionPlan(
            date=ctx.date,
            target_weights=filtered,
            sells=sells,
            buys=buys,
            notes=notes,
        )

    @staticmethod
    def _get_board(code: str, is_st: bool = False) -> Board:
        return Board.from_symbol(code, is_st)
