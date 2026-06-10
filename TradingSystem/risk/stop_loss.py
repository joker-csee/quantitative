"""Stop-loss engine: evaluates position exit conditions daily.

Three stop types:
  - Fixed: exit when loss exceeds -X% from entry
  - Trailing: exit when price falls -Y% from recent high
  - Time: exit after holding for Z trading days (avoid value traps)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Optional


class StopType(str, Enum):
    FIXED = "fixed"
    TRAILING = "trailing"
    TIME = "time"
    PROFIT_TAKE = "profit_take"


class PositionAction(str, Enum):
    KEEP = "keep"
    EXIT = "exit"
    REDUCE_HALF = "reduce_half"


@dataclass
class StopLossRule:
    """A single stop-loss rule."""
    stop_type: StopType
    threshold: float          # e.g., 0.08 for 8% stop-loss
    enabled: bool = True

    def describe(self) -> str:
        if self.stop_type == StopType.FIXED:
            return f"Fixed stop at -{self.threshold:.1%}"
        if self.stop_type == StopType.TRAILING:
            return f"Trailing stop at -{self.threshold:.1%} from high"
        if self.stop_type == StopType.TIME:
            return f"Time stop after {int(self.threshold)} days"
        if self.stop_type == StopType.PROFIT_TAKE:
            return f"Profit take at +{self.threshold:.1%}"
        return "unknown"


@dataclass
class PositionTracker:
    """Tracks a single position for stop-loss evaluation."""
    symbol: str
    entry_date: date
    entry_price: float
    current_shares: int
    highest_price: float           # Trailing high since entry
    days_held: int = 0
    current_price: float = 0.0
    unrealized_pnl_pct: float = 0.0

    def update(self, current_date: date, current_price: float) -> None:
        """Update tracker for a new day."""
        self.current_price = current_price
        self.days_held = (current_date - self.entry_date).days
        if current_price > self.highest_price:
            self.highest_price = current_price
        if self.entry_price > 0:
            self.unrealized_pnl_pct = (
                current_price / self.entry_price - 1.0
            )


class StopLossEngine:
    """Evaluates stop-loss rules for all positions daily.

    Usage:
        engine = StopLossEngine()
        engine.add_rule(StopLossRule(StopType.FIXED, 0.08))
        engine.register_entry("000001", date, price, shares)

        # Each day:
        actions = engine.evaluate(date, {"000001": 10.5})
        for symbol, action in actions.items():
            if action != PositionAction.KEEP:
                # liquidate or reduce position
    """

    def __init__(self):
        self.rules: list[StopLossRule] = []
        self.trackers: dict[str, PositionTracker] = {}

    def add_rule(self, rule: StopLossRule) -> None:
        self.rules.append(rule)

    def clear_rules(self) -> None:
        self.rules.clear()

    def register_entry(
        self, symbol: str, entry_date: date,
        entry_price: float, shares: int
    ) -> None:
        """Register a new position entry."""
        self.trackers[symbol] = PositionTracker(
            symbol=symbol,
            entry_date=entry_date,
            entry_price=entry_price,
            current_shares=shares,
            highest_price=entry_price,
        )

    def register_exit(self, symbol: str) -> None:
        """Remove a position tracker on exit."""
        self.trackers.pop(symbol, None)

    def update_shares(self, symbol: str, shares: int) -> None:
        """Update share count after partial fill."""
        if symbol in self.trackers:
            self.trackers[symbol].current_shares = shares
            if shares <= 0:
                self.register_exit(symbol)

    def evaluate(
        self, current_date: date, prices: dict[str, float]
    ) -> dict[str, PositionAction]:
        """Evaluate all positions against all rules.

        Returns:
            {symbol: action} — only includes non-KEEP actions.
        """
        actions: dict[str, PositionAction] = {}

        for symbol, tracker in list(self.trackers.items()):
            price = prices.get(symbol, 0.0)
            if price <= 0:
                # Can't evaluate without price; skip
                continue
            tracker.update(current_date, price)

            for rule in self.rules:
                if not rule.enabled:
                    continue
                action = self._evaluate_rule(rule, tracker)
                if action != PositionAction.KEEP:
                    # Take the most severe action
                    current = actions.get(symbol, PositionAction.KEEP)
                    if action == PositionAction.EXIT:
                        actions[symbol] = PositionAction.EXIT
                    elif (
                        action == PositionAction.REDUCE_HALF
                        and current != PositionAction.EXIT
                    ):
                        actions[symbol] = PositionAction.REDUCE_HALF
                    break  # First triggered rule wins

        return actions

    def _evaluate_rule(
        self, rule: StopLossRule, tracker: PositionTracker
    ) -> PositionAction:
        """Evaluate a single rule against a position."""
        if rule.stop_type == StopType.FIXED:
            # Exit when loss exceeds threshold
            if tracker.unrealized_pnl_pct <= -rule.threshold:
                return PositionAction.EXIT

        elif rule.stop_type == StopType.TRAILING:
            # Exit when price falls threshold% below highest price
            if tracker.highest_price > 0:
                drawdown = (
                    tracker.current_price / tracker.highest_price - 1.0
                )
                if drawdown <= -rule.threshold:
                    return PositionAction.EXIT

        elif rule.stop_type == StopType.TIME:
            # Exit after holding too long
            if tracker.days_held >= rule.threshold:
                return PositionAction.EXIT

        elif rule.stop_type == StopType.PROFIT_TAKE:
            # Take profit at target
            if tracker.unrealized_pnl_pct >= rule.threshold:
                return PositionAction.EXIT

        return PositionAction.KEEP

    def get_active_symbols(self) -> list[str]:
        return list(self.trackers.keys())

    def get_tracker(self, symbol: str) -> Optional[PositionTracker]:
        return self.trackers.get(symbol)


def default_stop_loss_rules() -> list[StopLossRule]:
    """Default stop-loss rules for A-share medium-frequency strategies."""
    return [
        StopLossRule(StopType.FIXED, threshold=0.08),       # -8% fixed stop
        StopLossRule(StopType.TRAILING, threshold=0.10),    # -10% trailing stop
        StopLossRule(StopType.TIME, threshold=40),          # Exit after 40 trading days
        StopLossRule(StopType.PROFIT_TAKE, threshold=0.30), # Take profit at +30%
    ]
