"""Unified risk manager: combines stop-loss, circuit breaker, and limits.

Orchestrates all risk checks in the correct order each trading day:
  1. Circuit breaker check (portfolio-wide)
  2. Position-level stop-loss
  3. Position size / concentration limits (pre-trade)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from risk.stop_loss import (
    StopLossEngine, StopLossRule, StopType,
    PositionAction, PositionTracker, default_stop_loss_rules,
)
from risk.circuit import CircuitBreaker
from engine.context import TradingContext, Order, OrderSide


@dataclass
class RiskConfig:
    """All risk parameters in one place."""
    # Circuit breaker
    max_portfolio_drawdown: float = 0.20
    max_daily_loss: float = 0.05
    max_consecutive_losses: int = 0  # Disabled — trend followers have streaks

    # Position limits
    max_single_position_pct: float = 0.10    # Max 10% of portfolio in one stock
    max_total_positions: int = 10
    max_sector_exposure_pct: float = 0.30    # Max 30% in one sector

    # Stop-loss
    fixed_stop_pct: float = 0.08
    trailing_stop_pct: float = 0.10
    time_stop_days: int = 40
    profit_take_pct: float = 0.30

    def to_stop_loss_rules(self) -> list[StopLossRule]:
        return [
            StopLossRule(StopType.FIXED, self.fixed_stop_pct),
            StopLossRule(StopType.TRAILING, self.trailing_stop_pct),
            StopLossRule(StopType.TIME, float(self.time_stop_days)),
            StopLossRule(StopType.PROFIT_TAKE, self.profit_take_pct),
        ]


@dataclass
class RiskCheckResult:
    """Result of a risk check."""
    passed: bool
    reason: str = ""
    actions: dict[str, PositionAction] = field(default_factory=dict)
    # Orders to force-close positions (stop-loss triggered)
    force_sells: list[Order] = field(default_factory=list)
    circuit_triggered: bool = False


class RiskManager:
    """Unified risk manager for portfolio and position risk.

    Usage per trading day:
        result = risk_mgr.check(ctx)
        if result.circuit_triggered:
            # Liquidate everything
        for order in result.force_sells:
            # Submit these sell orders
    """

    def __init__(self, config: Optional[RiskConfig] = None,
                 initial_equity: float = 100_000.0):
        self.config = config or RiskConfig()
        self.stop_loss = StopLossEngine()
        self.circuit = CircuitBreaker(
            max_drawdown=self.config.max_portfolio_drawdown,
            max_daily_loss=self.config.max_daily_loss,
            max_consecutive_losses=self.config.max_consecutive_losses,
            initial_equity=initial_equity,
        )
        # Set up stop-loss rules
        for rule in self.config.to_stop_loss_rules():
            self.stop_loss.add_rule(rule)
        self.initial_equity = initial_equity

    def check(
        self, ctx: TradingContext, daily_return: float = 0.0
    ) -> RiskCheckResult:
        """Run all risk checks for the current trading day.

        Args:
            ctx: Current trading context
            daily_return: Today's portfolio daily return (for circuit breaker)

        Returns:
            RiskCheckResult with any required actions
        """
        result = RiskCheckResult(passed=True)

        # 1. Circuit breaker (portfolio level)
        cb_state = self.circuit.update(
            ctx.total_equity, daily_return, ctx.date
        )
        if cb_state.triggered:
            result.circuit_triggered = True
            result.passed = False
            result.reason = f"CIRCUIT BREAKER: {cb_state.trigger_reason}"
            # Generate force-sell orders for ALL positions
            for sym, pos in ctx.positions.items():
                if pos.shares_available > 0:
                    result.force_sells.append(Order(
                        symbol=sym,
                        side=OrderSide.SELL,
                        quantity=pos.shares_available,
                        submit_date=ctx.date,
                    ))
            return result

        # 2. Position-level stop-loss
        prices = ctx.prices
        stop_actions = self.stop_loss.evaluate(ctx.date, prices)
        for sym, action in stop_actions.items():
            pos = ctx.positions.get(sym)
            if not pos:
                continue
            if action == PositionAction.EXIT:
                result.force_sells.append(Order(
                    symbol=sym,
                    side=OrderSide.SELL,
                    quantity=pos.shares_available,
                    submit_date=ctx.date,
                ))
                result.actions[sym] = PositionAction.EXIT
            elif action == PositionAction.REDUCE_HALF:
                qty = pos.shares_available // 2
                qty = (qty // 100) * 100  # round to lot
                if qty > 0:
                    result.force_sells.append(Order(
                        symbol=sym,
                        side=OrderSide.SELL,
                        quantity=qty,
                        submit_date=ctx.date,
                    ))
                result.actions[sym] = PositionAction.REDUCE_HALF

        if result.force_sells:
            result.passed = False
            if not result.reason:
                result.reason = (
                    f"Stop-loss triggered for "
                    f"{len(result.force_sells)} positions"
                )

        return result

    def register_entry(
        self, symbol: str, entry_date: date,
        entry_price: float, shares: int
    ) -> None:
        """Notify risk manager of a new position."""
        self.stop_loss.register_entry(symbol, entry_date, entry_price, shares)

    def register_exit(self, symbol: str) -> None:
        """Notify risk manager of position exit."""
        self.stop_loss.register_exit(symbol)

    def check_position_limit(
        self, symbol: str, target_weight: float,
        ctx: TradingContext
    ) -> tuple[bool, str]:
        """Pre-trade check: is this position within limits?"""
        if target_weight > self.config.max_single_position_pct:
            return False, (
                f"Position weight {target_weight:.2%} exceeds "
                f"max {self.config.max_single_position_pct:.2%}"
            )

        current_positions = len([
            p for p in ctx.positions.values() if p.shares > 0
        ])
        if (
            symbol not in ctx.positions
            and current_positions >= self.config.max_total_positions
        ):
            return False, (
                f"Already at max positions ({self.config.max_total_positions})"
            )

        return True, "OK"

    def is_halted(self) -> bool:
        return self.circuit.state.halted

    def reset_circuit(self) -> None:
        self.circuit.reset()

    def describe(self) -> str:
        return (
            f"RiskManager(cb={self.circuit.describe()}, "
            f"n_stop_rules={len(self.stop_loss.rules)}, "
            f"active_positions={len(self.stop_loss.get_active_symbols())})"
        )
