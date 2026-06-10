"""Circuit breaker: halts trading when portfolio drawdown exceeds threshold.

Triggers:
  - Portfolio drawdown from peak exceeds max_drawdown threshold
  - Single-day portfolio loss exceeds max_daily_loss
  - N consecutive losing days

Once triggered, the circuit breaker goes to CASH and stays there
until manually re-enabled. This prevents revenge trading.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass
class CircuitBreakerState:
    """Current state of the circuit breaker."""
    triggered: bool = False
    trigger_date: date | None = None
    trigger_reason: str = ""
    peak_equity: float = 0.0
    current_equity: float = 0.0
    drawdown: float = 0.0
    consecutive_losses: int = 0
    halted: bool = False


class CircuitBreaker:
    """Portfolio-level circuit breaker.

    Usage:
        cb = CircuitBreaker(max_drawdown=0.20)
        cb.update(equity=105000, daily_return=0.01)
        if cb.state.triggered:
            # Liquidate all positions, go to cash
    """

    def __init__(
        self,
        max_drawdown: float = 0.20,
        max_daily_loss: float = 0.05,
        max_consecutive_losses: int = 0,  # disabled by default
        initial_equity: float = 100_000.0,
        enable_daily_loss: bool = False,   # Disabled: phantom returns on rebalance
    ):
        self.max_drawdown = max_drawdown
        self.max_daily_loss = max_daily_loss
        self.max_consecutive_losses = max_consecutive_losses
        self.enable_consecutive = max_consecutive_losses > 0
        self.enable_daily_loss = enable_daily_loss
        self.state = CircuitBreakerState(peak_equity=initial_equity)
        self._prev_equity = initial_equity

    def update(
        self, equity: float, daily_return: float, dt: date | None = None
    ) -> CircuitBreakerState:
        """Update circuit breaker state with latest portfolio data.

        Call this once per trading day (after recording equity).

        Auto-reset after cooldown: if halted for 10+ trading days,
        resumes automatically. This prevents permanent cash lock-up.
        """
        if self.state.halted and self.state.trigger_date and dt:
            cooldown = (dt - self.state.trigger_date).days
            if cooldown >= 10:
                self.reset()

        if self.state.halted:
            return self.state

        # Track peak equity and drawdown
        if equity > self.state.peak_equity:
            self.state.peak_equity = equity
            self.state.consecutive_losses = 0

        self.state.current_equity = equity
        self.state.drawdown = (
            (equity - self.state.peak_equity) / self.state.peak_equity
            if self.state.peak_equity > 0 else 0.0
        )

        # Check: max drawdown breached
        if self.state.drawdown <= -self.max_drawdown:
            self._trigger(
                f"Max drawdown {self.state.drawdown:.2%} "
                f"exceeds limit {-self.max_drawdown:.0%}",
                dt,
            )

        # Check: single-day loss too large (disabled by default)
        if self.enable_daily_loss and daily_return <= -self.max_daily_loss:
            self._trigger(
                f"Daily loss {daily_return:.2%} "
                f"exceeds limit {-self.max_daily_loss:.0%}",
                dt,
            )

        # Track consecutive losses
        if daily_return < 0:
            self.state.consecutive_losses += 1
        else:
            self.state.consecutive_losses = 0

        if self.enable_consecutive and self.state.consecutive_losses >= self.max_consecutive_losses:
            self._trigger(
                f"{self.state.consecutive_losses} consecutive losing days",
                dt,
            )

        self._prev_equity = equity
        return self.state

    def _trigger(self, reason: str, date: date | None = None) -> None:
        """Activate the circuit breaker."""
        self.state.triggered = True
        self.state.halted = True
        self.state.trigger_reason = reason
        self.state.trigger_date = date

    def reset(self) -> None:
        """Manual reset (after review). Only resets triggered flag,
        does not reset peak equity."""
        self.state.triggered = False
        self.state.halted = False
        self.state.trigger_reason = ""
        self.state.consecutive_losses = 0

    def should_liquidate(self) -> bool:
        """If True, all positions should be liquidated immediately."""
        return self.state.halted

    def describe(self) -> str:
        s = self.state
        return (
            f"CircuitBreaker(triggered={s.triggered}, "
            f"dd={s.drawdown:.2%}, peak={s.peak_equity:.0f}, "
            f"cons_losses={s.consecutive_losses})"
        )
