"""Tests for risk management modules."""

from datetime import date
import pytest

from risk.stop_loss import (
    StopLossEngine, StopLossRule, StopType,
    PositionAction, PositionTracker, default_stop_loss_rules,
)
from risk.circuit import CircuitBreaker
from risk.manager import RiskManager, RiskConfig


class TestStopLossEngine:
    def test_register_and_evaluate(self):
        engine = StopLossEngine()
        engine.add_rule(StopLossRule(StopType.FIXED, 0.08))
        engine.register_entry("000001", date(2024, 1, 2), 10.0, 100)

        # No trigger at entry price
        actions = engine.evaluate(date(2024, 1, 3), {"000001": 9.9})
        assert len(actions) == 0

        # Trigger: -8% loss
        actions = engine.evaluate(date(2024, 1, 5), {"000001": 9.1})
        assert actions.get("000001") == PositionAction.EXIT

    def test_trailing_stop(self):
        engine = StopLossEngine()
        engine.add_rule(StopLossRule(StopType.TRAILING, 0.10))
        engine.register_entry("000001", date(2024, 1, 2), 10.0, 100)

        # Price rises to 12.0 → high = 12.0
        actions = engine.evaluate(date(2024, 1, 10), {"000001": 12.0})
        assert len(actions) == 0  # No trigger (up from entry)

        # Price drops to 10.7 → 10.7/12.0 - 1 = -10.8% → TRIGGER
        actions = engine.evaluate(date(2024, 1, 15), {"000001": 10.7})
        assert actions.get("000001") == PositionAction.EXIT

    def test_time_stop(self):
        engine = StopLossEngine()
        engine.add_rule(StopLossRule(StopType.TIME, 10))
        engine.register_entry("000001", date(2024, 1, 2), 10.0, 100)

        # Day 5 (held for 3 days): no trigger
        actions = engine.evaluate(date(2024, 1, 5), {"000001": 10.0})
        assert len(actions) == 0

        # Day 15 (held for 13 days): trigger
        actions = engine.evaluate(date(2024, 1, 15), {"000001": 10.0})
        assert actions.get("000001") == PositionAction.EXIT

    def test_profit_take(self):
        engine = StopLossEngine()
        engine.add_rule(StopLossRule(StopType.PROFIT_TAKE, 0.30))
        engine.register_entry("000001", date(2024, 1, 2), 10.0, 100)

        # +35% gain: trigger
        actions = engine.evaluate(date(2024, 1, 20), {"000001": 13.5})
        assert actions.get("000001") == PositionAction.EXIT

    def test_register_exit(self):
        engine = StopLossEngine()
        engine.register_entry("000001", date(2024, 1, 2), 10.0, 100)
        engine.register_exit("000001")
        assert "000001" not in engine.trackers

    def test_default_rules(self):
        rules = default_stop_loss_rules()
        assert len(rules) == 4
        types = {r.stop_type for r in rules}
        assert types == {StopType.FIXED, StopType.TRAILING, StopType.TIME, StopType.PROFIT_TAKE}

    def test_position_tracker_updates(self):
        t = PositionTracker("000001", date(2024, 1, 2), 10.0, 100, 10.0)
        t.update(date(2024, 1, 5), 10.5)
        assert t.current_price == 10.5
        assert t.highest_price == 10.5
        assert t.days_held == 3
        assert abs(t.unrealized_pnl_pct - 0.05) < 0.01


class TestCircuitBreaker:
    def test_no_trigger_on_normal_day(self):
        cb = CircuitBreaker(max_drawdown=0.20, initial_equity=100_000)
        state = cb.update(101_000, 0.01)
        assert not state.triggered
        assert state.drawdown == 0.0

    def test_drawdown_trigger(self):
        # Use high max_daily_loss so drawdown triggers first
        cb = CircuitBreaker(max_drawdown=0.20, max_daily_loss=0.50,
                           initial_equity=100_000)
        cb.update(105_000, 0.05)  # peak = 105k
        state = cb.update(83_000, -0.05)  # dd = (83-105)/105 = -20.95%
        assert state.triggered
        assert state.halted
        assert "Max drawdown" in state.trigger_reason

    def test_daily_loss_trigger(self):
        cb = CircuitBreaker(max_daily_loss=0.05, initial_equity=100_000,
                           enable_daily_loss=True)
        state = cb.update(94_000, -0.06)
        assert state.triggered

    def test_consecutive_losses_trigger(self):
        cb = CircuitBreaker(max_consecutive_losses=3, initial_equity=100_000)
        cb.update(99_000, -0.01)
        cb.update(98_000, -0.0101)
        state = cb.update(97_000, -0.0102)
        # max_consecutive_losses > 0 enables the check
        assert state.triggered
        assert "consecutive" in state.trigger_reason.lower()

    def test_positive_day_resets_consecutive(self):
        cb = CircuitBreaker(max_consecutive_losses=3, initial_equity=100_000)
        cb.update(99_000, -0.01)
        cb.update(100_000, 0.0101)
        assert cb.state.consecutive_losses == 0

    def test_consecutive_losses_disabled_by_default(self):
        cb = CircuitBreaker(initial_equity=100_000)
        for _ in range(10):
            cb.update(99_000, -0.001)
        assert not cb.state.triggered, '0=max should disable consecutive check'

    def test_reset(self):
        cb = CircuitBreaker(max_daily_loss=0.01, initial_equity=100_000,
                           enable_daily_loss=True)
        cb.update(90_000, -0.10)
        assert cb.state.halted
        cb.reset()
        assert not cb.state.halted


class TestRiskManager:
    def test_config_defaults(self):
        cfg = RiskConfig()
        assert cfg.fixed_stop_pct == 0.08
        assert cfg.max_portfolio_drawdown == 0.20

    def test_position_limit_check(self):
        mgr = RiskManager(RiskConfig(max_single_position_pct=0.10))
        from engine.context import TradingContext
        from data.calendar import TradeCalendar
        cal = TradeCalendar()
        ctx = TradingContext(date=date(2024, 6, 5), calendar=cal,
                            prices={}, open_prices={}, prev_close={})
        ok, reason = mgr.check_position_limit("000001", 0.05, ctx)
        assert ok
        ok2, reason2 = mgr.check_position_limit("000001", 0.15, ctx)
        assert not ok2
