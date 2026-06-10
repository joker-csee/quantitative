"""Tests for SimulatedBroker — A-share specific rule enforcement."""

from datetime import date

import pytest
import pandas as pd

from engine.context import (
    TradingContext, Position, Order, OrderSide, OrderStatus, Board
)
from engine.broker import SimulatedBroker
from data.calendar import TradeCalendar


@pytest.fixture
def cal():
    return TradeCalendar()


@pytest.fixture
def broker():
    return SimulatedBroker(seed=42)


@pytest.fixture
def ctx(cal):
    """A basic trading context for testing."""
    return TradingContext(
        date=date(2024, 6, 5),
        calendar=cal,
        prices={"000001": 10.0},
        open_prices={"000001": 10.0},
        prev_close={"000001": 9.5},
        cash=100_000.0,
        positions={},
    )


# ---- T+1 Enforcement ----

class TestT1Enforcement:
    def test_cannot_sell_before_buy_settles(self, broker, ctx):
        """Buy today — can't sell today. Must wait for settlement."""
        # Manually add a position bought TODAY (shares_available = 0)
        ctx.positions["000001"] = Position(
            symbol="000001", shares=100, shares_available=0,  # locked!
            avg_cost=9.0, board=Board.MAIN
        )

        order = Order(
            symbol="000001", side=OrderSide.SELL, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.REJECTED
        assert "T+1" in result.reject_reason

    def test_can_sell_after_settlement(self, broker, ctx):
        """Available shares can be sold."""
        ctx.positions["000001"] = Position(
            symbol="000001", shares=100, shares_available=100,
            avg_cost=9.0, board=Board.MAIN
        )

        order = Order(
            symbol="000001", side=OrderSide.SELL, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.PENDING

    def test_can_sell_partial_available(self, broker, ctx):
        """Can only sell up to shares_available, not total shares."""
        ctx.positions["000001"] = Position(
            symbol="000001", shares=300, shares_available=100,
            avg_cost=9.0, board=Board.MAIN
        )
        # Try to sell 200 when only 100 available
        order = Order(
            symbol="000001", side=OrderSide.SELL, quantity=200,
            submit_date=ctx.date, board=Board.MAIN,
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.REJECTED
        assert "T+1" in result.reject_reason

        # Sell 100 should work
        order2 = Order(
            symbol="000001", side=OrderSide.SELL, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
        )
        result2 = broker.submit_order(order2, ctx)
        assert result2.status == OrderStatus.PENDING


# ---- Price Limits ----

class TestPriceLimits:
    def test_buy_above_upper_limit_rejected(self, broker, ctx):
        """Main board: ±10%. prev_close=9.5 -> limit_up=10.45"""
        order = Order(
            symbol="000001", side=OrderSide.BUY, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
            limit_price=11.0,  # 10.45 + some
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.REJECTED
        assert "upper limit" in result.reject_reason.lower()

    def test_sell_below_lower_limit_rejected(self, broker, ctx):
        """prev_close=9.5 -> limit_down=8.55"""
        ctx.positions["000001"] = Position(
            symbol="000001", shares=100, shares_available=100,
            avg_cost=10.0, board=Board.MAIN
        )
        order = Order(
            symbol="000001", side=OrderSide.SELL, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
            limit_price=8.0,  # below 8.55
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.REJECTED
        assert "lower limit" in result.reject_reason.lower()

    def test_within_limit_accepted(self, broker, ctx):
        order = Order(
            symbol="000001", side=OrderSide.BUY, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
            limit_price=10.0,  # within 8.55-10.45
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.PENDING

    def test_gem_board_20_percent(self, broker, ctx):
        """创业板 300xxx: ±20%"""
        ctx.prev_close["300001"] = 10.0
        ctx.open_prices["300001"] = 12.0
        ctx.prices["300001"] = 12.0
        order = Order(
            symbol="300001", side=OrderSide.BUY, quantity=100,
            submit_date=ctx.date, board=Board.GEM,
            limit_price=12.0,  # ±20% = 8.0-12.0, within limit
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.PENDING

    def test_st_board_5_percent(self, broker, ctx):
        """ST stocks: ±5%"""
        ctx.prev_close["600001"] = 10.0
        ctx.open_prices["600001"] = 10.5
        ctx.prices["600001"] = 10.5
        order = Order(
            symbol="600001", side=OrderSide.BUY, quantity=100,
            submit_date=ctx.date, board=Board.ST,
            limit_price=10.6,  # limit_up = 10.50
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.REJECTED


# ---- Lot Size ----

class TestLotSize:
    def test_not_multiple_of_100_rejected(self, broker, ctx):
        order = Order(
            symbol="000001", side=OrderSide.BUY, quantity=150,
            submit_date=ctx.date, board=Board.MAIN,
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.REJECTED
        assert "not a multiple" in result.reject_reason.lower()

    def test_exact_lot_accepted(self, broker, ctx):
        order = Order(
            symbol="000001", side=OrderSide.BUY, quantity=200,
            submit_date=ctx.date, board=Board.MAIN,
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.PENDING

    def test_zero_quantity_rejected(self, broker, ctx):
        order = Order(
            symbol="000001", side=OrderSide.BUY, quantity=0,
            submit_date=ctx.date, board=Board.MAIN,
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.REJECTED


# ---- Suspension ----

class TestSuspension:
    def test_suspended_stock_rejected(self, broker, ctx):
        ctx.suspended_today.add("000001")
        order = Order(
            symbol="000001", side=OrderSide.BUY, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.REJECTED
        assert "suspended" in result.reject_reason.lower()


# ---- Cash Constraint ----

class TestCashConstraint:
    def test_insufficient_cash_rejected(self, broker, ctx):
        ctx.cash = 500.0  # Only 500 cash
        order = Order(
            symbol="000001", side=OrderSide.BUY, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
            limit_price=10.0,  # Need ~1000 + costs
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.REJECTED
        assert "Insufficient cash" in result.reject_reason

    def test_sufficient_cash_accepted(self, broker, ctx):
        ctx.cash = 100_000.0
        order = Order(
            symbol="000001", side=OrderSide.BUY, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
            limit_price=10.0,
        )
        result = broker.submit_order(order, ctx)
        assert result.status == OrderStatus.PENDING


# ---- Fill Mechanics ----

class TestFillOrder:
    def test_fill_at_open_price(self, broker, ctx):
        ctx.open_prices["000001"] = 10.0
        order = Order(
            symbol="000001", side=OrderSide.BUY, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
            status=OrderStatus.PENDING,
        )
        result = broker.fill_order(order, ctx)
        assert result.status == OrderStatus.FILLED
        assert result.fill_price == 10.0
        assert result.fill_date == ctx.date

    def test_no_open_price_rejected(self, broker, ctx):
        ctx.open_prices.pop("000001", None)
        ctx.prices.pop("000001", None)
        order = Order(
            symbol="000001", side=OrderSide.BUY, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
            status=OrderStatus.PENDING,
        )
        result = broker.fill_order(order, ctx)
        assert result.status == OrderStatus.REJECTED


# ---- Apply Fill ----

class TestApplyFill:
    def test_buy_increases_position(self, broker, ctx):
        order = Order(
            symbol="000001", side=OrderSide.BUY, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
            status=OrderStatus.FILLED, fill_price=10.0,
            fill_date=ctx.date,
        )
        initial_cash = ctx.cash
        broker.apply_fill(order, ctx)
        assert "000001" in ctx.positions
        assert ctx.positions["000001"].shares == 100
        assert ctx.positions["000001"].shares_available == 0  # T+1!
        assert ctx.cash < initial_cash  # Cost deducted

    def test_sell_decreases_position(self, broker, ctx):
        ctx.positions["000001"] = Position(
            symbol="000001", shares=200, shares_available=200,
            avg_cost=9.0, board=Board.MAIN
        )
        initial_cash = ctx.cash
        order = Order(
            symbol="000001", side=OrderSide.SELL, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
            status=OrderStatus.FILLED, fill_price=11.0,
            fill_date=ctx.date,
        )
        broker.apply_fill(order, ctx)
        assert ctx.positions["000001"].shares == 100
        assert ctx.positions["000001"].shares_available == 100  # 200-100
        assert ctx.cash > initial_cash  # Proceeds received

    def test_sell_full_position_removes_it(self, broker, ctx):
        ctx.positions["000001"] = Position(
            symbol="000001", shares=100, shares_available=100,
            avg_cost=9.0, board=Board.MAIN
        )
        order = Order(
            symbol="000001", side=OrderSide.SELL, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
            status=OrderStatus.FILLED, fill_price=10.0,
            fill_date=ctx.date,
        )
        broker.apply_fill(order, ctx)
        assert "000001" not in ctx.positions  # Fully exited


# ---- Settlement ----

class TestSettlement:
    def test_bought_shares_available_next_trading_day(self, broker, ctx, cal):
        """T+1: shares bought today become available next trading day."""
        ctx.calendar = cal
        order = Order(
            symbol="000001", side=OrderSide.BUY, quantity=100,
            submit_date=ctx.date, board=Board.MAIN,
            status=OrderStatus.FILLED, fill_price=10.0,
            fill_date=ctx.date,
        )
        broker.apply_fill(order, ctx)

        # Today: shares_available = 0
        assert ctx.positions["000001"].shares_available == 0
        assert len(ctx.pending_settlements) == 1

        # Advance to next trading day + settle
        # ctx.date is currently a trading day, so nth_trading_day(1)
        # gives the NEXT one (June 6, not June 5 again)
        next_day = cal.nth_trading_day(ctx.date, 1)
        assert next_day != ctx.date, f"Should advance: {ctx.date} -> {next_day}"
        ctx.date = next_day
        broker.settle(ctx)

        # Now shares are available
        assert ctx.positions["000001"].shares_available == 100
        assert len(ctx.pending_settlements) == 0


# ---- Board Detection ----

class TestBoardDetection:
    def test_main_board(self):
        assert Board.from_symbol("600519") == Board.MAIN
        assert Board.from_symbol("000001") == Board.MAIN

    def test_gem_board(self):
        assert Board.from_symbol("300001") == Board.GEM

    def test_star_board(self):
        assert Board.from_symbol("688001") == Board.STAR

    def test_st_board(self):
        assert Board.from_symbol("600519", is_st=True) == Board.ST

    def test_bse_board(self):
        assert Board.from_symbol("800001") == Board.BSE

    def test_limit_pct(self):
        assert Board.MAIN.limit_pct == 0.10
        assert Board.GEM.limit_pct == 0.20
        assert Board.ST.limit_pct == 0.05
