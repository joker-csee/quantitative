"""Tests for PortfolioLedger."""

from datetime import date

import pytest
import pandas as pd

from engine.ledger import PortfolioLedger
from engine.context import Position, Order, OrderSide, OrderStatus


@pytest.fixture
def ledger():
    return PortfolioLedger(initial_capital=100_000.0)


class TestLedgerBasic:
    def test_initial_capital(self, ledger):
        assert ledger.initial_capital == 100_000.0
        assert ledger.final_equity == 100_000.0

    def test_record_daily(self, ledger):
        positions = {
            "000001": Position(symbol="000001", shares=100, shares_available=100,
                              avg_cost=9.0)
        }
        positions["000001"].shares = 100  # reset
        prices = {"000001": 10.0}

        rec = ledger.record_daily(date(2024, 6, 5), cash=99_000.0,
                                  positions=positions, prices=prices)
        assert rec.total_equity == 99_000.0 + 1000.0  # cash + position
        assert rec.num_positions == 1

    def test_record_daily_tracks_equity(self, ledger):
        rec1 = ledger.record_daily(date(2024, 6, 5), 100_000.0, {}, {})
        rec2 = ledger.record_daily(date(2024, 6, 6), 101_000.0, {}, {})
        # Daily return: (101000 - 100000) / 100000 = 0.01
        assert abs(rec2.daily_return - 0.01) < 0.001

    def test_drawdown_tracking(self, ledger):
        # Peak at 110k
        ledger.record_daily(date(2024, 6, 5), 110_000.0, {}, {})
        # Drop to 100k → dd = (100-110)/110 = -0.0909
        rec = ledger.record_daily(date(2024, 6, 6), 100_000.0, {}, {})
        assert rec.drawdown < -0.09

    def test_equity_curve_export(self, ledger):
        ledger.record_daily(date(2024, 6, 5), 100_000.0, {}, {})
        ledger.record_daily(date(2024, 6, 6), 101_000.0, {}, {})
        eq = ledger.get_equity_curve()
        assert len(eq) == 2
        assert list(eq.columns) == [
            "date", "cash", "position_value", "total_equity",
            "daily_return", "num_positions", "peak_equity", "drawdown"
        ]


class TestTradeLogging:
    def test_buy_then_sell_creates_trade_record(self, ledger):
        buy = Order(
            symbol="000001", side=OrderSide.BUY, quantity=100,
            submit_date=date(2024, 6, 5),
            status=OrderStatus.FILLED, fill_price=10.0,
            fill_date=date(2024, 6, 5),
        )
        ledger.record_fill(buy)

        sell = Order(
            symbol="000001", side=OrderSide.SELL, quantity=100,
            submit_date=date(2024, 6, 10),
            status=OrderStatus.FILLED, fill_price=11.0,
            fill_date=date(2024, 6, 10),
        )
        ledger.record_fill(sell)

        assert ledger.total_trades == 1
        trade = ledger.trades[0]
        assert trade.symbol == "000001"
        assert trade.shares == 100
        assert trade.exit_price == 11.0
        assert trade.gross_pnl > 0  # Bought at ~10, sold at 11

    def test_partial_sell_fifo(self, ledger):
        # Buy 200 shares
        ledger.record_fill(Order(
            symbol="000001", side=OrderSide.BUY, quantity=200,
            submit_date=date(2024, 6, 5),
            status=OrderStatus.FILLED, fill_price=10.0,
            fill_date=date(2024, 6, 5),
        ))
        # Sell 100 shares → FIFO
        ledger.record_fill(Order(
            symbol="000001", side=OrderSide.SELL, quantity=100,
            submit_date=date(2024, 6, 7),
            status=OrderStatus.FILLED, fill_price=11.0,
            fill_date=date(2024, 6, 7),
        ))
        # Should have 1 trade of 100 shares, 100 shares still open
        assert ledger.total_trades == 1
        assert ledger.trades[0].shares == 100

    def test_empty_trade_log(self, ledger):
        tl = ledger.get_trade_log()
        assert tl.empty

    def test_trade_log_with_data(self, ledger):
        ledger.record_fill(Order(
            symbol="000001", side=OrderSide.BUY, quantity=100,
            submit_date=date(2024, 6, 5),
            status=OrderStatus.FILLED, fill_price=10.0,
            fill_date=date(2024, 6, 5),
        ))
        ledger.record_fill(Order(
            symbol="000001", side=OrderSide.SELL, quantity=100,
            submit_date=date(2024, 6, 6),
            status=OrderStatus.FILLED, fill_price=10.5,
            fill_date=date(2024, 6, 6),
        ))
        tl = ledger.get_trade_log()
        assert len(tl) == 1
        assert tl.iloc[0]["net_pnl"] > 0


class TestStatistics:
    def test_win_rate(self, ledger):
        # Winning trade
        ledger.record_fill(Order(
            symbol="000001", side=OrderSide.BUY, quantity=100,
            submit_date=date(2024, 6, 5),
            status=OrderStatus.FILLED, fill_price=10.0,
            fill_date=date(2024, 6, 5),
        ))
        ledger.record_fill(Order(
            symbol="000001", side=OrderSide.SELL, quantity=100,
            submit_date=date(2024, 6, 6),
            status=OrderStatus.FILLED, fill_price=11.0,
            fill_date=date(2024, 6, 6),
        ))
        assert ledger.win_rate == 1.0

    def test_total_return(self, ledger):
        ledger.record_daily(date(2024, 1, 2), 101_000.0, {}, {})
        assert abs(ledger.total_return - 0.01) < 0.001
