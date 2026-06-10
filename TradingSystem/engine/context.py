"""Trading context data models — the core state of the backtest system.

Key A-share invariant: T+1 settlement is enforced via shares_available.
  - BUY today  -> shares_available stays 0 until NEXT trading day
  - SELL today -> can only sell shares_available (bought before today)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Optional

import pandas as pd


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class Board(str, Enum):
    """A-share board types, determining price limit rules."""
    MAIN = "main"       # 主板 ±10%
    GEM = "gem"         # 创业板 (300xxx) ±20%
    STAR = "star"       # 科创板 (688xxx) ±20%
    ST = "st"           # ST / *ST ±5%
    BSE = "bse"         # 北交所 (8xxxxx) ±30%

    @classmethod
    def from_symbol(cls, code: str, is_st: bool = False) -> "Board":
        if is_st:
            return cls.ST
        if code.startswith("300"):
            return cls.GEM
        if code.startswith("688"):
            return cls.STAR
        if code.startswith("8"):
            return cls.BSE
        return cls.MAIN

    @property
    def limit_pct(self) -> float:
        """Daily price limit percentage (decimal)."""
        return {
            Board.MAIN: 0.10,
            Board.GEM: 0.20,
            Board.STAR: 0.20,
            Board.ST: 0.05,
            Board.BSE: 0.30,
        }[self]


@dataclass
class Position:
    """A single position in a stock."""
    symbol: str
    shares: int = 0               # Total shares held
    shares_available: int = 0     # Shares that CAN be sold (T+1 enforced)
    avg_cost: float = 0.0         # Average cost per share
    board: Board = Board.MAIN

    @property
    def market_value(self) -> float:
        """Market value set externally by engine each day."""
        return self._market_value

    @market_value.setter
    def market_value(self, val: float) -> None:
        self._market_value = val


@dataclass
class Order:
    """A single order in the simulated exchange."""
    symbol: str
    side: OrderSide
    quantity: int                  # Shares (must be multiple of 100)
    submit_date: date
    board: Board = Board.MAIN
    limit_price: Optional[float] = None
    status: OrderStatus = OrderStatus.PENDING
    fill_price: Optional[float] = None
    fill_date: Optional[date] = None
    reject_reason: Optional[str] = None
    order_id: int = 0              # Unique ID assigned by broker

    @property
    def trade_value(self) -> float:
        """Estimated trade value based on limit or fill price."""
        price = self.fill_price or self.limit_price or 0.0
        return self.quantity * price


@dataclass
class PendingSettlement:
    """Records a T+1 settlement: shares bought today become available
    on the next trading day."""
    symbol: str
    shares: int
    settle_date: date


@dataclass
class TradingContext:
    """Immutable-ish snapshot of the trading world at a given day.

    Created fresh each iteration of the backtest loop.
    """
    date: date
    calendar: object                    # TradeCalendar reference
    prices: dict[str, float]            # symbol -> close price today (for valuation)
    open_prices: dict[str, float]       # symbol -> open price today (for execution)
    prev_close: dict[str, float]        # symbol -> previous close (for price limits)

    cash: float = 0.0
    positions: dict[str, Position] = field(default_factory=dict)
    pending_settlements: list[PendingSettlement] = field(default_factory=list)
    suspended_today: set[str] = field(default_factory=set)
    st_stocks: set[str] = field(default_factory=set)

    @property
    def total_equity(self) -> float:
        """Total portfolio value = cash + position market values."""
        pos_value = sum(
            pos.shares * self.prices.get(sym, 0.0)
            for sym, pos in self.positions.items()
        )
        return self.cash + pos_value

    @property
    def total_position_value(self) -> float:
        return sum(
            pos.shares * self.prices.get(sym, 0.0)
            for sym, pos in self.positions.items()
        )

    def get_price(self, symbol: str) -> float:
        """Get today's close price for a symbol."""
        return self.prices.get(symbol, 0.0)

    def get_open_price(self, symbol: str) -> float:
        """Get today's open price for execution."""
        return self.open_prices.get(symbol, self.get_price(symbol))

    def get_prev_close(self, symbol: str) -> float:
        return self.prev_close.get(symbol, 0.0)

    def is_suspended(self, symbol: str) -> bool:
        return symbol in self.suspended_today

    def is_st(self, symbol: str) -> bool:
        return symbol in self.st_stocks

    def shares_available(self, symbol: str) -> int:
        pos = self.positions.get(symbol)
        return pos.shares_available if pos else 0

    def total_shares(self, symbol: str) -> int:
        pos = self.positions.get(symbol)
        return pos.shares if pos else 0
