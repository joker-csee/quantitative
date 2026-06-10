"""A-share trade calendar.

Provides trading-day-aware date arithmetic. Downloaded from akshare
and cached as Parquet.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from config.settings import CACHE_DIR


class TradeCalendar:
    """A-share trading calendar with date lookup and offset methods."""

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or CACHE_DIR
        self._trading_days: Optional[set[date]] = None
        self._trading_days_sorted: Optional[list[date]] = None
        self._load()

    def _load(self) -> None:
        """Load cached calendar or download fresh."""
        cache_path = self.cache_dir / "trade_calendar.parquet"
        if cache_path.exists():
            df = pd.read_parquet(cache_path)
        else:
            from data.downloader import DataDownloader
            dl = DataDownloader(self.cache_dir)
            df = dl.download_trade_calendar(force=True)

        dates = pd.to_datetime(df["date"]).dt.date
        self._trading_days = set(dates)
        self._trading_days_sorted = sorted(self._trading_days)

    @property
    def trading_days(self) -> list[date]:
        """Sorted list of all known trading days."""
        if self._trading_days_sorted is None:
            self._load()
        return list(self._trading_days_sorted)

    def is_trading_day(self, d: date) -> bool:
        """Check if a date is a trading day."""
        if self._trading_days is None:
            self._load()
        return d in self._trading_days

    def next_trading_day(self, d: date) -> date:
        """Return the next trading day on or after d.

        If d itself is a trading day, returns d.
        """
        if self._trading_days is None:
            self._load()
        current = d
        while current not in self._trading_days:
            current += timedelta(days=1)
        return current

    def prev_trading_day(self, d: date) -> date:
        """Return the previous trading day on or before d."""
        if self._trading_days is None:
            self._load()
        current = d
        while current not in self._trading_days:
            current -= timedelta(days=1)
        return current

    def trading_days_between(self, start: date, end: date) -> list[date]:
        """List all trading days in [start, end] (inclusive)."""
        if self._trading_days is None:
            self._load()
        return [
            d for d in self._trading_days_sorted
            if start <= d <= end
        ]

    def nth_trading_day(self, d: date, n: int) -> date:
        """Return the n-th trading day from d.

        n > 0: forward (e.g., n=1 = next trading day)
        n < 0: backward
        n = 0: d itself if trading day, else next
        """
        if n == 0:
            return self.next_trading_day(d)
        sorted_days = self.trading_days
        # Find index of d or nearest
        base = self.next_trading_day(d)
        try:
            idx = sorted_days.index(base)
        except ValueError:
            idx = 0
        target = idx + n
        target = max(0, min(target, len(sorted_days) - 1))
        return sorted_days[target]

    def trading_days_count(self, start: date, end: date) -> int:
        """Number of trading days between start and end (inclusive)."""
        return len(self.trading_days_between(start, end))

    def __contains__(self, d: date) -> bool:
        return self.is_trading_day(d)

    def __len__(self) -> int:
        return len(self.trading_days)
