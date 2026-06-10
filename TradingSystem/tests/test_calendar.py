"""Tests for trade calendar module."""

from datetime import date
from data.calendar import TradeCalendar


class TestTradeCalendar:
    """Test with real calendar data (loaded from cache or downloaded)."""

    @classmethod
    def setup_class(cls):
        cls.cal = TradeCalendar()

    def test_loads_trading_days(self):
        assert len(self.cal.trading_days) > 200

    def test_known_trading_day(self):
        """2024-01-02 was a Tuesday and a trading day."""
        assert self.cal.is_trading_day(date(2024, 1, 2))

    def test_known_non_trading_day(self):
        """2024-01-01 was a Monday (New Year's Day, holiday)."""
        assert not self.cal.is_trading_day(date(2024, 1, 1))

    def test_weekend_not_trading(self):
        """2024-01-06 was a Saturday."""
        assert not self.cal.is_trading_day(date(2024, 1, 6))
        assert not self.cal.is_trading_day(date(2024, 1, 7))

    def test_next_trading_day_from_holiday(self):
        """From Jan 1 (holiday), next trading day should be Jan 2."""
        result = self.cal.next_trading_day(date(2024, 1, 1))
        assert result == date(2024, 1, 2)

    def test_next_trading_day_on_trading_day(self):
        """If already on a trading day, should return same day."""
        result = self.cal.next_trading_day(date(2024, 1, 2))
        assert result == date(2024, 1, 2)

    def test_prev_trading_day(self):
        result = self.cal.prev_trading_day(date(2024, 1, 1))
        assert result == date(2023, 12, 29)

    def test_trading_days_between(self):
        days = self.cal.trading_days_between(
            date(2024, 1, 2), date(2024, 1, 5)
        )
        # Jan 2-5 2024: Tue-Fri, all trading days
        assert len(days) >= 3  # at least Tue-Thu

    def test_contains(self):
        assert date(2024, 1, 2) in self.cal
        assert date(2024, 1, 1) not in self.cal

    def test_calendar_has_2020_through_2025(self):
        days = self.cal.trading_days
        dates_set = set(days)
        for year in [2020, 2021, 2022, 2023, 2024, 2025]:
            found = any(d.year == year for d in dates_set)
            assert found, f"No trading days found in {year}"

    def test_nth_trading_day_forward(self):
        # n=0 from Jan 1 (holiday) resolves to Jan 2 (first trading day)
        assert self.cal.nth_trading_day(date(2024, 1, 1), 0) == date(2024, 1, 2)
        # n=1 from Jan 1 = one trading day after Jan 2 = Jan 3
        assert self.cal.nth_trading_day(date(2024, 1, 1), 1) == date(2024, 1, 3)

    def test_nth_trading_day_backward(self):
        """n=-1 from Jan 2 should be Dec 29 (previous trading day)."""
        result = self.cal.nth_trading_day(date(2024, 1, 2), -1)
        assert result == date(2023, 12, 29)
