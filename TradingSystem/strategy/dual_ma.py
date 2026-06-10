"""Dual Moving Average Crossover Strategy.

The simplest trend-following strategy. Best applied to index ETFs
(not individual stocks which have too much idiosyncratic noise).

Buy:  MA(fast) crosses ABOVE MA(slow)
Sell: MA(fast) crosses BELOW MA(slow)

Weekly bars reduce noise vs daily bars — 3-5 signals per year.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from strategy.base import BaseStrategy
from engine.context import TradingContext


class DualMAStrategy(BaseStrategy):
    """Dual MA crossover on index ETFs.

    Weekly bars are recommended for A-shares to reduce noise.
    """

    def __init__(
        self,
        symbols: Optional[list[str]] = None,
        ma_fast: int = 5,             # weeks for weekly, days for daily
        ma_slow: int = 20,
        use_weekly: bool = True,
        name: str = "Dual MA",
    ):
        super().__init__(name=name)
        self.symbols = symbols or ["510300"]  # default: HS300 ETF
        self.ma_fast = ma_fast
        self.ma_slow = ma_slow
        self.use_weekly = use_weekly
        self.params = {
            "ma_fast": ma_fast, "ma_slow": ma_slow,
            "use_weekly": use_weekly,
        }

    def compute_full_signals(
        self, ctx: TradingContext, data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        """Generate crossover signals.

        Returns:
            {symbol: 1.0} for BUY, {symbol: -1.0} for SELL,
            {} for no change.
        """
        signals: dict[str, float] = {}
        today = ctx.date

        for sym in self.symbols:
            df = data_map.get(sym)
            if df is None or df.empty:
                continue

            hist = df[df["date"] < pd.Timestamp(today)]
            if self.use_weekly:
                hist = self._to_weekly(hist)

            if len(hist) < self.ma_slow + 1:
                continue

            close = hist["close"]
            ma_f = close.rolling(self.ma_fast).mean()
            ma_s = close.rolling(self.ma_slow).mean()

            if len(ma_f) < 2 or len(ma_s) < 2:
                continue

            # Crossover detection
            prev_f = ma_f.iloc[-2]
            prev_s = ma_s.iloc[-2]
            curr_f = ma_f.iloc[-1]
            curr_s = ma_s.iloc[-1]

            if pd.isna(prev_f) or pd.isna(prev_s):
                continue

            # Golden cross: fast crosses above slow
            if prev_f <= prev_s and curr_f > curr_s:
                signals[sym] = 1.0
            # Death cross: fast crosses below slow
            elif prev_f >= prev_s and curr_f < curr_s:
                signals[sym] = -1.0
            # Otherwise: hold current position (no signal)
            else:
                in_position = sym in ctx.positions
                if in_position:
                    signals[sym] = 0.5  # Hold (positive but weak)

        return signals

    def generate_signals(self, ctx: TradingContext) -> dict[str, float]:
        return {}

    @staticmethod
    def _to_weekly(df: pd.DataFrame) -> pd.DataFrame:
        """Convert daily OHLCV to weekly by resampling."""
        if "date" not in df.columns:
            return df
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        weekly = df.resample("W").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        })
        return weekly.dropna().reset_index()
