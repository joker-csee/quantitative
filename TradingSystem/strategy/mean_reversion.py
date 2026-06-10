"""Mean Reversion Strategy (RSI + Bollinger Bands).

Designed for A-share large-cap stocks (HS300). Retail-dominated
markets create oversold bounces — stocks that drop 5-8% in a few
days tend to revert.

Entry: RSI(14) < 30 AND close < lower Bollinger Band(20, 2)
Exit:  RSI(14) > 50 OR close > middle Bollinger Band
       OR stop-loss -5% OR max hold 10 days
"""

from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from strategy.base import BaseStrategy
from engine.context import TradingContext


class MeanReversionStrategy(BaseStrategy):
    """Mean reversion entry/exit signals using RSI + Bollinger Bands.

    Scans daily for oversold large-cap stocks.
    """

    def __init__(
        self,
        symbols: Optional[list[str]] = None,
        rsi_period: int = 14,
        rsi_oversold: float = 30.0,
        rsi_exit: float = 50.0,
        bb_period: int = 20,
        bb_std: float = 2.0,
        max_hold_days: int = 10,
        stop_loss: float = -0.05,
        max_positions: int = 10,
        position_weight: float = 0.05,
        name: str = "Mean Reversion",
    ):
        super().__init__(name=name)
        self.symbols = symbols or []
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_exit = rsi_exit
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.max_hold_days = max_hold_days
        self.stop_loss = stop_loss
        self.max_positions = max_positions
        self.position_weight = position_weight
        self.params = {k: v for k, v in locals().items()
                       if k != 'self' and k != 'symbols' and k != 'name'}

    def compute_full_signals(
        self, ctx: TradingContext, data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        """Generate mean reversion signals.

        Returns {symbol: score} where score > 0 is a buy signal.
        Score magnitude indicates strength of mean reversion signal.
        """
        if not self.symbols:
            return {}

        signals: dict[str, float] = {}
        today = ctx.date

        # Already have positions? Focus on exit signals
        current_positions = set(ctx.positions.keys())
        available_slots = self.max_positions - len(current_positions)

        for sym in self.symbols:
            if available_slots <= 0 and sym not in current_positions:
                break

            df = data_map.get(sym)
            if df is None or df.empty:
                continue

            hist = df[df["date"] < pd.Timestamp(today)]
            if len(hist) < max(self.rsi_period, self.bb_period) + 5:
                continue

            close = hist["close"]

            # Compute RSI
            rsi = self._compute_rsi(close, self.rsi_period)
            if rsi is None:
                continue
            current_rsi = rsi.iloc[-1]

            # Compute Bollinger Bands
            middle, upper, lower = self._compute_bb(
                close, self.bb_period, self.bb_std
            )
            if middle is None:
                continue
            current_close = close.iloc[-1]
            current_lower = lower.iloc[-1]
            current_middle = middle.iloc[-1]

            # ENTRY: RSI oversold AND price below lower band
            if sym not in current_positions:
                if current_rsi < self.rsi_oversold and current_close < current_lower:
                    # Signal strength: how far below lower band (normalized)
                    distance = (current_lower - current_close) / current_lower
                    # Higher RSI oversold → stronger signal
                    rsi_strength = (self.rsi_oversold - current_rsi) / self.rsi_oversold
                    score = distance * 0.5 + rsi_strength * 0.5
                    signals[sym] = max(0.1, min(1.0, score))
                    available_slots -= 1

            # EXIT: RSI > exit threshold OR price above middle band
            else:
                if current_rsi > self.rsi_exit or current_close > current_middle:
                    signals[sym] = -1.0  # Exit signal

        return signals

    def generate_signals(self, ctx: TradingContext) -> dict[str, float]:
        # Mean reversion needs historical data; use compute_full_signals
        return {}

    @staticmethod
    def _compute_rsi(close: pd.Series, period: int) -> Optional[pd.Series]:
        if len(close) < period + 1:
            return None
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        loss = loss.replace(0, np.nan)
        rs = gain / loss
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def _compute_bb(
        close: pd.Series, period: int, n_std: float
    ) -> tuple[Optional[pd.Series], Optional[pd.Series], Optional[pd.Series]]:
        if len(close) < period:
            return None, None, None
        middle = close.rolling(period).mean()
        std = close.rolling(period).std()
        upper = middle + n_std * std
        lower = middle - n_std * std
        return middle, upper, lower
