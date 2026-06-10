"""Base strategy class — all strategies inherit from this."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import pandas as pd
import numpy as np

from engine.context import TradingContext


class BaseStrategy(ABC):
    """Abstract base for all trading strategies.

    Subclasses must implement generate_signals() which returns a dict
    mapping symbol -> signal_strength (higher = stronger buy).

    The framework handles:
      - Universe filtering (suspended stocks are auto-removed from context)
      - Position sizing (via a separate BaseSizer)
      - Order generation
      - Risk checks (via RiskManager in Phase 5)
    """

    def __init__(self, name: str, params: Optional[dict[str, Any]] = None):
        self.name = name
        self.params = params or {}

    @abstractmethod
    def generate_signals(self, ctx: TradingContext) -> dict[str, float]:
        """Generate trading signals for the current day.

        MUST NOT use any data from after ctx.date (look-ahead prevention).

        Returns:
            {symbol: signal_score}
            - score > 0: bullish (stronger = more bullish)
            - score < 0: bearish (reduce/exit)
            - score == 0: neutral (hold or skip)
        """
        ...

    # ---- helpers for subclasses ----

    @staticmethod
    def compute_returns(df: pd.DataFrame, period: int) -> pd.Series:
        """Compute period returns (pct_change over N rows)."""
        return df["close"].pct_change(period)

    @staticmethod
    def compute_momentum(df: pd.DataFrame, periods: list[int]) -> pd.Series:
        """Weighted momentum score: avg of returns over multiple periods."""
        scores = pd.Series(0.0, index=df.index)
        weight_sum = 0
        for i, p in enumerate(periods):
            w = 1.0 / (i + 1)  # more weight on shorter periods
            ret = df["close"].pct_change(p)
            scores += ret * w
            weight_sum += w
        return scores / weight_sum

    @staticmethod
    def compute_sma(df: pd.DataFrame, period: int) -> pd.Series:
        """Simple moving average of close."""
        return df["close"].rolling(period).mean()

    @staticmethod
    def compute_rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Relative Strength Index."""
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0.0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
        rs = gain / loss
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def compute_bollinger(df: pd.DataFrame, period: int = 20,
                          n_std: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
        """Return (middle, upper, lower) Bollinger Bands."""
        middle = df["close"].rolling(period).mean()
        std = df["close"].rolling(period).std()
        upper = middle + n_std * std
        lower = middle - n_std * std
        return middle, upper, lower

    @staticmethod
    def rank_signals(signals: dict[str, float],
                     top_n: Optional[int] = None) -> dict[str, float]:
        """Rank signals by score and keep top N."""
        sorted_items = sorted(signals.items(), key=lambda x: x[1], reverse=True)
        if top_n:
            sorted_items = sorted_items[:top_n]
        return dict(sorted_items)


class BaseSizer(ABC):
    """Converts signals into target portfolio weights."""

    @abstractmethod
    def compute_weights(self, signals: dict[str, float],
                        ctx: TradingContext) -> dict[str, float]:
        """Return target weights summing to <= 1.0."""
        ...


class EqualWeightSizer(BaseSizer):
    """Equal weight among all signals."""

    def __init__(self, max_weight: float = 0.10, max_positions: int = 10):
        self.max_weight = max_weight
        self.max_positions = max_positions

    def compute_weights(self, signals: dict[str, float],
                        ctx: TradingContext) -> dict[str, float]:
        """Equal weight among top N positive signals."""
        # Keep only positive signals
        positive = {s: v for s, v in signals.items() if v > 0}
        # Sort by strength, keep top N
        sorted_sigs = sorted(positive.items(), key=lambda x: x[1], reverse=True)
        top = sorted_sigs[:self.max_positions]
        if not top:
            return {}
        weight = min(self.max_weight, 1.0 / len(top))
        return {s: weight for s, _ in top}


class SignalStrengthSizer(BaseSizer):
    """Weights proportional to signal strength."""

    def __init__(self, max_total: float = 0.95, max_positions: int = 10):
        self.max_total = max_total
        self.max_positions = max_positions

    def compute_weights(self, signals: dict[str, float],
                        ctx: TradingContext) -> dict[str, float]:
        positive = {s: v for s, v in signals.items() if v > 0}
        sorted_sigs = sorted(positive.items(), key=lambda x: x[1], reverse=True)
        top = dict(sorted_sigs[:self.max_positions])
        if not top:
            return {}
        total_signal = sum(top.values())
        if total_signal <= 0:
            return {}
        raw = {s: v / total_signal * self.max_total for s, v in top.items()}
        return raw


class VolTargetSizer(BaseSizer):
    """Volatility-targeted position sizing.

    Scales position weights inversely to realized volatility to
    maintain a target portfolio risk level. Reduces exposure during
    turbulent periods and increases during calm periods.

    weight = base_weight * (target_vol / max(realized_vol, min_vol))
    """
    def __init__(
        self,
        target_vol: float = 0.15,       # Target 15% annualized portfolio vol
        max_weight: float = 0.40,       # Max weight per position
        max_positions: int = 3,
        vol_window: int = 60,           # Trading days for vol calculation
        min_vol: float = 0.05,          # Floor vol (prevents infinite scaling)
    ):
        self.target_vol = target_vol
        self.max_weight = max_weight
        self.max_positions = max_positions
        self.vol_window = vol_window
        self.min_vol = min_vol

    def compute_weights(
        self, signals: dict[str, float], ctx: TradingContext
    ) -> dict[str, float]:
        """Vol-scaled weights for top N positive signals."""
        positive = {s: v for s, v in signals.items() if v > 0}
        sorted_sigs = sorted(positive.items(), key=lambda x: x[1], reverse=True)
        top = dict(sorted_sigs[:self.max_positions])
        if not top:
            return {}

        base = min(self.max_weight, 1.0 / len(top))
        weights = {}

        for sym in top:
            vol = self._estimate_vol(sym, ctx)
            scale = self.target_vol / max(vol, self.min_vol)
            scale = max(0.2, min(2.0, scale))
            weights[sym] = base * scale

        total = sum(weights.values())
        if total > 1.0:
            weights = {s: w / total for s, w in weights.items()}
        return weights

    def _estimate_vol(self, symbol: str, ctx: TradingContext) -> float:
        """Estimate annualized vol from context data."""
        prev = ctx.get_prev_close(symbol)
        curr = ctx.get_price(symbol)
        if prev > 0 and curr > 0:
            day_ret = abs(curr / prev - 1.0)
            return day_ret * (252 ** 0.5)
        return self.min_vol
