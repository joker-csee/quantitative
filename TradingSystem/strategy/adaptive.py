"""Adaptive Multi-Regime Strategy.

Combines three sub-strategies based on market regime:

Regime 1 — UPTREND (HS300 > MA60):
  ETF momentum rotation (top 3 by risk-adjusted momentum)

Regime 2 — OVERSOLD BOUNCE (HS300 > 10% below MA60):
  Buy oversold ETFs expecting a bounce. Focus on high-beta ETFs
  (tech, small-cap) that bounce hardest after panics.

Regime 3 — DEFENSIVE (all other conditions):
  Rotate to bond ETFs or cash. Capital preservation.

Key improvement: Market regime gate prevents momentum strategies
from bleeding in downtrends, while oversold bounce captures the
V-shaped reversals that characterize A-share markets.
"""

from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from strategy.base import BaseStrategy
from engine.context import TradingContext
from config.universe import ETF_CATEGORIES


class AdaptiveStrategy(BaseStrategy):
    """Multi-regime adaptive strategy with trend filter."""

    def __init__(
        self,
        equity_etfs: list[str],
        bond_etfs: list[str],
        market_index: str = "510300",  # HS300 as market proxy
        # Trend filter
        ma_period: int = 60,
        # Momentum params
        lookback_short: int = 10,
        lookback_medium: int = 40,
        lookback_long: int = 80,
        top_n: int = 3,
        # Oversold bounce params
        oversold_threshold: float = -0.05,  # -5% below MA = oversold (was -10%)
        bounce_rsi_max: float = 35.0,        # RSI < 35 for bounce entry
        bounce_lookback: int = 5,
        rsi_period: int = 14,
        # General
        risk_off_threshold: float = 0.0,
        name: str = "Adaptive Multi-Regime",
    ):
        super().__init__(name=name, params={k: v for k, v in locals().items()
                         if k not in ('self', 'name', 'equity_etfs', 'bond_etfs')})
        self.equity_etfs = equity_etfs
        self.bond_etfs = bond_etfs
        self.market_index = market_index
        self.ma_period = ma_period
        self.lookback_short = lookback_short
        self.lookback_medium = lookback_medium
        self.lookback_long = lookback_long
        self.top_n = top_n
        self.oversold_threshold = oversold_threshold
        self.bounce_rsi_max = bounce_rsi_max
        self.bounce_lookback = bounce_lookback
        self.rsi_period = rsi_period
        self.risk_off_threshold = risk_off_threshold

    def compute_full_signals(
        self, ctx: TradingContext, data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        today = ctx.date

        # 1. Determine market regime
        regime = self._classify_regime(today, data_map)
        market_deviation = self._market_deviation(today, data_map)

        # 2. Generate signals based on regime
        if regime == "uptrend":
            return self._momentum_signals(today, ctx, data_map)
        elif regime == "oversold":
            return self._oversold_bounce_signals(today, ctx, data_map)
        else:
            return self._defensive_signals(today, ctx, data_map)

    def generate_signals(self, ctx: TradingContext) -> dict[str, float]:
        return {}

    # ---- Regime Classification ----

    def _classify_regime(
        self, today: date, data_map: dict[str, pd.DataFrame]
    ) -> str:
        """Classify market into: uptrend, oversold, defensive.

        Simple but effective regime detection:
        - Uptrend: close > MA (above trend line)
        - Oversold: deeply below MA (bounce potential)
        - Defensive: slightly below MA (downtrend)
        """
        df = data_map.get(self.market_index)
        if df is None or df.empty:
            return "defensive"

        hist = df[df["date"] < pd.Timestamp(today)]
        if len(hist) < self.ma_period + 5:
            return "defensive"

        close = hist["close"]
        ma = close.rolling(self.ma_period).mean()
        current = close.iloc[-1]
        current_ma = ma.iloc[-1]

        if pd.isna(current_ma) or current_ma <= 0:
            return "defensive"

        deviation = (current - current_ma) / current_ma

        if deviation < self.oversold_threshold:
            return "oversold"
        elif deviation > 0:
            return "uptrend"
        else:
            return "defensive"

    def _market_deviation(
        self, today: date, data_map: dict[str, pd.DataFrame]
    ) -> float:
        """How far is the market from its MA? Negative = below MA."""
        df = data_map.get(self.market_index)
        if df is None or df.empty:
            return 0.0
        hist = df[df["date"] < pd.Timestamp(today)]
        if len(hist) < self.ma_period + 5:
            return 0.0
        close = hist["close"]
        ma = close.rolling(self.ma_period).mean()
        current = close.iloc[-1]
        current_ma = ma.iloc[-1]
        if pd.isna(current_ma) or current_ma <= 0:
            return 0.0
        return float((current - current_ma) / current_ma)

    # ---- Sub-strategies ----

    def _momentum_signals(
        self, today: date, ctx: TradingContext,
        data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        """ETF momentum rotation — only equity ETFs."""
        signals = {}
        for code in self.equity_etfs:
            score = self._momentum_score(code, today, data_map)
            signals[code] = score

        sorted_sigs = sorted(signals.items(), key=lambda x: x[1], reverse=True)
        positive = {s: v for s, v in sorted_sigs if v > self.risk_off_threshold}
        if positive:
            top = dict(list(positive.items())[:self.top_n])
            return top
        return {}

    def _oversold_bounce_signals(
        self, today: date, ctx: TradingContext,
        data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        """Buy oversold high-beta ETFs for V-reversal bounce.

        Targeted at the sharp A-share recoveries that follow panic selloffs.
        """
        # All equity ETFs are candidates for bounce
        candidates = self.equity_etfs[:]
        signals = {}

        for code in candidates:
            df = data_map.get(code)
            if df is None or df.empty:
                continue
            hist = df[df["date"] < pd.Timestamp(today)]
            if len(hist) < max(self.rsi_period, self.ma_period) + 5:
                continue

            close = hist["close"]
            current = close.iloc[-1]

            # ETF must also be below its own MA (oversold confirmation)
            etf_ma = close.rolling(self.ma_period).mean()
            if pd.isna(etf_ma.iloc[-1]) or current > etf_ma.iloc[-1]:
                continue

            # How far below MA? (deeper = stronger bounce potential)
            etf_dev = (current - etf_ma.iloc[-1]) / etf_ma.iloc[-1]

            # RSI for timing
            rsi = self._rsi(close, self.rsi_period)
            if rsi is None:
                continue
            current_rsi = rsi.iloc[-1]

            if pd.isna(current_rsi) or current_rsi >= self.bounce_rsi_max:
                continue

            # Combined score: deeper discount + lower RSI = stronger signal
            discount_score = min(1.0, abs(etf_dev) / abs(self.oversold_threshold))
            rsi_score = (self.bounce_rsi_max - current_rsi) / self.bounce_rsi_max
            score = 0.6 * discount_score + 0.4 * rsi_score
            signals[code] = max(0.05, score)

        sorted_sigs = sorted(signals.items(), key=lambda x: x[1], reverse=True)
        n = min(3, len(sorted_sigs))
        if n > 0:
            top = dict(sorted_sigs[:n])
            return {s: v * 0.5 for s, v in top.items()}  # Half-size positions
        return {}

    def _defensive_signals(
        self, today: date, ctx: TradingContext,
        data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        """Defensive: rotate to bonds or cash."""
        if not self.bond_etfs:
            return {}

        # Pick best bond ETF by recent return
        best_bond = None
        best_ret = -999
        for code in self.bond_etfs:
            df = data_map.get(code)
            if df is None or df.empty:
                continue
            hist = df[df["date"] < pd.Timestamp(today)]
            if len(hist) < 20:
                continue
            ret_20 = float(
                hist["close"].iloc[-1] / hist["close"].iloc[-20] - 1
            )
            if ret_20 > best_ret:
                best_ret = ret_20
                best_bond = code

        if best_bond and best_ret > -0.01:  # Only if bonds aren't losing
            return {best_bond: 1.0}
        return {}  # Cash

    # ---- Helpers ----

    def _momentum_score(
        self, code: str, today: date, data_map: dict[str, pd.DataFrame]
    ) -> float:
        df = data_map.get(code)
        if df is None or df.empty:
            return 0.0
        hist = df[df["date"] < pd.Timestamp(today)]
        if len(hist) < self.lookback_long:
            return 0.0
        closes = hist["close"]
        if closes.iloc[-1] <= 0:
            return 0.0
        ret_s = float(closes.iloc[-1] / closes.iloc[-self.lookback_short-1] - 1) \
            if len(closes) > self.lookback_short else 0.0
        ret_m = float(closes.iloc[-1] / closes.iloc[-self.lookback_medium-1] - 1) \
            if len(closes) > self.lookback_medium else 0.0
        ret_l = float(closes.iloc[-1] / closes.iloc[-self.lookback_long-1] - 1) \
            if len(closes) > self.lookback_long else 0.0
        momentum = 0.5 * ret_s + 0.3 * ret_m + 0.2 * ret_l
        vol = closes.pct_change().tail(60).std()
        if vol is None or vol <= 0:
            vol = 0.01
        return momentum / vol

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> Optional[pd.Series]:
        if len(close) < period + 1:
            return None
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        loss = loss.replace(0, np.nan)
        rs = gain / loss
        return 100.0 - (100.0 / (1.0 + rs))
