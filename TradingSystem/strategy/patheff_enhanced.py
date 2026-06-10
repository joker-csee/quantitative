"""Path-Efficiency Enhanced Adaptive Strategy.

ONE simple improvement over the original AdaptiveStrategy:
  Add path efficiency (our strongest verified factor, IC=+0.067)
  as a QUALITY MULTIPLIER on momentum scores.

Path efficiency = |total_return| / sum(|daily_returns|)
  - 1.0 = perfect straight-line trend
  - 0.0 = pure noise (zigzag with no net movement)

High path efficiency = smooth trend = more reliable momentum.
Low path efficiency = choppy = momentum signal is noise.

This is the SINGLE most impactful enhancement from our alpha research.
Nothing else (ensemble, meta-labeling, multi-factor blending) survived
empirical testing.
"""

from datetime import date
from typing import Optional
import numpy as np
import pandas as pd

from strategy.adaptive import AdaptiveStrategy
from engine.context import TradingContext


class PathEffEnhancedStrategy(AdaptiveStrategy):
    """AdaptiveStrategy + path efficiency quality weighting.

    Momentum signals are multiplied by:
      (0.4 + 0.6 * path_efficiency)
    This boosts signals on smooth trends and suppresses signals
    on choppy/noisy price action.
    """

    def __init__(
        self,
        equity_etfs: list[str],
        bond_etfs: list[str],
        market_index: str = "510300",
        ma_period: int = 40,
        lookback_short: int = 10,
        lookback_medium: int = 40,
        lookback_long: int = 80,
        top_n: int = 3,
        oversold_threshold: float = -0.03,
        # Path efficiency
        path_eff_window: int = 20,
        path_eff_weight: float = 0.6,
        # Vol targeting
        vol_target: float = 0.18,       # Target 18% annual vol
        vol_window: int = 60,           # Lookback for vol estimation
        name: str = "PathEff+Vol Enhanced",
    ):
        super().__init__(
            equity_etfs=equity_etfs, bond_etfs=bond_etfs,
            market_index=market_index, ma_period=ma_period,
            lookback_short=lookback_short, lookback_medium=lookback_medium,
            lookback_long=lookback_long, top_n=top_n,
            oversold_threshold=oversold_threshold, name=name,
        )
        self.path_eff_window = path_eff_window
        self.path_eff_weight = path_eff_weight
        self.vol_target = vol_target
        self.vol_window = vol_window
        self.params.update({"path_eff_window": path_eff_window,
                            "path_eff_weight": path_eff_weight,
                            "vol_target": vol_target})

    def compute_full_signals(
        self, ctx: TradingContext, data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        """Compute momentum signals with path efficiency quality weighting."""
        today = ctx.date
        regime = self._classify_regime(today, data_map)

        # Base signals from parent (momentum / oversold / defensive)
        if regime == "uptrend":
            base = self._momentum_signals(today, ctx, data_map)
        elif regime == "oversold":
            base = self._oversold_bounce_signals(today, ctx, data_map)
        else:
            base = self._defensive_signals(today, ctx, data_map)

        if not base or regime != "uptrend":
            return base

        # Apply path efficiency quality weighting
        enhanced = {}
        for sym, signal in base.items():
            pe = self._path_efficiency(sym, today, data_map)
            quality = 0.4 + self.path_eff_weight * (pe or 0.5)
            enhanced[sym] = signal * quality

        # Vol targeting: scale all signals down in high vol
        market_vol = self._market_vol(today, data_map)
        if market_vol and market_vol > 0:
            vol_scale = min(1.5, max(0.4, self.vol_target / market_vol))
            enhanced = {s: v * vol_scale for s, v in enhanced.items()}

        return enhanced

    def _market_vol(self, today: date, data_map: dict) -> Optional[float]:
        """Estimate current annualized market volatility."""
        df = data_map.get(self.market_index)
        if df is None or df.empty:
            return None
        hist = df[df["date"] < pd.Timestamp(today)]
        if len(hist) < self.vol_window + 2:
            return None
        rets = hist["close"].pct_change().dropna().tail(self.vol_window)
        if len(rets) < 20:
            return None
        return float(rets.std() * np.sqrt(252))

    def _path_efficiency(
        self, symbol: str, today: date, data_map: dict
    ) -> Optional[float]:
        """Compute path efficiency: |total_ret| / sum(|daily_rets|).

        Returns 0-1 float. None if insufficient data.
        """
        df = data_map.get(symbol)
        if df is None or df.empty:
            return None
        hist = df[df["date"] < pd.Timestamp(today)]
        if len(hist) < self.path_eff_window + 2:
            return None

        close = hist["close"]
        total_ret = abs(close.iloc[-1] / close.iloc[-self.path_eff_window] - 1)
        daily_rets = close.pct_change().tail(self.path_eff_window).abs().sum()

        if daily_rets <= 0:
            return None

        pe = total_ret / daily_rets
        # Clamp and scale: PE naturally 0-1 but cap for safety
        return float(np.clip(pe, 0.0, 1.0))
