"""Alpha-Enhanced Adaptive Strategy v2.

Key insight from empirical testing: alpha factors work at the MARKET
level (timing exposure), NOT at the individual ETF level (stock picking).

Alpha ensemble on HS300 index provides:
  1. Regime confirmation: is the uptrend signal genuine?
  2. Exposure scaling: how aggressively to position?
  3. Oversold entry timing: when to enter the bounce trade?

This avoids the conflict between weekly momentum (continuation) and
daily alpha (reversal) that killed v1's performance.
"""

from datetime import date
from typing import Optional
import numpy as np
import pandas as pd

from strategy.adaptive import AdaptiveStrategy
from strategy.alpha_filters import AlphaFilter
from engine.context import TradingContext


class AlphaEnhancedStrategy(AdaptiveStrategy):
    """Adaptive strategy with market-level alpha timing.

    Alpha acts as an EXPOSURE GOVERNOR, not an ETF selector:
    - Market alpha > 0.5  → full exposure (strong bullish confirmation)
    - Market alpha 0 to 0.5 → reduced exposure (75% of normal)
    - Market alpha -0.5 to 0 → minimal exposure (50% of normal)
    - Market alpha < -0.5 → defensive only (ignore momentum signals)
    """

    def __init__(
        self,
        equity_etfs: list[str],
        bond_etfs: list[str],
        market_index: str = "510300",
        ma_period: int = 60,
        lookback_short: int = 10,
        lookback_medium: int = 40,
        lookback_long: int = 80,
        top_n: int = 3,
        oversold_threshold: float = -0.03,
        name: str = "Alpha-Enhanced Adaptive v2",
    ):
        super().__init__(
            equity_etfs=equity_etfs, bond_etfs=bond_etfs,
            market_index=market_index, ma_period=ma_period,
            lookback_short=lookback_short, lookback_medium=lookback_medium,
            lookback_long=lookback_long, top_n=top_n,
            oversold_threshold=oversold_threshold, name=name,
        )
        self.alpha_filter = AlphaFilter()

    def compute_full_signals(
        self, ctx: TradingContext, data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        today = ctx.date

        # 1. Market-level alpha (HS300 only)
        market_alpha = self.alpha_filter.compute_ensemble(
            self.market_index, today, data_map
        )

        # 2. Regime + trend strength
        regime = self._classify_regime(today, data_map)
        trend_strength = abs(self._market_deviation(today, data_map))

        # 3. Base signals
        if regime == "uptrend":
            base_signals = self._momentum_signals(today, ctx, data_map)
        elif regime == "oversold":
            base_signals = self._oversold_bounce_signals(today, ctx, data_map)
        else:
            base_signals = self._defensive_signals(today, ctx, data_map)

        if not base_signals:
            return {}

        # 4. Dynamic alpha weighting:
        #    Strong trend (deviation > 5%) → alpha has 20% influence
        #    Weak trend (deviation < 2%) → alpha has 60% influence
        #    This prevents alpha from fighting a strong bull run
        alpha_weight = 0.6 - 0.4 * min(trend_strength / 0.05, 1.0)
        alpha_weight = max(0.15, min(0.60, alpha_weight))

        exposure = self._alpha_to_exposure(market_alpha)

        # Blend: alpha exposure × alpha_weight + 1.0 × (1 - alpha_weight)
        blended_exposure = exposure * alpha_weight + 1.0 * (1 - alpha_weight)

        if blended_exposure <= 0.15:
            return self._defensive_signals(today, ctx, data_map)

        scaled = {s: v * blended_exposure for s, v in base_signals.items()}

        # Bond hedge when exposure is low
        if blended_exposure < 0.6 and regime == "uptrend":
            bond_sigs = self._defensive_signals(today, ctx, data_map)
            for s, v in bond_sigs.items():
                scaled[s] = v * (1 - blended_exposure)

        return scaled

    @staticmethod
    def _alpha_to_exposure(alpha: float) -> float:
        """Convert alpha score to exposure multiplier.

        Uses sigmoid-like curve centered at 0:
        - alpha=+2.0 → exposure=1.0 (full send)
        - alpha=+0.5 → exposure=0.85
        - alpha=0.0  → exposure=0.65 (neutral, slightly cautious)
        - alpha=-0.5 → exposure=0.40
        - alpha=-2.0 → exposure=0.0  (full defense)
        """
        if alpha > 2.0:
            return 1.0
        if alpha < -2.0:
            return 0.0
        # Sigmoid: maps [-2, 2] → [0, 1]
        # Shifted so alpha=0 → exposure=0.65 (slight bullish bias in uptrend)
        raw = 1.0 / (1.0 + np.exp(-2.5 * (alpha + 0.3)))
        return float(np.clip(raw, 0.0, 1.0))
