"""ETF Momentum Rotation Strategy.

Selects the top N ETFs with the strongest risk-adjusted momentum.
Rebalances weekly. Goes to cash when all momentum scores are negative.

Why this works for A-shares:
  - ETFs avoid individual stock risk (suspension, ST, fraud)
  - A-share sector rotation is pronounced due to policy-driven themes
  - Momentum persists at weekly/monthly horizons in Chinese markets
  - Cash holding during bear markets is the best defense
"""

from __future__ import annotations

from datetime import date
from typing import Any, Optional

import numpy as np
import pandas as pd

from strategy.base import BaseStrategy
from engine.context import TradingContext
from config.universe import ETF_UNIVERSE, ETF_NAMES, ETF_CATEGORIES


class ETFRotationStrategy(BaseStrategy):
    """Weekly ETF momentum rotation.

    Each week (typically Friday), compute momentum scores for all ETFs
    in the universe. Select the top N with positive scores.
    """

    def __init__(
        self,
        etf_codes: Optional[list[str]] = None,
        lookback_short: int = 20,
        lookback_medium: int = 60,
        lookback_long: int = 120,
        vol_window: int = 60,
        top_n: int = 3,
        risk_off_threshold: float = 0.0,
        weight_scheme: str = "equal",
        name: str = "ETF Rotation",
    ):
        super().__init__(name=name)
        self.etf_codes = etf_codes or [c for c, _, _ in ETF_UNIVERSE]
        self.lookback_short = lookback_short
        self.lookback_medium = lookback_medium
        self.lookback_long = lookback_long
        self.vol_window = vol_window
        self.top_n = top_n
        self.risk_off_threshold = risk_off_threshold
        self.weight_scheme = weight_scheme
        self.params = {
            "lookback_short": lookback_short,
            "lookback_medium": lookback_medium,
            "lookback_long": lookback_long,
            "vol_window": vol_window,
            "top_n": top_n,
            "risk_off_threshold": risk_off_threshold,
            "weight_scheme": weight_scheme,
        }

        # Track state across calls
        self._last_rebalance_date: Optional[date] = None
        self._current_holdings: dict[str, float] = {}  # symbol -> weight

    def generate_signals(self, ctx: TradingContext) -> dict[str, float]:
        """Generate momentum signals for all ETFs.

        Signal = weighted momentum / volatility.
        Higher signal = stronger bullish case.
        """
        signals: dict[str, float] = {}

        for code in self.etf_codes:
            score = self._compute_momentum_score(code, ctx)
            signals[code] = score

        # Rank and keep top N positive signals
        sorted_sigs = sorted(signals.items(), key=lambda x: x[1], reverse=True)
        positive = [(s, v) for s, v in sorted_sigs if v > self.risk_off_threshold]

        result = {}
        if positive:
            top = positive[:self.top_n]
            if self.weight_scheme == "momentum":
                total = sum(v for _, v in top)
                result = {s: v / total for s, v in top} if total > 0 else {}
            else:
                result = {s: 1.0 for s, _ in top}  # Equal signal → equal weight
        # If no positive signals, return empty → cash

        self._current_holdings = result
        return result

    def _compute_momentum_score(self, code: str, ctx: TradingContext) -> float:
        """Compute risk-adjusted momentum score for an ETF.

        Score = (0.5 * ret_20 + 0.3 * ret_60 + 0.2 * ret_120) / vol_60
        """
        price = ctx.get_price(code)
        if price <= 0:
            return 0.0

        # Get historical closes from prev_close chain — we need
        # the strategy to have access to price history.
        # The TradingContext only has today's prices, so we use
        # a multi-period price change approach via the close prices.

        # For now: signal is based on what we can compute from the context.
        # Full implementation requires data_map access, handled via a
        # separate method.
        prev_close = ctx.get_prev_close(code)
        if prev_close <= 0:
            return 0.0

        # Simple score: today's price vs prev close
        # This is a placeholder — the real momentum calculation
        # requires price history passed into the strategy
        day_ret = (price / prev_close - 1.0) if prev_close > 0 else 0.0
        return day_ret

    def compute_full_signals(
        self, ctx: TradingContext, data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        """Compute momentum signals with full price history.

        Two-tier selection:
        1. Compute momentum for all ETFs (equity + bond)
        2. If all equity momentum scores < risk_off_threshold:
           → rotate to best bond/money-market ETFs
        3. Otherwise:
           → pick top N from equity ETFs only
        """
        today = ctx.date
        equity_signals: dict[str, float] = {}
        bond_signals: dict[str, float] = {}
        all_signals: dict[str, float] = {}

        for code in self.etf_codes:
            df = data_map.get(code)
            if df is None or df.empty:
                continue

            hist = df[df["date"] < pd.Timestamp(today)]
            if len(hist) < self.lookback_long:
                continue

            closes = hist["close"]
            if closes.iloc[-1] <= 0:
                continue

            ret_short = self._period_return(closes, self.lookback_short)
            ret_medium = self._period_return(closes, self.lookback_medium)
            ret_long = self._period_return(closes, self.lookback_long)
            momentum = 0.5 * ret_short + 0.3 * ret_medium + 0.2 * ret_long

            vol = closes.pct_change().tail(self.vol_window).std()
            if vol is None or vol <= 0:
                vol = 0.01

            score = momentum / vol if vol > 0 else momentum

            # Categorize
            cat = ETF_CATEGORIES.get(code, "sector")
            if cat in ("bond", "money_market"):
                bond_signals[code] = score
            else:
                equity_signals[code] = score
            all_signals[code] = score

        # Decision: are equities attractive?
        eq_positive = {s: v for s, v in equity_signals.items()
                       if v > self.risk_off_threshold}
        sorted_eq = sorted(equity_signals.items(), key=lambda x: x[1], reverse=True)

        if eq_positive:
            # Risk-on: top equity ETFs (up to top_n)
            top = dict(sorted_eq[:self.top_n])
        elif bond_signals:
            # Risk-off: ALL equity momentum negative → bonds
            sorted_bond = sorted(bond_signals.items(), key=lambda x: x[1], reverse=True)
            top = dict(sorted_bond[:min(2, len(sorted_bond))])
        else:
            # Nothing attractive — cash
            top = {}

        self._current_holdings = {s: 1.0 / len(top) for s in top} if top else {}
        # Return all top signals for the sizer
        result = dict(sorted(all_signals.items(), key=lambda x: x[1], reverse=True)[:self.top_n])
        # But only include the actual target holdings
        return {s: result.get(s, all_signals.get(s, 0)) for s in top} if top else {}

    @staticmethod
    def _period_return(closes: pd.Series, period: int) -> float:
        """Return over `period` days ending at the last known close."""
        if len(closes) <= period:
            return 0.0
        start = closes.iloc[-(period + 1)]
        end = closes.iloc[-1]
        if start <= 0 or end <= 0:
            return 0.0
        return float(end / start - 1.0)


# ---- Strategy analysis helpers ----

def compute_etf_momentum_table(
    data_map: dict[str, pd.DataFrame],
    as_of_date: date,
    etf_codes: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Compute momentum scores for all ETFs as of a given date.

    Returns a DataFrame sorted by score descending.
    """
    if etf_codes is None:
        etf_codes = [c for c, _, _ in ETF_UNIVERSE]

    rows = []
    for code in etf_codes:
        df = data_map.get(code)
        if df is None or df.empty:
            continue
        hist = df[df["date"] <= pd.Timestamp(as_of_date)]
        if len(hist) < 120:
            continue

        closes = hist["close"]
        ret_20 = float(closes.iloc[-1] / closes.iloc[-(20+1)] - 1) if len(closes) > 20 else 0
        ret_60 = float(closes.iloc[-1] / closes.iloc[-(60+1)] - 1) if len(closes) > 60 else 0
        ret_120 = float(closes.iloc[-1] / closes.iloc[-(120+1)] - 1) if len(closes) > 120 else 0
        momentum = 0.5 * ret_20 + 0.3 * ret_60 + 0.2 * ret_120
        vol = closes.pct_change().tail(60).std()
        score = momentum / vol if vol and vol > 0 else momentum

        rows.append({
            "code": code,
            "name": ETF_NAMES.get(code, code),
            "ret_20": ret_20,
            "ret_60": ret_60,
            "ret_120": ret_120,
            "momentum": momentum,
            "volatility": vol,
            "score": score,
        })

    return pd.DataFrame(rows).sort_values("score", ascending=False)
