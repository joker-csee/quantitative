"""Daily Mean-Reversion Strategy with Alpha Confirmation.

Based on Jiao & Zheng (2025) "Clustering-augmented reversal strategy"
and verified A-share alpha factors (IC up to -0.189).

Core insight from research:
  - A-share momentum lasts ~1 week, then reversal dominates
  - Retail-driven market creates oversold bounces
  - Technical factors > fundamental factors for A-share reversal

Entry: ETF is oversold (multi-condition) + alpha ensemble confirms reversal
Exit:  Target profit +2% / Stop loss -2% / Max hold 5 days / Alpha turns negative

Designed as a COMPLEMENT to the weekly AdaptiveStrategy:
  - Daily runs alongside weekly momentum
  - Uses separate capital allocation
  - Captures short-term mean-reversion the weekly strategy misses
"""

from datetime import date, timedelta
from typing import Optional
import numpy as np
import pandas as pd

from strategy.base import BaseStrategy
from strategy.alpha_filters import AlphaFilter
from engine.context import TradingContext


class DailyReversalStrategy(BaseStrategy):
    """Daily mean-reversion with multi-condition oversold detection.

    Scans all ETFs daily. Enters when an ETF is oversold AND the alpha
    ensemble confirms reversal. Multiple exits for tight risk control.
    """

    def __init__(
        self,
        symbols: list[str],
        # Oversold detection params
        drop_threshold_3d: float = -0.03,   # -3% in 3 days = oversold
        drop_threshold_5d: float = -0.05,   # -5% in 5 days = deeply oversold
        rsi_oversold: float = 30.0,          # RSI < 30 = oversold
        bb_oversold: float = 0.0,            # Close < lower BB = oversold
        bb_period: int = 20,
        bb_std: float = 2.0,
        # Exit params
        target_profit: float = 0.02,         # +2% take profit
        stop_loss: float = -0.02,            # -2% stop loss
        max_hold_days: int = 5,              # Max 5 trading days
        # Position management
        max_positions: int = 5,
        position_pct: float = 0.05,          # 5% per position
        max_total_exposure: float = 0.25,    # 25% max total (daily scalping)
        # Market filter
        min_market_deviation: float = -0.10,  # Don't trade if market deeply below MA
        name: str = "Daily Mean-Reversion",
    ):
        super().__init__(name=name)
        self.symbols = symbols
        self.drop_threshold_3d = drop_threshold_3d
        self.drop_threshold_5d = drop_threshold_5d
        self.rsi_oversold = rsi_oversold
        self.bb_oversold = bb_oversold
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.target_profit = target_profit
        self.stop_loss = stop_loss
        self.max_hold_days = max_hold_days
        self.max_positions = max_positions
        self.position_pct = position_pct
        self.max_total_exposure = max_total_exposure
        self.min_market_deviation = min_market_deviation
        self.alpha_filter = AlphaFilter()
        self.params = {k: v for k, v in locals().items()
                       if k not in ("self", "symbols", "name", "alpha_filter")}

    def compute_full_signals(
        self, ctx: TradingContext, data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        """Daily scan for mean-reversion entry opportunities.

        Returns {symbol: signal_score} where score > 0 = entry signal.
        Score magnitude indicates signal strength.
        """
        today = ctx.date

        # 1. Market filter: don't trade if market is crashing
        market_dev = self._market_deviation(today, data_map)
        if market_dev < self.min_market_deviation:
            return {}  # Market too weak, skip all entries

        # 2. How many available slots?
        current_count = len(ctx.positions)
        available_slots = self.max_positions - current_count
        if available_slots <= 0:
            # Check for EXIT signals on existing positions
            return self._check_exits(ctx, data_map)

        # 3. Scan for oversold ETFs
        candidates = []
        for sym in self.symbols:
            if sym in ctx.positions:
                continue  # Already holding

            df = data_map.get(sym)
            if df is None or df.empty:
                continue

            hist = df[df["date"] < pd.Timestamp(today)]
            if len(hist) < max(self.bb_period, 20) + 5:
                continue

            close = hist["close"]
            current = close.iloc[-1]
            if current <= 0:
                continue

            # Oversold checks
            score = self._oversold_score(close, hist["high"], hist["low"])

            # Alpha confirmation
            alpha = self.alpha_filter.compute_ensemble(sym, today, data_map)

            if score > 0 and alpha > -0.5:
                # Combined: oversold score × (1 + alpha bonus)
                combined = score * (1.0 + max(0, alpha) * 0.5)
                candidates.append((sym, combined))

        # 4. Pick top candidates
        candidates.sort(key=lambda x: x[1], reverse=True)
        signals = {}
        for sym, score in candidates[:available_slots]:
            signals[sym] = min(1.0, score)

        return signals

    def generate_signals(self, ctx: TradingContext) -> dict[str, float]:
        return {}

    # ---- Oversold Detection ----

    def _oversold_score(
        self, close: pd.Series, high: pd.Series, low: pd.Series
    ) -> float:
        """Compute oversold score from 0 to 1. Higher = more oversold."""
        current = close.iloc[-1]
        score = 0.0
        conditions = 0

        # Condition 1: 3-day drop
        if len(close) > 3:
            ret_3d = current / close.iloc[-4] - 1
            if ret_3d <= self.drop_threshold_3d:
                score += min(1.0, abs(ret_3d) / abs(self.drop_threshold_3d))
            conditions += 1

        # Condition 2: 5-day drop
        if len(close) > 5:
            ret_5d = current / close.iloc[-6] - 1
            if ret_5d <= self.drop_threshold_5d:
                score += min(1.0, abs(ret_5d) / abs(self.drop_threshold_5d))
            conditions += 1

        # Condition 3: RSI oversold
        rsi = self._rsi(close, 14)
        if rsi is not None and not pd.isna(rsi.iloc[-1]):
            rsi_val = rsi.iloc[-1]
            if rsi_val < self.rsi_oversold:
                score += (self.rsi_oversold - rsi_val) / self.rsi_oversold
            conditions += 1

        # Condition 4: Below lower Bollinger Band
        bb_lower = self._bollinger_lower(close, self.bb_period, self.bb_std)
        if bb_lower is not None and not pd.isna(bb_lower):
            if current < bb_lower:
                score += min(1.0, (bb_lower - current) / (bb_lower + 1e-8))
            conditions += 1

        if conditions == 0:
            return 0.0
        return score / conditions  # Average across conditions

    # ---- Exit signals ----

    def _check_exits(
        self, ctx: TradingContext, data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        """Check if any existing positions should be exited.

        Returns negative signals for positions to exit.
        """
        signals = {}
        today = ctx.date

        for sym, pos in ctx.positions.items():
            if pos.shares <= 0:
                continue

            df = data_map.get(sym)
            if df is None or df.empty:
                continue

            current_price = ctx.get_price(sym)
            if current_price <= 0:
                continue

            # Time stop
            entry_info = getattr(pos, "entry_date", None)
            days_held = 999
            if hasattr(pos, "entry_date") and pos.entry_date:
                days_held = (today - pos.entry_date).days

            if days_held >= self.max_hold_days:
                signals[sym] = -1.0  # Exit
                continue

            # Profit/loss exit
            if pos.avg_cost > 0:
                pnl_pct = current_price / pos.avg_cost - 1
                if pnl_pct >= self.target_profit:
                    signals[sym] = -1.0  # Take profit
                elif pnl_pct <= self.stop_loss:
                    signals[sym] = -1.0  # Stop loss

            # Alpha turned bearish
            alpha = self.alpha_filter.compute_ensemble(sym, today, data_map)
            if alpha < -1.5 and days_held >= 2:
                signals[sym] = -0.5  # Soft exit

        return signals

    # ---- Helpers ----

    def _market_deviation(
        self, today: date, data_map: dict[str, pd.DataFrame]
    ) -> float:
        """HS300 deviation from MA40."""
        df = data_map.get("510300")
        if df is None or df.empty:
            return 0.0
        hist = df[df["date"] < pd.Timestamp(today)]
        if len(hist) < 45:
            return 0.0
        close = hist["close"]
        ma40 = close.rolling(40).mean()
        if pd.isna(ma40.iloc[-1]) or ma40.iloc[-1] <= 0:
            return 0.0
        return float((close.iloc[-1] - ma40.iloc[-1]) / ma40.iloc[-1])

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> Optional[pd.Series]:
        if len(close) < period + 1:
            return None
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / (loss.abs() + 1e-8)
        return 100.0 - 100.0 / (1.0 + rs)

    @staticmethod
    def _bollinger_lower(
        close: pd.Series, period: int, n_std: float
    ) -> Optional[float]:
        if len(close) < period:
            return None
        middle = close.rolling(period).mean()
        std = close.rolling(period).std()
        return float(middle.iloc[-1] - n_std * std.iloc[-1])
