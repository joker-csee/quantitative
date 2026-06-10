"""Gap Trading Daily Strategy — exploits A-share T+1 opening gaps.

Unique daily-only edge:
  - A-share T+1: buyers today are locked in → creates predictable patterns
  - Gap-down at open → forced sellers exhausted → high gap-fill probability
  - Gap-up + high volume → momentum continuation (FOMO buying)

Based on widely-studied gap-fill dynamics and the西部证券 TOI factor.

Entry types:
  GAP_DOWN:  open < prev_close -1.5% → buy for gap fill (mean-reversion)
  GAP_UP:    open > prev_close +1.0% + vol spike → buy for continuation (momentum)
"""

from datetime import date
from typing import Optional
import numpy as np
import pandas as pd

from strategy.base import BaseStrategy
from strategy.alpha_filters import AlphaFilter
from engine.context import TradingContext


class GapTradingStrategy(BaseStrategy):
    """Daily gap trading exploiting A-share T+1 mechanics.

    Gap-down fills: when forced sellers push the open too low,
    the market tends to recover intraday or next day.

    Gap-up continuation: when positive news hits and volume confirms,
    the momentum tends to continue for 1-2 more days.
    """

    def __init__(
        self,
        symbols: list[str] = None,
        gap_down_pct: float = -0.015,    # -1.5% gap = down gap entry
        gap_up_pct: float = 0.010,        # +1.0% gap = up gap entry
        confirmation_volume: float = 1.3,  # 130% of avg volume = confirmation
        target_profit: float = 0.02,       # +2% take profit
        stop_loss: float = -0.02,          # -2% stop loss
        max_hold_days: int = 3,            # Short holding period
        max_positions: int = 3,
        position_pct: float = 0.10,
        name: str = "Gap Trading Daily",
    ):
        super().__init__(name=name)
        self.symbols = symbols or ["510300", "510050", "512880", "159915", "512100"]
        self.gap_down_pct = gap_down_pct
        self.gap_up_pct = gap_up_pct
        self.confirmation_volume = confirmation_volume
        self.target_profit = target_profit
        self.stop_loss = stop_loss
        self.max_hold_days = max_hold_days
        self.max_positions = max_positions
        self.position_pct = position_pct
        self.alpha_filter = AlphaFilter()
        self.params = {k: v for k, v in locals().items()
                       if k not in ("self", "symbols", "name", "alpha_filter")}

    def compute_full_signals(
        self, ctx: TradingContext, data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        today = ctx.date
        signals = {}

        # Check exits first
        for sym, pos in list(ctx.positions.items()):
            exit_sig = self._check_exit(sym, pos, ctx, data_map)
            if exit_sig:
                signals[sym] = exit_sig
                continue

            # Check if max hold reached
            if hasattr(pos, "entry_date"):
                days_held = (today - pos.entry_date).days if pos.entry_date else 0
                if days_held >= self.max_hold_days:
                    signals[sym] = -1.0

        # Available slots for new entries
        current_count = len([s for s in signals if signals[s] > 0]) + len(ctx.positions)
        available = self.max_positions - len(ctx.positions)

        if available <= 0:
            return signals

        # Scan for gap opportunities
        candidates = []
        for sym in self.symbols:
            if sym in ctx.positions:
                continue  # Already holding

            df = data_map.get(sym)
            if df is None or df.empty:
                continue

            hist = df[df["date"] < pd.Timestamp(today)]
            if len(hist) < 25:
                continue

            close_hist = hist["close"]
            open_hist = hist["open"]
            vol_hist = hist["volume"]
            prev_close = close_hist.iloc[-1]
            today_open = ctx.get_open_price(sym)

            if prev_close <= 0 or today_open <= 0:
                continue

            gap_pct = (today_open - prev_close) / prev_close

            # Average volume (20-day)
            avg_vol = vol_hist.tail(20).mean()
            today_vol = vol_hist.iloc[-1] if len(vol_hist) > 0 else 0
            vol_ratio = today_vol / avg_vol if avg_vol > 0 else 1.0

            # Alpha confirmation
            alpha = self.alpha_filter.compute_ensemble(sym, today, data_map)

            score = None

            # --- Gap Down Fill Entry ---
            if gap_pct <= self.gap_down_pct:
                # Buy the dip: gap down + volume spike = panic selling exhausted
                score = min(1.0, abs(gap_pct) / abs(self.gap_down_pct))

                # Alpha bonus: stronger reversal signal = higher score
                if alpha > 0:
                    score *= (1.0 + alpha * 0.3)

            # --- Gap Up Continuation Entry ---
            elif gap_pct >= self.gap_up_pct and vol_ratio > self.confirmation_volume:
                # Buy the breakout: gap up + high volume = genuine momentum
                score = min(1.0, gap_pct / (self.gap_up_pct * 2))
                if alpha > -0.3:  # Alpha not strongly negative
                    score *= 0.8  # Smaller position for continuation trades

            if score is not None and score > 0:
                candidates.append((sym, score, gap_pct, "DOWN" if gap_pct < 0 else "UP"))

        # Pick top candidates
        candidates.sort(key=lambda x: x[1], reverse=True)
        for sym, score, gap, direction in candidates[:available]:
            signals[sym] = min(1.0, score)

        return signals

    def generate_signals(self, ctx: TradingContext) -> dict[str, float]:
        return {}

    def _check_exit(
        self, sym: str, pos, ctx: TradingContext,
        data_map: dict[str, pd.DataFrame]
    ) -> Optional[float]:
        """Check profit/loss exits."""
        current = ctx.get_price(sym)
        if current <= 0 or pos.avg_cost <= 0:
            return None

        pnl = current / pos.avg_cost - 1
        if pnl >= self.target_profit:
            return -1.0
        if pnl <= self.stop_loss:
            return -1.0

        return None
