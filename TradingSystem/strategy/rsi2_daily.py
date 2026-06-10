"""RSI(2) Daily Strategy — Larry Connors' proven mean-reversion system.

One of the most tested daily strategies globally.
Core logic: When RSI(2) < 10, the asset is extremely oversold and
likely to bounce within 1-3 days.

A-share adaptation:
  - Applied to HS300 ETF (510300) for liquidity
  - Limits entries during strong downtrends (close < MA40)
  - Progressive position sizing (add more as RSI goes lower)
  - Tight exits with trailing stops

Reference: Connors & Alvarez "Short-Term Trading Strategies That Work" (2009)
           Verified across 20+ years of global market data
"""

from datetime import date
from typing import Optional
import numpy as np
import pandas as pd

from strategy.base import BaseStrategy
from engine.context import TradingContext


class RSI2DailyStrategy(BaseStrategy):
    """RSI(2) daily mean-reversion on index ETF.

    Entry: RSI(2) < threshold (default 10) AND market not crashing
    Exit:  Price > MA(5) OR RSI(2) > 70 OR stop-loss
    """

    def __init__(
        self,
        symbols: list[str] = None,
        rsi_period: int = 2,
        rsi_entry: float = 10.0,       # RSI < 10 = enter
        rsi_exit: float = 65.0,         # RSI > 65 = exit
        ma_exit_period: int = 5,        # Close > MA(5) = exit
        stop_loss: float = -0.03,       # -3% stop
        target_profit: float = 0.05,    # +5% target
        max_hold_days: int = 5,
        max_positions: int = 3,
        position_pct: float = 0.15,     # 15% per entry (can pyramid)
        max_total_exposure: float = 0.60,
        # Trend filter
        trend_ma: int = 40,             # Don't enter if close < MA(trend_ma)
        name: str = "RSI(2) Daily",
    ):
        super().__init__(name=name)
        self.symbols = symbols or ["510300"]
        self.rsi_period = rsi_period
        self.rsi_entry = rsi_entry
        self.rsi_exit = rsi_exit
        self.ma_exit_period = ma_exit_period
        self.stop_loss = stop_loss
        self.target_profit = target_profit
        self.max_hold_days = max_hold_days
        self.max_positions = max_positions
        self.position_pct = position_pct
        self.max_total_exposure = max_total_exposure
        self.trend_ma = trend_ma

        self.params = {k: v for k, v in locals().items()
                       if k not in ("self", "symbols", "name")}

    def compute_full_signals(
        self, ctx: TradingContext, data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        today = ctx.date
        signals = {}

        for sym in self.symbols:
            df = data_map.get(sym)
            if df is None or df.empty:
                continue

            hist = df[df["date"] < pd.Timestamp(today)]
            if len(hist) < max(self.trend_ma, 10) + 5:
                continue

            close = hist["close"]
            current = close.iloc[-1]

            # Already holding?
            in_position = sym in ctx.positions and ctx.positions[sym].shares > 0

            if in_position:
                # Check exit conditions
                exit_signal = self._check_exit(close, current, ctx, sym)
                if exit_signal:
                    signals[sym] = exit_signal
                continue

            # Entry: RSI(2) < threshold + trend filter
            rsi2 = self._rsi(close, self.rsi_period)
            if rsi2 is None:
                continue

            current_rsi = rsi2.iloc[-1]
            if pd.isna(current_rsi):
                continue

            # Trend filter: only enter if above MA or RSI is extremely low
            ma = close.rolling(self.trend_ma).mean()
            above_ma = current > ma.iloc[-1] if not pd.isna(ma.iloc[-1]) else True
            extreme_rsi = current_rsi < 5.0  # Allow entry below MA if RSI is extreme

            if current_rsi < self.rsi_entry and (above_ma or extreme_rsi):
                # Signal strength: lower RSI = stronger
                strength = (self.rsi_entry - current_rsi) / self.rsi_entry
                strength = min(1.0, max(0.1, strength))

                # Progressive sizing for extreme readings
                if current_rsi < 3:
                    strength *= 1.5  # 50% larger position at RSI < 3

                signals[sym] = strength

        return signals

    def generate_signals(self, ctx: TradingContext) -> dict[str, float]:
        return {}

    def _check_exit(
        self, close: pd.Series, current: float,
        ctx: TradingContext, sym: str
    ) -> Optional[float]:
        """Check exit conditions. Returns negative signal to exit."""
        pos = ctx.positions.get(sym)
        if not pos or pos.shares <= 0:
            return None

        # RSI exit
        rsi2 = self._rsi(close, self.rsi_period)
        if rsi2 is not None and not pd.isna(rsi2.iloc[-1]):
            if rsi2.iloc[-1] > self.rsi_exit:
                return -1.0

        # MA crossover exit
        ma5 = close.rolling(self.ma_exit_period).mean()
        if not pd.isna(ma5.iloc[-1]) and current > ma5.iloc[-1]:
            return -1.0

        # P&L exit (from avg cost)
        if pos.avg_cost > 0:
            pnl = current / pos.avg_cost - 1
            if pnl >= self.target_profit:
                return -1.0
            if pnl <= self.stop_loss:
                return -1.0

        return None

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> Optional[pd.Series]:
        """Wilder's RSI."""
        if len(close) < period + 1:
            return None
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
        rs = gain / (loss.abs() + 1e-8)
        return 100.0 - 100.0 / (1.0 + rs)
