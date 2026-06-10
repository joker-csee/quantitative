"""KNN Ensemble Alpha — multi-variant KNN with agreement filtering.

Upgrades over v1:
  1. KNN ENSEMBLE: 3 KNN variants vote (regime, regime+vol, regime+mom)
     → Numerai MMC principle: diversity > single best
  2. TIME-DECAY WEIGHTING: recent neighbors weighted higher
     → WorldQuant: fresher data has higher predictive power
  3. SIGNAL AGREEMENT FILTER: KNN must agree with simple momentum
     → Qlib meta-labeling: only act when models concur
  4. CROSS-SECTIONAL RANKING: predict relative rank, not absolute return
     → Qlib/WorldQuant: rank IC matters more than MSE
  5. DYNAMIC K: more neighbors when market is in "normal" regime
     → Optiver: adapt to data density

Sources:
  - Kaggle Optiver 1st place (KNN aggregation)
  - WorldQuant BRAIN multi-order alpha construction
  - Numerai MMC (model diversity scoring)
  - Microsoft Qlib (rank IC optimization)
"""

from datetime import date
from typing import Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from strategy.base import BaseStrategy
from engine.context import TradingContext


class KNNEnsembleAlpha(BaseStrategy):
    """Multi-variant KNN ensemble with agreement filtering."""

    def __init__(
        self,
        equity_etfs: list[str],
        bond_etfs: list[str],
        market_index: str = "510300",
        ma_period: int = 40,
        # KNN
        k_neighbors: int = 10,
        lookback_weeks: int = 156,
        # Ensemble weights for 3 KNN variants
        w_regime: float = 0.35,      # regime-only (most robust)
        w_vol: float = 0.30,          # regime + volatility
        w_momentum: float = 0.35,     # regime + momentum
        # Agreement filter
        require_momentum_agree: bool = True,  # KNN must agree with simple momentum
        agreement_threshold: float = 0.0,     # Both must predict > 0 to enter
        # Dynamic K
        dynamic_k: bool = True,
        k_min: int = 5,
        k_max: int = 20,
        # Time decay
        decay_halflife: int = 52,     # half-life in weeks (1 year)
        # Portfolio
        top_n: int = 3,
        oversold_threshold: float = -0.03,
        name: str = "KNN Ensemble Alpha",
    ):
        super().__init__(name=name)
        self.equity_etfs = equity_etfs
        self.bond_etfs = bond_etfs
        self.market_index = market_index
        self.ma_period = ma_period
        self.k = k_neighbors
        self.lookback_weeks = lookback_weeks
        self.w_regime = w_regime
        self.w_vol = w_vol
        self.w_momentum = w_momentum
        self.require_momentum_agree = require_momentum_agree
        self.agreement_threshold = agreement_threshold
        self.dynamic_k = dynamic_k
        self.k_min = k_min
        self.k_max = k_max
        self.decay_halflife = decay_halflife
        self.top_n = top_n
        self.oversold_threshold = oversold_threshold
        self.params = {k: v for k, v in locals().items()
                       if k not in ("self", "equity_etfs", "bond_etfs", "name")}

        # Caches
        self._cache: dict = {}  # symbol -> {set_id: (X, y, dates)}
        self._market_states: Optional[tuple] = None

    # ============================================================
    # MAIN SIGNAL PIPELINE
    # ============================================================

    def compute_full_signals(
        self, ctx: TradingContext, data_map: dict[str, pd.DataFrame]
    ) -> dict[str, float]:
        today = ctx.date
        regime = self._classify_regime(today, data_map)

        if regime == "uptrend":
            return self._ensemble_signals(today, data_map)
        elif regime == "oversold":
            return self._oversold_signals(today, data_map)
        else:
            return self._defensive_signals(today, data_map)

    def generate_signals(self, ctx: TradingContext) -> dict[str, float]:
        return {}

    # ============================================================
    # ENSEMBLE: 3 KNN variants → weighted average → agreement check
    # ============================================================

    def _ensemble_signals(
        self, today: date, data_map: dict
    ) -> dict[str, float]:
        """Three KNN variants vote, then agreement-filter the result."""

        # Current market state for dynamic K
        market_dev = abs(self._market_deviation(today, data_map))
        current_k = self._compute_dynamic_k(market_dev)

        predictions_v1 = {}  # regime-only
        predictions_v2 = {}  # regime+vol
        predictions_v3 = {}  # regime+momentum

        for sym in self.equity_etfs:
            # Variant 1: regime only
            p1 = self._knn_predict(sym, today, data_map, "regime", current_k)
            if p1 is not None:
                predictions_v1[sym] = p1

            # Variant 2: regime + volatility
            p2 = self._knn_predict(sym, today, data_map, "regime_vol", current_k)
            if p2 is not None:
                predictions_v2[sym] = p2

            # Variant 3: regime + momentum
            p3 = self._knn_predict(sym, today, data_map, "regime_mom", current_k)
            if p3 is not None:
                predictions_v3[sym] = p3

        # Ensembled prediction
        all_symbols = set(predictions_v1) | set(predictions_v2) | set(predictions_v3)
        ensemble = {}
        for sym in all_symbols:
            preds = []
            if sym in predictions_v1:
                preds.append(predictions_v1[sym] * self.w_regime)
            if sym in predictions_v2:
                preds.append(predictions_v2[sym] * self.w_vol)
            if sym in predictions_v3:
                preds.append(predictions_v3[sym] * self.w_momentum)
            if preds:
                # Weighted average (weights sum to 1 but may have missing variants)
                total_w = sum([
                    self.w_regime if sym in predictions_v1 else 0,
                    self.w_vol if sym in predictions_v2 else 0,
                    self.w_momentum if sym in predictions_v3 else 0,
                ])
                ensemble[sym] = sum(preds) / max(total_w, 0.01)

        if not ensemble:
            return {}

        # Cross-sectional ranking: convert to relative scores
        ranked = self._cross_sectional_rank(ensemble)

        # Agreement filter: KNN must agree with simple momentum
        if self.require_momentum_agree:
            momentum_scores = self._simple_momentum_scores(today, data_map)
            filtered = {}
            for sym, score in ranked.items():
                mom = momentum_scores.get(sym, 0)
                # Both KNN and momentum must be positive
                if score > self.agreement_threshold and mom > self.agreement_threshold:
                    # Agreement bonus: boost signal strength
                    filtered[sym] = score * (1.0 + min(abs(mom), 1.0) * 0.5)
            ranked = filtered

        # Top N
        sorted_sigs = sorted(ranked.items(), key=lambda x: x[1], reverse=True)
        positive = {s: v for s, v in sorted_sigs if v > 0}
        return dict(list(positive.items())[:self.top_n])

    # ============================================================
    # KNN PREDICT — multi-feature-set
    # ============================================================

    def _knn_predict(
        self, symbol: str, today: date, data_map: dict,
        feature_set: str, current_k: int
    ) -> Optional[float]:
        df = data_map.get(symbol)
        market_df = data_map.get(self.market_index)
        if df is None or df.empty:
            return None

        cache_key = f"{symbol}_{feature_set}"
        if cache_key not in self._cache:
            self._build_cache(symbol, df, market_df, feature_set)
        X, y, dates = self._cache.get(cache_key, (None, None, None))
        if X is None or len(X) < current_k + 3:
            return None

        current = self._encode_state(symbol, today, df, market_df, feature_set)
        if current is None:
            return None

        distances = np.linalg.norm(X - current, axis=1)
        nearest_idx = np.argsort(distances)[:current_k]

        # Time-decay weights: recent = higher weight
        n_total = len(dates)
        weights = np.array([
            2.0 ** (-(n_total - idx) / self.decay_halflife)
            for idx in nearest_idx
        ])
        # Blend with inverse distance
        dist_weights = 1.0 / (distances[nearest_idx] + 1e-6)
        weights = weights * dist_weights
        weights /= weights.sum()

        pred = float(np.dot(weights, y[nearest_idx]))
        return pred if not np.isnan(pred) else None

    # ============================================================
    # STATE CACHE BUILDING
    # ============================================================

    def _build_cache(
        self, symbol: str, df: pd.DataFrame, market_df: pd.DataFrame, feature_set: str
    ) -> None:
        """Precompute state vectors for a feature set."""
        cache_key = f"{symbol}_{feature_set}"

        df_w = df.set_index("date").resample("W").agg({
            "open": "first", "high": "max", "low": "min",
            "close": "last", "volume": "sum",
        }).dropna()

        n = len(df_w)
        if n < 60:
            self._cache[cache_key] = (None, None, None)
            return

        close_w = df_w["close"]

        # Market features
        mkt_dev = pd.Series(0.0, index=df_w.index)
        if market_df is not None:
            mkt_w = market_df.set_index("date").resample("W").agg({"close": "last"}).dropna()
            mkt_close = mkt_w["close"].reindex(df_w.index, method="ffill")
            mkt_ma = mkt_close.rolling(self.ma_period // 5).mean()
            mkt_dev = (mkt_close - mkt_ma) / (mkt_ma + 1e-8)

        features_list, targets, dates_list = [], [], []

        for i in range(40, n - 1):
            feats = []

            # Regime feature (always included)
            regime_val = float(mkt_dev.iloc[i]) if not pd.isna(mkt_dev.iloc[i]) else 0.0
            feats.append(regime_val)

            # Volatility feature
            if "vol" in feature_set and i >= 4:
                rets = close_w.iloc[max(0, i-4):i+1].pct_change().dropna()
                feats.append(float(rets.std()) if len(rets) > 1 else 0.0)

            # Momentum features
            if "mom" in feature_set:
                if i >= 1:
                    feats.append(float(close_w.iloc[i] / close_w.iloc[i-1] - 1))
                else:
                    feats.append(0.0)
                if i >= 4:
                    feats.append(float(close_w.iloc[i] / close_w.iloc[i-4] - 1))
                else:
                    feats.append(0.0)

            features_list.append(np.array(feats, dtype=float))
            targets.append(float(close_w.iloc[i+1] / close_w.iloc[i] - 1))
            dates_list.append(df_w.index[i])

        X = np.array(features_list)
        y = np.array(targets)
        if len(X) > 0:
            X = StandardScaler().fit_transform(X)
        self._cache[cache_key] = (X, y, dates_list)

    def _encode_state(
        self, symbol: str, today: date, df: pd.DataFrame,
        market_df: pd.DataFrame, feature_set: str
    ) -> Optional[np.ndarray]:
        """Encode current state matching the feature set."""
        hist = df[df["date"] < pd.Timestamp(today)]
        if len(hist) < 30:
            return None
        close = hist["close"]

        feats = []

        # Regime
        regime_val = 0.0
        if market_df is not None:
            mkt_hist = market_df[market_df["date"] < pd.Timestamp(today)]
            if len(mkt_hist) > self.ma_period:
                mkt_c = mkt_hist["close"]
                mkt_ma = mkt_c.rolling(self.ma_period).mean()
                if not pd.isna(mkt_ma.iloc[-1]) and mkt_ma.iloc[-1] > 0:
                    regime_val = float((mkt_c.iloc[-1] - mkt_ma.iloc[-1]) / mkt_ma.iloc[-1])
        feats.append(regime_val)

        # Volatility
        if "vol" in feature_set:
            rets = close.pct_change().dropna().tail(20)
            feats.append(float(rets.std()) if len(rets) > 5 else 0.0)

        # Momentum
        if "mom" in feature_set:
            feats.append(float(close.iloc[-1] / close.iloc[-5] - 1) if len(close) > 5 else 0.0)
            feats.append(float(close.iloc[-1] / close.iloc[-20] - 1) if len(close) > 20 else 0.0)

        state = np.array(feats, dtype=float).reshape(1, -1)
        norm = np.linalg.norm(state)
        return state / norm if norm > 0 else state

    # ============================================================
    # HELPERS
    # ============================================================

    def _compute_dynamic_k(self, market_deviation: float) -> int:
        """More neighbors in normal regimes, fewer in extreme regimes."""
        if not self.dynamic_k:
            return self.k
        # Extreme regime → fewer historical precedents → use fewer neighbors
        extremity = abs(market_deviation)
        if extremity > 0.08:
            return self.k_min
        elif extremity > 0.04:
            return (self.k_min + self.k) // 2
        else:
            return self.k  # normal regime → full K

    @staticmethod
    def _cross_sectional_rank(scores: dict[str, float]) -> dict[str, float]:
        """Convert absolute predictions to cross-sectional z-scores."""
        if len(scores) <= 1:
            return scores
        vals = np.array(list(scores.values()))
        mean, std = vals.mean(), vals.std()
        if std <= 0:
            return {s: 0.0 for s in scores}
        return {s: float((v - mean) / std) for s, v in scores.items()}

    def _simple_momentum_scores(
        self, today: date, data_map: dict
    ) -> dict[str, float]:
        """Simple 10/40/80-day momentum for agreement check."""
        scores = {}
        for sym in self.equity_etfs:
            df = data_map.get(sym)
            if df is None or df.empty:
                continue
            hist = df[df["date"] < pd.Timestamp(today)]
            if len(hist) < 85:
                continue
            c = hist["close"]
            ret_10 = c.iloc[-1] / c.iloc[-11] - 1 if len(c) > 10 else 0
            ret_40 = c.iloc[-1] / c.iloc[-41] - 1 if len(c) > 40 else 0
            ret_80 = c.iloc[-1] / c.iloc[-81] - 1 if len(c) > 80 else 0
            vol = c.pct_change().tail(60).std()
            scores[sym] = (0.5*ret_10 + 0.3*ret_40 + 0.2*ret_80) / (vol + 1e-6)
        return scores

    def _classify_regime(self, today: date, data_map: dict) -> str:
        df = data_map.get(self.market_index)
        if df is None or df.empty:
            return "defensive"
        hist = df[df["date"] < pd.Timestamp(today)]
        if len(hist) < self.ma_period + 5:
            return "defensive"
        close = hist["close"]
        ma = close.rolling(self.ma_period).mean()
        current, current_ma = close.iloc[-1], ma.iloc[-1]
        if pd.isna(current_ma) or current_ma <= 0:
            return "defensive"
        dev = (current - current_ma) / current_ma
        if dev < self.oversold_threshold:
            return "oversold"
        elif dev > 0:
            return "uptrend"
        return "defensive"

    def _market_deviation(self, today: date, data_map: dict) -> float:
        df = data_map.get(self.market_index)
        if df is None or df.empty:
            return 0.0
        hist = df[df["date"] < pd.Timestamp(today)]
        if len(hist) < self.ma_period + 5:
            return 0.0
        close = hist["close"]
        ma = close.rolling(self.ma_period).mean()
        if pd.isna(ma.iloc[-1]) or ma.iloc[-1] <= 0:
            return 0.0
        return float((close.iloc[-1] - ma.iloc[-1]) / ma.iloc[-1])

    def _oversold_signals(self, today: date, data_map: dict) -> dict[str, float]:
        signals = {}
        for sym in self.equity_etfs:
            df = data_map.get(sym)
            if df is None or df.empty:
                continue
            hist = df[df["date"] < pd.Timestamp(today)]
            if len(hist) < 20:
                continue
            close = hist["close"]
            rsi = self._rsi(close, 14)
            if rsi is not None and not pd.isna(rsi.iloc[-1]) and rsi.iloc[-1] < 35:
                signals[sym] = (35 - rsi.iloc[-1]) / 35
        sorted_sigs = sorted(signals.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_sigs[:self.top_n])

    def _defensive_signals(self, today: date, data_map: dict) -> dict[str, float]:
        if not self.bond_etfs:
            return {}
        best, best_ret = None, -999.0
        for code in self.bond_etfs:
            df = data_map.get(code)
            if df is None or df.empty:
                continue
            hist = df[df["date"] < pd.Timestamp(today)]
            if len(hist) < 20:
                continue
            ret = float(hist["close"].iloc[-1] / hist["close"].iloc[-20] - 1)
            if ret > best_ret:
                best_ret, best = ret, code
        if best and best_ret > -0.01:
            return {best: 1.0}
        return {}

    @staticmethod
    def _rsi(close: pd.Series, period: int) -> Optional[pd.Series]:
        if len(close) < period + 1:
            return None
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / (loss.abs() + 1e-8)
        return 100.0 - 100.0 / (1.0 + rs)
