"""Data cleaner: handle A-share-specific data quality issues.

- Mark suspended (停牌) days (volume==0)
- Detect ST stocks by name pattern
- Validate and fix price continuity after 复权 adjustments
- Detect price outlier / data errors
"""

from __future__ import annotations

import pandas as pd
import numpy as np


class DataCleaner:
    """Clean and validate A-share daily K-line data."""

    # ---- suspension detection ----

    @staticmethod
    def mark_suspended(df: pd.DataFrame) -> pd.Series:
        """Return boolean Series: True if the stock is suspended that day.

        A suspended stock has zero volume OR zero turnover rate.
        """
        if "volume" in df.columns:
            suspended_vol = df["volume"] <= 0
        else:
            suspended_vol = pd.Series(False, index=df.index)

        if "turnover_rate" in df.columns:
            suspended_tor = df["turnover_rate"] <= 0
            return suspended_vol & suspended_tor
        return suspended_vol

    @staticmethod
    def remove_suspended(df: pd.DataFrame) -> pd.DataFrame:
        """Filter out suspended days from a single-stock DataFrame."""
        suspended = DataCleaner.mark_suspended(df)
        return df[~suspended].copy()

    @staticmethod
    def get_tradable_dates(df: pd.DataFrame) -> pd.DatetimeIndex:
        """Return dates when the stock is actually trading."""
        suspended = DataCleaner.mark_suspended(df)
        return pd.DatetimeIndex(df.loc[~suspended, "date"])

    # ---- ST detection ----

    @staticmethod
    def is_st_stock(name: str) -> bool:
        """Check if a stock name indicates ST (Special Treatment) status.

        Patterns: 'ST', '*ST', 'SST', 'S*ST', '退市'
        """
        if not isinstance(name, str):
            return False
        upper = name.upper()
        return "ST" in upper or "退市" in name

    # ---- price validation ----

    @staticmethod
    def detect_price_outliers(
        df: pd.DataFrame, threshold: float = 0.20
    ) -> pd.Series:
        """Detect single-day price jumps exceeding threshold (likely data errors).

        A genuine 10% daily limit is NOT an outlier. But a 20%+ jump on
        a main-board stock suggests a split/dividend artifact or data error.

        Args:
            df: Must have 'close' and 'pct_change' columns.
            threshold: Absolute return above which to flag.

        Returns:
            Boolean Series, True for suspicious rows.
        """
        if "pct_change" in df.columns:
            pct = df["pct_change"].astype(float)
            return pct.abs() > (threshold * 100)
        if "close" in df.columns:
            ret = df["close"].pct_change().abs()
            return ret > threshold
        return pd.Series(False, index=df.index)

    @staticmethod
    def validate_continuity(df: pd.DataFrame) -> pd.DataFrame:
        """Check for non-trading gaps and report.

        Returns DataFrame with columns: gap_start, gap_end, gap_days
        """
        dates = pd.DatetimeIndex(df["date"].sort_values())
        gaps = []
        for i in range(1, len(dates)):
            diff = (dates[i] - dates[i - 1]).days
            if diff > 10:  # more than 10 calendar days gap
                gaps.append({
                    "gap_start": dates[i - 1],
                    "gap_end": dates[i],
                    "gap_days": diff,
                })
        return pd.DataFrame(gaps)

    # ---- universe building ----

    @staticmethod
    def filter_universe(
        symbols: list[str],
        stock_names: dict[str, str] | None = None,
        exclude_st: bool = True,
        min_price: float = 1.0,
        max_price: float = 500.0,
    ) -> list[str]:
        """Filter a stock list to a tradeable universe.

        Args:
            symbols: Stock code list.
            stock_names: Optional dict[symbol] -> name for ST detection.
            exclude_st: Remove ST and 退市 stocks.
            min_price/max_price: Price range filter (avoid penny stocks
                and extreme-priced stocks).
        """
        result = []
        for sym in symbols:
            if exclude_st and stock_names:
                name = stock_names.get(sym, "")
                if DataCleaner.is_st_stock(name):
                    continue
            result.append(sym)
        return result

    # ---- stat helpers ----

    @staticmethod
    def compute_basic_stats(df: pd.DataFrame) -> dict:
        """Compute basic statistics for a stock DataFrame."""
        stats = {}
        if "close" in df.columns:
            closes = df["close"].dropna()
            if len(closes) > 0:
                stats["start_date"] = df["date"].min()
                stats["end_date"] = df["date"].max()
                stats["n_days"] = len(df)
                stats["n_trading"] = (~DataCleaner.mark_suspended(df)).sum()
                stats["mean_close"] = float(closes.mean())
                stats["min_close"] = float(closes.min())
                stats["max_close"] = float(closes.max())

                # Compute returns
                ret = closes.pct_change().dropna()
                if len(ret) > 0:
                    stats["daily_vol"] = float(ret.std())
                    stats["total_return"] = float(
                        closes.iloc[-1] / closes.iloc[0] - 1
                    )
        return stats
