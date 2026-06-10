"""Tests for data cleaner module."""

import pandas as pd
import numpy as np
from data.cleaner import DataCleaner


class TestSuspensionDetection:
    def test_normal_days_not_suspended(self, sample_daily_df):
        suspended = DataCleaner.mark_suspended(sample_daily_df)
        assert not suspended.any()

    def test_zero_volume_is_suspended(self, sample_daily_df):
        df = sample_daily_df.copy()
        df.loc[0, "volume"] = 0
        suspended = DataCleaner.mark_suspended(df)
        assert suspended.iloc[0]

    def test_remove_suspended_drops_rows(self, sample_daily_df):
        df = sample_daily_df.copy()
        df.loc[2:4, "volume"] = 0
        clean = DataCleaner.remove_suspended(df)
        assert len(clean) == len(df) - 3

    def test_no_suspension_marks_all_trading(self, sample_daily_df):
        dates = DataCleaner.get_tradable_dates(sample_daily_df)
        assert len(dates) == len(sample_daily_df)


class TestSTDetection:
    def test_st_prefix(self):
        assert DataCleaner.is_st_stock("ST瑞德")
        assert DataCleaner.is_st_stock("*ST信通")

    def test_st_suffix(self):
        assert DataCleaner.is_st_stock("华仪ST")

    def test_non_st(self):
        assert not DataCleaner.is_st_stock("贵州茅台")
        assert not DataCleaner.is_st_stock("中国平安")

    def test_delist(self):
        assert DataCleaner.is_st_stock("退市博元")
        assert DataCleaner.is_st_stock("退市秋林")

    def test_none_name(self):
        assert not DataCleaner.is_st_stock(None)
        assert not DataCleaner.is_st_stock("")


class TestOutlierDetection:
    def test_normal_data_no_outliers(self, sample_daily_df):
        outliers = DataCleaner.detect_price_outliers(sample_daily_df)
        assert not outliers.any()

    def test_jump_detected_as_outlier(self, sample_daily_df):
        df = sample_daily_df.copy()
        df.loc[5, "close"] = df.loc[4, "close"] * 1.5
        outliers = DataCleaner.detect_price_outliers(df, threshold=0.20)
        assert outliers.iloc[5]

    def test_daily_limit_not_outlier(self, sample_daily_df):
        """A 10% move (daily limit) should not be flagged."""
        df = sample_daily_df.copy()
        df.loc[5, "close"] = df.loc[4, "close"] * 1.10
        outliers = DataCleaner.detect_price_outliers(df, threshold=0.20)
        assert not outliers.iloc[5]


class TestUniverseFilter:
    def test_excludes_st(self):
        names = {"000001": "ST瑞德", "000002": "贵州茅台"}
        result = DataCleaner.filter_universe(
            ["000001", "000002"], stock_names=names
        )
        assert result == ["000002"]

    def test_no_names_passes_all(self):
        result = DataCleaner.filter_universe(
            ["000001", "000002"], stock_names=None
        )
        assert result == ["000001", "000002"]


class TestContinuity:
    def test_no_gaps_in_daily_data(self, sample_daily_df):
        gaps = DataCleaner.validate_continuity(sample_daily_df)
        assert len(gaps) == 0

    def test_detects_long_gap(self, sample_daily_df):
        df = sample_daily_df.copy()
        gap_date = pd.Timestamp("2025-06-01")
        extra = pd.DataFrame({
            "date": [gap_date],
            "close": [10.0],
            "volume": [1000],
        })
        df = pd.concat([df, extra], ignore_index=True)
        gaps = DataCleaner.validate_continuity(df)
        assert len(gaps) > 0
