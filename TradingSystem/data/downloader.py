"""Data downloader: akshare -> local Parquet cache.

All downloaded data is cached as Parquet files. On subsequent runs,
only missing or stale data is re-downloaded.
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import akshare as ak

from config.settings import CACHE_DIR, PRICE_ADJUST


def _to_sina_symbol(code: str) -> str:
    """Convert ETF code to Sina symbol format.

    Shanghai: 5xxxxx or 6xxxxx -> 'sh' + code
    Shenzhen: others -> 'sz' + code
    """
    if code.startswith(("5", "6")):
        return f"sh{code}"
    return f"sz{code}"


class DataDownloader:
    """Download A-share data via akshare, cache as Parquet."""

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ---- daily K-line ----

    def download_daily_kline(
        self, symbol: str, start: str = "20200101", end: str = "20251231",
        adjust: str = None, force: bool = False
    ) -> pd.DataFrame:
        """Download daily K-line for a single A-share stock.

        Args:
            symbol: Stock code e.g. '000001' or '600519'
            start/end: Date strings in 'YYYYMMDD' format
            adjust: 'qfq'=前复权 (default), 'hfq'=后复权, ''=不复权
            force: If True, re-download even if cache exists.
        """
        adjust = adjust or PRICE_ADJUST
        cache_key = f"daily_{symbol}_{adjust}"
        if not force:
            cached = self._load(cache_key)
            if cached is not None:
                return cached

        # Try Sina API first (more reliable), fall back to eastmoney
        df = None
        sina_symbol = _to_sina_symbol(symbol)
        try:
            df = ak.stock_zh_a_daily(
                symbol=sina_symbol, start_date=start, end_date=end,
                adjust=adjust
            )
        except Exception:
            pass

        if df is None or df.empty:
            try:
                df = ak.stock_zh_a_hist(
                    symbol=symbol, period="daily",
                    start_date=start, end_date=end, adjust=adjust
                )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to download {symbol}: {e}"
                ) from e

        df = self._normalize_daily(df, symbol)
        self._save(cache_key, df)
        return df

    def download_daily_batch(
        self, symbols: list[str], start: str = "20200101",
        end: str = "20251231", adjust: str = None, force: bool = False
    ) -> dict[str, pd.DataFrame]:
        """Download daily K-line for multiple stocks.

        Returns dict[symbol] -> DataFrame. Failed downloads are skipped
        with a printed warning rather than crashing the batch.
        """
        result = {}
        failed = 0
        for i, sym in enumerate(symbols):
            try:
                result[sym] = self.download_daily_kline(
                    sym, start, end, adjust, force
                )
            except Exception as e:
                failed += 1
                print(f"  [{i+1}/{len(symbols)}] SKIP {sym}: {e}")
        if failed:
            print(f"Downloaded {len(result)}/{len(symbols)} stocks "
                  f"({failed} failed).")
        return result

    # ---- ETF ----

    def download_etf_daily(
        self, symbol: str, start: str = "20200101", end: str = "20251231",
        force: bool = False
    ) -> pd.DataFrame:
        """Download ETF daily data using Sina API (more reliable).

        The symbol is prefixed with 'sh' or 'sz' automatically:
        - 5xxxxx or 6xxxxx -> 'sh' (Shanghai)
        - others -> 'sz' (Shenzhen)
        """
        cache_key = f"etf_{symbol}_{start}_{end}"
        if not force:
            cached = self._load(cache_key)
            if cached is not None:
                return cached

        sina_symbol = _to_sina_symbol(symbol)
        try:
            df = ak.fund_etf_hist_sina(symbol=sina_symbol)
        except Exception as e:
            raise RuntimeError(
                f"Failed to download ETF {symbol} ({sina_symbol}): {e}"
            ) from e

        df = self._normalize_etf(df, symbol)
        # Filter date range
        if "date" in df.columns:
            df = df[
                (df["date"] >= pd.Timestamp(start))
                & (df["date"] <= pd.Timestamp(end))
            ]
        self._save(cache_key, df)
        return df

    def download_etf_batch(
        self, symbols: list[str], start: str = "20200101",
        end: str = "20251231", force: bool = False
    ) -> dict[str, pd.DataFrame]:
        """Download ETF data for multiple codes."""
        result = {}
        for sym in symbols:
            try:
                result[sym] = self.download_etf_daily(sym, start, end, force)
            except Exception as e:
                print(f"  SKIP ETF {sym}: {e}")
        return result

    # ---- index constituents ----

    def download_index_components(self, index_code: str) -> list[str]:
        """Get constituent stock codes for an index.

        Args:
            index_code: e.g. '000300' for HS300, '000905' for ZZ500
        """
        cache_key = f"components_{index_code}"
        cached = self._load(cache_key)
        if cached is not None:
            return cached["symbol"].tolist()

        try:
            df = ak.index_stock_cons(symbol=index_code)
        except Exception as e:
            raise RuntimeError(
                f"Failed to download components for {index_code}: {e}"
            ) from e

        symbols = sorted(set(df["品种代码"].astype(str).tolist()))
        result = pd.DataFrame({"symbol": symbols})
        self._save(cache_key, result)
        return symbols

    # ---- trade calendar ----

    def download_trade_calendar(self, force: bool = False) -> pd.DataFrame:
        """Download A-share trade calendar (is_trading_day per date)."""
        cache_key = "trade_calendar"
        if not force:
            cached = self._load(cache_key)
            if cached is not None:
                return cached

        df = ak.tool_trade_date_hist_sina()
        df = df.rename(columns={"trade_date": "date"})
        df["date"] = pd.to_datetime(df["date"])
        df["is_trading_day"] = True
        df = df[["date", "is_trading_day"]].sort_values("date").reset_index(drop=True)
        self._save(cache_key, df)
        return df

    # ---- cache helpers ----

    def _normalize_daily(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Normalize akshare daily K-line output to standard schema."""
        df = df.copy()
        col_map = {
            "日期": "date", "开盘": "open", "最高": "high",
            "最低": "low", "收盘": "close", "成交量": "volume",
            "成交额": "amount", "振幅": "amplitude",
            "涨跌幅": "pct_change", "涨跌额": "change",
            "换手率": "turnover_rate",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        df["date"] = pd.to_datetime(df["date"])
        df["symbol"] = symbol
        for col in ["open", "high", "low", "close"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "volume" in df.columns:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
        if "amount" in df.columns:
            df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
        # Compute pct_change if missing
        if "pct_change" not in df.columns and "close" in df.columns:
            df["pct_change"] = df["close"].pct_change() * 100
        return df.sort_values("date").reset_index(drop=True)

    def _normalize_etf(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Normalize akshare ETF hist output."""
        df = df.copy()
        col_map = {
            "日期": "date", "开盘": "open", "最高": "high",
            "最低": "low", "收盘": "close", "成交量": "volume",
            "成交额": "amount",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        df["date"] = pd.to_datetime(df["date"])
        df["symbol"] = symbol
        for col in ["open", "high", "low", "close"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df.sort_values("date").reset_index(drop=True)

    def _cache_path(self, key: str) -> Path:
        safe = key.replace("/", "_").replace("\\", "_")
        return self.cache_dir / f"{safe}.parquet"

    def _save(self, key: str, df: pd.DataFrame) -> None:
        df.to_parquet(self._cache_path(key), index=False)

    def _load(self, key: str) -> Optional[pd.DataFrame]:
        path = self._cache_path(key)
        if path.exists():
            return pd.read_parquet(path)
        return None
