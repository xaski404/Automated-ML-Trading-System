"""OHLCV data fetcher with caching support.

Uses ``yfinance`` to download historical price data and caches results
locally to avoid redundant API calls during development.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

_CACHE_DIR = Path("data") / "cache"


class DataFetcher:
    """Fetches OHLCV data from Yahoo Finance with local CSV caching.

    Attributes:
        ticker: The ticker symbol to fetch (e.g. ``"BTC-USD"``).
        start_date: Start of the historical window (ISO format).
        end_date: End of the historical window (ISO format).

    Example::

        fetcher = DataFetcher("BTC-USD", "2020-01-01", "2025-12-31")
        df = fetcher.fetch()
    """

    def __init__(self, ticker: str, start_date: str, end_date: str) -> None:
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date

    def fetch(self, use_cache: bool = True) -> pd.DataFrame:
        """Download or load cached OHLCV data.

        Args:
            use_cache: If ``True``, attempt to load from local CSV first.

        Returns:
            DataFrame with columns ``Open, High, Low, Close, Volume``
            and a ``DatetimeIndex``.

        Raises:
            ValueError: If the downloaded data is empty.
        """
        cache_path = self._cache_path()

        if use_cache and cache_path.exists():
            logger.info("Loading cached data from %s", cache_path)
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            return self._validate(df)

        logger.info(
            "Downloading %s data from %s to %s",
            self.ticker,
            self.start_date,
            self.end_date,
        )

        df: pd.DataFrame = yf.download(
            self.ticker,
            start=self.start_date,
            end=self.end_date,
            progress=False,
            auto_adjust=True,
        )

        df = self._validate(df)
        self._save_cache(df, cache_path)
        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate the fetched data for completeness.

        Args:
            df: Raw OHLCV DataFrame.

        Returns:
            Cleaned DataFrame with standard column names.

        Raises:
            ValueError: If the DataFrame is empty.
        """
        if df.empty:
            raise ValueError(
                f"No data returned for {self.ticker} "
                f"({self.start_date} — {self.end_date})"
            )

        # Handle MultiIndex columns from yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        required_cols = {"Open", "High", "Low", "Close", "Volume"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Ensure sorted by date
        df = df.sort_index()

        missing_pct = df.isnull().mean().mean() * 100
        if missing_pct > 0:
            logger.warning(
                "Data contains %.2f%% missing values — forward-filling",
                missing_pct,
            )
            df = df.ffill().bfill()

        logger.info(
            "Data validated: %d rows, %s to %s",
            len(df),
            df.index.min().strftime("%Y-%m-%d"),
            df.index.max().strftime("%Y-%m-%d"),
        )
        return df

    @staticmethod
    def _save_cache(df: pd.DataFrame, path: Path) -> None:
        """Persist DataFrame to CSV cache.

        Args:
            df: DataFrame to cache.
            path: Destination file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path)
        logger.info("Cached data to %s", path)

    def _cache_path(self) -> Path:
        """Build a deterministic cache file path.

        Returns:
            Path to the cache CSV file.
        """
        safe_ticker = self.ticker.replace("/", "_").replace("-", "_")
        filename = f"{safe_ticker}_{self.start_date}_{self.end_date}.csv"
        return _CACHE_DIR / filename
