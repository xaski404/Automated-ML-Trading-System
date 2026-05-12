"""Data processor — technical indicators, target engineering and normalisation.

Computes RSI, MACD, SMA, EMA, ATR, OBV, Bollinger Bands, multi-timeframe
returns manually (no ``ta-lib`` dependency) and performs chronological
train/val/test splitting with scaler fitted exclusively on training data
to prevent look-ahead bias.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class ProcessedData:
    """Container for processed and split datasets.

    Attributes:
        train: Training DataFrame (features + target).
        val: Validation DataFrame.
        test: Test DataFrame.
        feature_columns: Names of feature columns used by the model.
        target_column: Name of the target column.
        scaler: Fitted scaler instance for inverse transformations.
        raw_test: Un-normalised test DataFrame (used by backtester).
    """

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    feature_columns: List[str]
    target_column: str
    scaler: object
    raw_test: pd.DataFrame


class DataProcessor:
    """Pipeline for feature engineering, normalisation and data splitting.

    Args:
        indicators: List of indicator names to compute.
        target: Target variable type — ``"log_return"`` or ``"direction"``.
        normalization: Normalisation strategy — ``"standard"`` or ``"minmax"``.
        train_ratio: Fraction of data used for training.
        val_ratio: Fraction of data used for validation.

    Example::

        processor = DataProcessor(
            indicators=["rsi", "macd", "atr", "bbands_pct"],
            target="log_return",
            normalization="standard",
            train_ratio=0.7,
            val_ratio=0.15,
        )
        processed = processor.process(raw_df)
    """

    def __init__(
        self,
        indicators: List[str],
        target: Literal["log_return", "direction"] = "log_return",
        normalization: Literal["standard", "minmax"] = "standard",
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
    ) -> None:
        self.indicators = indicators
        self.target = target
        self.normalization = normalization
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

    def process(self, df: pd.DataFrame) -> ProcessedData:
        """Run the full processing pipeline.

        1. Compute technical indicators.
        2. Compute target variable.
        3. Drop NaN rows introduced by lagging indicators.
        4. Split chronologically into train / val / test.
        5. Normalise features (scaler fitted on train only).

        Args:
            df: Raw OHLCV DataFrame.

        Returns:
            A ``ProcessedData`` container with all splits and metadata.
        """
        logger.info("Starting data processing pipeline")

        # 1. Technical indicators
        df = self._add_indicators(df)

        # 2. Target engineering
        df = self._add_target(df)

        # 3. Drop NaN rows
        initial_len = len(df)
        df = df.dropna().reset_index(drop=True)
        logger.info(
            "Dropped %d NaN rows (%.1f%%)",
            initial_len - len(df),
            (initial_len - len(df)) / initial_len * 100,
        )

        # 4. Chronological split
        train_df, val_df, test_df = self._split(df)

        # Keep raw test for backtester (before normalisation)
        raw_test = test_df.copy()

        # 5. Feature columns
        feature_cols = self._feature_columns(df)
        target_col = self.target

        # 6. Normalise
        train_df, val_df, test_df, scaler = self._normalise(
            train_df, val_df, test_df, feature_cols
        )

        logger.info(
            "Processing complete — train=%d, val=%d, test=%d, features=%d",
            len(train_df),
            len(val_df),
            len(test_df),
            len(feature_cols),
        )

        return ProcessedData(
            train=train_df,
            val=val_df,
            test=test_df,
            feature_columns=feature_cols,
            target_column=target_col,
            scaler=scaler,
            raw_test=raw_test,
        )

    # ------------------------------------------------------------------
    # Technical indicators (manual implementations)
    # ------------------------------------------------------------------

    def _add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute requested technical indicators and append as columns.

        Args:
            df: OHLCV DataFrame.

        Returns:
            DataFrame with indicator columns appended.
        """
        df = df.copy()

        # Group indicators that are computed together
        macd_family = {"macd", "macd_signal", "macd_hist"}
        bbands_family = {"bbands_upper", "bbands_lower", "bbands_pct"}

        # Compute MACD family together to avoid redundant work
        macd_needed = macd_family & set(self.indicators)
        if macd_needed:
            df = self._compute_macd(df)

        # Compute Bollinger Bands family together
        bbands_needed = bbands_family & set(self.indicators)
        if bbands_needed:
            df = self._compute_bollinger_bands(df)

        # Dispatch individual indicators
        individual_map: Dict[str, callable] = {
            "rsi": self._compute_rsi,
            "sma_20": self._compute_sma_20,
            "ema_12": self._compute_ema_12,
            "atr": self._compute_atr,
            "obv": self._compute_obv,
            "return_1d": self._compute_return_1d,
            "return_5d": self._compute_return_5d,
            "return_20d": self._compute_return_20d,
            "volume_sma_ratio": self._compute_volume_sma_ratio,
            "day_of_week": self._compute_day_of_week,
        }

        skip = macd_family | bbands_family
        for indicator in self.indicators:
            if indicator in skip:
                continue
            compute_fn = individual_map.get(indicator)
            if compute_fn is None:
                logger.warning("Unknown indicator: %s — skipping", indicator)
                continue
            df = compute_fn(df)

        logger.info("Computed %d indicators: %s", len(self.indicators), self.indicators)
        return df

    # ---- Original indicators ----

    @staticmethod
    def _compute_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Compute Relative Strength Index.

        Args:
            df: DataFrame with ``Close`` column.
            period: Look-back period (default: 14).

        Returns:
            DataFrame with ``rsi`` column appended.
        """
        delta = df["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()

        rs = avg_gain / avg_loss.replace(0, np.finfo(float).eps)
        df["rsi"] = 100 - (100 / (1 + rs))
        return df

    @staticmethod
    def _compute_macd(
        df: pd.DataFrame,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
    ) -> pd.DataFrame:
        """Compute MACD line, signal line and histogram.

        Args:
            df: DataFrame with ``Close`` column.
            fast: Fast EMA period.
            slow: Slow EMA period.
            signal: Signal line EMA period.

        Returns:
            DataFrame with ``macd``, ``macd_signal``, ``macd_hist`` columns.
        """
        ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
        ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()
        df["macd"] = ema_fast - ema_slow
        df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]
        return df

    @staticmethod
    def _compute_sma_20(df: pd.DataFrame) -> pd.DataFrame:
        """Compute 20-period Simple Moving Average.

        Args:
            df: DataFrame with ``Close`` column.

        Returns:
            DataFrame with ``sma_20`` column appended.
        """
        df["sma_20"] = df["Close"].rolling(window=20).mean()
        return df

    @staticmethod
    def _compute_ema_12(df: pd.DataFrame) -> pd.DataFrame:
        """Compute 12-period Exponential Moving Average.

        Args:
            df: DataFrame with ``Close`` column.

        Returns:
            DataFrame with ``ema_12`` column appended.
        """
        df["ema_12"] = df["Close"].ewm(span=12, adjust=False).mean()
        return df

    # ---- NEW indicators ----

    @staticmethod
    def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Compute Average True Range — measures volatility.

        ATR tells the model whether the market is calm or volatile.
        Higher ATR = more risk per trade.

        Args:
            df: DataFrame with ``High``, ``Low``, ``Close`` columns.
            period: Smoothing period (default: 14).

        Returns:
            DataFrame with ``atr`` column appended.
        """
        high_low = df["High"] - df["Low"]
        high_close = (df["High"] - df["Close"].shift(1)).abs()
        low_close = (df["Low"] - df["Close"].shift(1)).abs()

        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["atr"] = true_range.rolling(window=period).mean()
        return df

    @staticmethod
    def _compute_obv(df: pd.DataFrame) -> pd.DataFrame:
        """Compute On-Balance Volume — confirms price trends with volume.

        Rising OBV + rising price = strong trend.
        Rising price WITHOUT rising OBV = weak/false move.

        Args:
            df: DataFrame with ``Close`` and ``Volume`` columns.

        Returns:
            DataFrame with ``obv`` column appended.
        """
        direction = np.sign(df["Close"].diff())
        df["obv"] = (direction * df["Volume"]).cumsum()
        return df

    @staticmethod
    def _compute_bollinger_bands(
        df: pd.DataFrame, period: int = 20, num_std: float = 2.0
    ) -> pd.DataFrame:
        """Compute Bollinger Bands — dynamic support/resistance levels.

        Price near upper band = potentially overbought.
        Price near lower band = potentially oversold.
        bbands_pct shows where price is within the bands (0-1 range).

        Args:
            df: DataFrame with ``Close`` column.
            period: Moving average period (default: 20).
            num_std: Number of standard deviations (default: 2).

        Returns:
            DataFrame with ``bbands_upper``, ``bbands_lower``,
            ``bbands_pct`` columns.
        """
        sma = df["Close"].rolling(window=period).mean()
        std = df["Close"].rolling(window=period).std()

        df["bbands_upper"] = sma + (std * num_std)
        df["bbands_lower"] = sma - (std * num_std)

        band_width = df["bbands_upper"] - df["bbands_lower"]
        df["bbands_pct"] = (df["Close"] - df["bbands_lower"]) / band_width.replace(
            0, np.finfo(float).eps
        )
        return df

    @staticmethod
    def _compute_return_1d(df: pd.DataFrame) -> pd.DataFrame:
        """Compute 1-day percentage return — short-term momentum.

        Args:
            df: DataFrame with ``Close`` column.

        Returns:
            DataFrame with ``return_1d`` column appended.
        """
        df["return_1d"] = df["Close"].pct_change(periods=1)
        return df

    @staticmethod
    def _compute_return_5d(df: pd.DataFrame) -> pd.DataFrame:
        """Compute 5-day percentage return — weekly momentum.

        Args:
            df: DataFrame with ``Close`` column.

        Returns:
            DataFrame with ``return_5d`` column appended.
        """
        df["return_5d"] = df["Close"].pct_change(periods=5)
        return df

    @staticmethod
    def _compute_return_20d(df: pd.DataFrame) -> pd.DataFrame:
        """Compute 20-day percentage return — monthly momentum.

        Args:
            df: DataFrame with ``Close`` column.

        Returns:
            DataFrame with ``return_20d`` column appended.
        """
        df["return_20d"] = df["Close"].pct_change(periods=20)
        return df

    @staticmethod
    def _compute_volume_sma_ratio(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
        """Compute volume to SMA ratio — detects unusual volume spikes.

        Ratio > 1 = above-average volume (significant move).
        Ratio < 1 = below-average volume (low conviction).

        Args:
            df: DataFrame with ``Volume`` column.
            period: Moving average period (default: 20).

        Returns:
            DataFrame with ``volume_sma_ratio`` column appended.
        """
        vol_sma = df["Volume"].rolling(window=period).mean()
        df["volume_sma_ratio"] = df["Volume"] / vol_sma.replace(
            0, np.finfo(float).eps
        )
        return df

    @staticmethod
    def _compute_day_of_week(df: pd.DataFrame) -> pd.DataFrame:
        """Compute day of week — captures weekly seasonality.

        Crypto markets often have patterns (e.g. weekend sell-offs).
        Encoded as 0 (Monday) to 6 (Sunday), then normalised to 0-1.

        Args:
            df: DataFrame with a DatetimeIndex.

        Returns:
            DataFrame with ``day_of_week`` column appended.
        """
        if isinstance(df.index, pd.DatetimeIndex):
            df["day_of_week"] = df.index.dayofweek / 6.0
        else:
            # Fallback: if index was reset, use zeros
            df["day_of_week"] = 0.0
            logger.warning(
                "Index is not DatetimeIndex — day_of_week set to 0"
            )
        return df

    # ------------------------------------------------------------------
    # Target variable
    # ------------------------------------------------------------------

    def _add_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute the target variable.

        Args:
            df: DataFrame with ``Close`` column.

        Returns:
            DataFrame with target column (``log_return`` or ``direction``).
        """
        df = df.copy()
        df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))

        if self.target == "direction":
            df["direction"] = (df["log_return"] > 0).astype(int)

        logger.info("Target variable: %s", self.target)
        return df

    # ------------------------------------------------------------------
    # Splitting and normalisation
    # ------------------------------------------------------------------

    def _split(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data chronologically into train / val / test sets.

        Args:
            df: Full processed DataFrame.

        Returns:
            Tuple of (train, validation, test) DataFrames.
        """
        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end = int(n * (self.train_ratio + self.val_ratio))

        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()

        logger.info(
            "Split — train: %d (%.0f%%), val: %d (%.0f%%), test: %d (%.0f%%)",
            len(train_df),
            len(train_df) / n * 100,
            len(val_df),
            len(val_df) / n * 100,
            len(test_df),
            len(test_df) / n * 100,
        )
        return train_df, val_df, test_df

    def _normalise(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        test: pd.DataFrame,
        feature_cols: List[str],
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, object]:
        """Normalise features — scaler fitted ONLY on training data.

        Args:
            train: Training DataFrame.
            val: Validation DataFrame.
            test: Test DataFrame.
            feature_cols: Column names to normalise.

        Returns:
            Tuple of (train, val, test, fitted_scaler).
        """
        if self.normalization == "standard":
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler()

        # Fit on train only
        scaler.fit(train[feature_cols].values)

        for split_df in (train, val, test):
            split_df.loc[:, feature_cols] = scaler.transform(
                split_df[feature_cols].values
            )

        logger.info("Normalisation applied: %s (fit on train)", self.normalization)
        return train, val, test, scaler

    def _feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Determine which columns are features for the model.

        Excludes raw OHLCV columns and the target, keeping only
        engineered indicators plus normalised Close.

        Args:
            df: Processed DataFrame.

        Returns:
            List of feature column names.
        """
        exclude = {"Open", "High", "Low", "Volume", "log_return", "direction"}
        cols = [c for c in df.columns if c not in exclude]
        return cols
