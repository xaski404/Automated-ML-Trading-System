"""PyTorch Dataset and DataLoader factory for time-series sliding windows.

Transforms processed DataFrames into supervised learning sequences
using a look-back window approach.
"""

import logging
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


class TimeSeriesDataset(Dataset):
    """Sliding-window dataset for time-series prediction.

    For each index ``t``, produces:
    - ``X``: feature matrix of shape ``(sequence_length, n_features)``
      covering the window ``[t - sequence_length, t)``.
    - ``y``: target value at time ``t``.

    Args:
        data: DataFrame containing both feature and target columns.
        feature_columns: Names of the feature columns.
        target_column: Name of the target column.
        sequence_length: Number of past time-steps per sample.

    Example::

        ds = TimeSeriesDataset(df, features, "log_return", seq_len=60)
        X, y = ds[0]  # X: (60, n_features), y: scalar
    """

    def __init__(
        self,
        data: pd.DataFrame,
        feature_columns: List[str],
        target_column: str,
        sequence_length: int,
    ) -> None:
        self.sequence_length = sequence_length
        self.target_column = target_column

        self.features = data[feature_columns].values.astype(np.float32)
        self.targets = data[target_column].values.astype(np.float32)

        logger.debug(
            "TimeSeriesDataset created — %d samples, seq_len=%d, features=%d",
            len(self),
            sequence_length,
            len(feature_columns),
        )

    def __len__(self) -> int:
        """Return number of valid samples."""
        return max(0, len(self.features) - self.sequence_length)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return a single (features_window, target) pair.

        Args:
            idx: Sample index.

        Returns:
            Tuple of (X, y) tensors.
        """
        start = idx
        end = idx + self.sequence_length

        x = torch.tensor(self.features[start:end], dtype=torch.float32)
        y = torch.tensor(self.targets[end], dtype=torch.float32)
        return x, y


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: List[str],
    target_column: str,
    sequence_length: int,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation and test DataLoaders.

    Args:
        train_df: Training split DataFrame.
        val_df: Validation split DataFrame.
        test_df: Test split DataFrame.
        feature_columns: Feature column names.
        target_column: Target column name.
        sequence_length: Look-back window size.
        batch_size: Batch size for the DataLoaders.

    Returns:
        Tuple of ``(train_loader, val_loader, test_loader)``.
    """
    train_ds = TimeSeriesDataset(
        train_df, feature_columns, target_column, sequence_length
    )
    val_ds = TimeSeriesDataset(
        val_df, feature_columns, target_column, sequence_length
    )
    test_ds = TimeSeriesDataset(
        test_df, feature_columns, target_column, sequence_length
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=False, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, drop_last=False
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, drop_last=False
    )

    logger.info(
        "DataLoaders created — train=%d batches, val=%d batches, test=%d batches",
        len(train_loader),
        len(val_loader),
        len(test_loader),
    )
    return train_loader, val_loader, test_loader
