"""LSTM model for financial time-series prediction.

Supports both regression (predicting log returns) and binary
classification (predicting price direction).
"""

import logging
from typing import Literal

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class LSTMModel(nn.Module):
    """Multi-layer LSTM with dropout and a linear output head.

    Args:
        input_size: Number of input features per time-step.
        hidden_size: Dimensionality of the LSTM hidden state.
        num_layers: Number of stacked LSTM layers.
        dropout: Dropout probability between LSTM layers.
        output_mode: ``"regression"`` (1 output) or ``"classification"``
            (2 outputs — logits for direction 0/1).

    Example::

        model = LSTMModel(
            input_size=7,
            hidden_size=128,
            num_layers=2,
            dropout=0.3,
            output_mode="regression",
        )
        out = model(x)  # x: (batch, seq_len, 7) → out: (batch, 1)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        output_mode: Literal["regression", "classification"] = "regression",
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_mode = output_mode

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(p=dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)

        output_size = 1 if output_mode == "regression" else 2
        self.fc = nn.Linear(hidden_size, output_size)

        self._init_weights()

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(
            "LSTMModel initialised — layers=%d, hidden=%d, params=%s, mode=%s",
            num_layers,
            hidden_size,
            f"{total_params:,}",
            output_mode,
        )

    def _init_weights(self) -> None:
        """Apply Xavier uniform initialisation to the output layer."""
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(batch, seq_len, input_size)``.

        Returns:
            - Regression: tensor of shape ``(batch, 1)``.
            - Classification: tensor of shape ``(batch, 2)`` (raw logits).
        """
        # lstm_out: (batch, seq_len, hidden_size)
        lstm_out, _ = self.lstm(x)

        # Take the last time-step's output
        last_hidden = lstm_out[:, -1, :]  # (batch, hidden_size)
        last_hidden = self.layer_norm(last_hidden)
        last_hidden = self.dropout(last_hidden)

        output = self.fc(last_hidden)  # (batch, 1) or (batch, 2)
        return output
