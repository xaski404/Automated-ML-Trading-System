"""Encoder-only Transformer model for financial time-series prediction.

Uses sinusoidal positional encoding and a ``TransformerEncoder`` stack
followed by a linear output head. Supports regression and classification.
"""

import logging
import math
from typing import Literal

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017).

    Args:
        d_model: Dimensionality of the model embeddings.
        max_len: Maximum sequence length supported.
        dropout: Dropout applied after adding positional encoding.
    """

    def __init__(
        self, d_model: int, max_len: int = 5000, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input.

        Args:
            x: Input tensor of shape ``(batch, seq_len, d_model)``.

        Returns:
            Tensor with positional information added.
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TransformerModel(nn.Module):
    """Encoder-only Transformer for time-series prediction.

    Args:
        input_size: Number of input features per time-step.
        d_model: Internal dimensionality of the transformer.
        nhead: Number of attention heads.
        num_encoder_layers: Number of transformer encoder layers.
        dim_feedforward: Hidden size of the feed-forward network.
        dropout: Dropout probability.
        output_mode: ``"regression"`` (1 output) or ``"classification"``
            (2 outputs).

    Example::

        model = TransformerModel(
            input_size=7,
            d_model=64,
            nhead=4,
            num_encoder_layers=2,
            dim_feedforward=256,
            dropout=0.1,
            output_mode="regression",
        )
        out = model(x)  # x: (batch, seq_len, 7) → out: (batch, 1)
    """

    def __init__(
        self,
        input_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        output_mode: Literal["regression", "classification"] = "regression",
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.output_mode = output_mode

        # Project input features to d_model
        self.input_projection = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers
        )

        self.layer_norm = nn.LayerNorm(d_model)

        output_size = 1 if output_mode == "regression" else 2
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(d_model // 2, output_size),
        )

        self._init_weights()

        total_params = sum(p.numel() for p in self.parameters())
        logger.info(
            "TransformerModel initialised — d_model=%d, heads=%d, "
            "layers=%d, params=%s, mode=%s",
            d_model,
            nhead,
            num_encoder_layers,
            f"{total_params:,}",
            output_mode,
        )

    def _init_weights(self) -> None:
        """Apply Xavier uniform initialisation to linear layers."""
        for module in self.fc:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape ``(batch, seq_len, input_size)``.

        Returns:
            - Regression: tensor of shape ``(batch, 1)``.
            - Classification: tensor of shape ``(batch, 2)`` (raw logits).
        """
        # Project input to d_model
        x = self.input_projection(x)  # (batch, seq_len, d_model)
        x = self.pos_encoder(x)

        # Transformer encoder
        x = self.transformer_encoder(x)  # (batch, seq_len, d_model)

        # Use the last token as the sequence representation
        x = x[:, -1, :]  # (batch, d_model)
        x = self.layer_norm(x)

        output = self.fc(x)
        return output
