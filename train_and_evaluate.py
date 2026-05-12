"""End-to-end pipeline: data → training → backtesting.

This script orchestrates the full trading system workflow:

1. Load configuration from YAML.
2. Fetch OHLCV data.
3. Process features (indicators, normalisation, splitting).
4. Create PyTorch DataLoaders.
5. Build and train the model (LSTM or Transformer).
6. Generate predictions on the test set.
7. Run the backtesting engine.
8. Report results.

Usage::

    python train_and_evaluate.py
    python train_and_evaluate.py --config path/to/config.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from src.config import Config, setup_logging
from src.data.dataset import create_dataloaders
from src.data.fetcher import DataFetcher
from src.data.processor import DataProcessor
from src.evaluation.backtester import BacktestEngine
from src.models.lstm import LSTMModel
from src.models.trainer import Trainer
from src.models.transformer import TransformerModel

logger = logging.getLogger(__name__)


def build_model(
    config: Config,
    input_size: int,
    output_mode: str,
):
    """Instantiate the model based on configuration.

    Args:
        config: Full system configuration.
        input_size: Number of input features.
        output_mode: ``"regression"`` or ``"classification"``.

    Returns:
        A PyTorch ``nn.Module`` (LSTM or Transformer).

    Raises:
        ValueError: If the architecture name is not recognised.
    """
    arch = config.model.architecture

    if arch == "lstm":
        model = LSTMModel(
            input_size=input_size,
            hidden_size=config.model.lstm.hidden_size,
            num_layers=config.model.lstm.num_layers,
            dropout=config.model.lstm.dropout,
            output_mode=output_mode,
        )
    elif arch == "transformer":
        model = TransformerModel(
            input_size=input_size,
            d_model=config.model.transformer.d_model,
            nhead=config.model.transformer.nhead,
            num_encoder_layers=config.model.transformer.num_encoder_layers,
            dim_feedforward=config.model.transformer.dim_feedforward,
            dropout=config.model.transformer.dropout,
            output_mode=output_mode,
        )
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    logger.info("Built model: %s", arch.upper())
    return model


def run_pipeline(config_path: str) -> None:
    """Execute the full training and evaluation pipeline.

    Args:
        config_path: Path to the YAML configuration file.
    """
    # ── 1. Configuration ──────────────────────────────────────────────
    config = Config.from_yaml(config_path)
    setup_logging(config.logging_config)

    logger.info("=" * 60)
    logger.info("  TRADING SYSTEM PIPELINE — START")
    logger.info("=" * 60)

    # ── 2. Seed for reproducibility ───────────────────────────────────
    Trainer.set_seed(config.training.seed)

    # ── 3. Fetch data ─────────────────────────────────────────────────
    fetcher = DataFetcher(
        ticker=config.data.ticker,
        start_date=config.data.start_date,
        end_date=config.data.end_date,
    )
    raw_df = fetcher.fetch()

    # ── 4. Process data ───────────────────────────────────────────────
    processor = DataProcessor(
        indicators=config.features.indicators,
        target=config.features.target,
        normalization=config.features.normalization,
        train_ratio=config.data.train_ratio,
        val_ratio=config.data.val_ratio,
    )
    processed = processor.process(raw_df)

    # Determine output mode
    output_mode = (
        "regression" if config.features.target == "log_return" else "classification"
    )
    logger.info("Output mode: %s (target=%s)", output_mode, config.features.target)

    # ── 5. Create DataLoaders ─────────────────────────────────────────
    train_loader, val_loader, test_loader = create_dataloaders(
        train_df=processed.train,
        val_df=processed.val,
        test_df=processed.test,
        feature_columns=processed.feature_columns,
        target_column=processed.target_column,
        sequence_length=config.data.sequence_length,
        batch_size=config.training.batch_size,
    )

    # ── 6. Build model ────────────────────────────────────────────────
    input_size = len(processed.feature_columns)
    model = build_model(config, input_size, output_mode)

    # ── 7. Train ──────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        output_mode=output_mode,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        patience=config.training.early_stopping_patience,
    )

    logger.info("Starting training — %d epochs max", config.training.epochs)
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=config.training.epochs,
    )

    logger.info(
        "Training complete — final train_loss=%.6f, final val_loss=%.6f",
        history["train_losses"][-1],
        history["val_losses"][-1],
    )

    # ── 8. Predict on test set ────────────────────────────────────────
    predictions = trainer.predict(test_loader)
    actuals = trainer.get_targets(test_loader)

    logger.info(
        "Predictions generated — %d samples, pred range: [%.6f, %.6f]",
        len(predictions),
        predictions.min(),
        predictions.max(),
    )

    # ── 9. Backtest ───────────────────────────────────────────────────
    # Extract actual prices for the test period (aligned with predictions)
    test_prices = processed.raw_test["Close"].values
    # Align prices with predictions (offset by sequence_length)
    seq_len = config.data.sequence_length
    aligned_prices = test_prices[seq_len: seq_len + len(predictions)]

    engine = BacktestEngine(
        initial_capital=config.backtesting.initial_capital,
        transaction_cost_pct=config.backtesting.transaction_cost_pct,
        threshold=config.backtesting.threshold,
        enable_short=config.backtesting.enable_short,
        short_threshold=config.backtesting.short_threshold,
    )

    result = engine.run(
        predictions=predictions,
        actual_returns=actuals,
        actual_prices=aligned_prices,
        output_mode=output_mode,
    )

    # ── 10. Report ────────────────────────────────────────────────────
    print(result.summary())
    logger.info("Pipeline complete")


def main() -> None:
    """CLI entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Trading System — Train and Evaluate Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml)",
    )
    args = parser.parse_args()

    try:
        run_pipeline(args.config)
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        sys.exit(1)
    except Exception:
        logger.exception("Pipeline failed with an unhandled exception")
        sys.exit(1)


if __name__ == "__main__":
    main()
