"""Configuration management with dataclass-based type safety and YAML loading.

This module provides strongly-typed configuration objects that are loaded
from an external YAML file. All hyperparameters, paths, and decision
thresholds are centralized here.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal

import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DataConfig:
    """Configuration for data fetching and splitting."""

    ticker: str = "BTC-USD"
    start_date: str = "2020-01-01"
    end_date: str = "2025-12-31"
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    sequence_length: int = 60

    def __post_init__(self) -> None:
        """Validate split ratios sum to less than 1."""
        if self.train_ratio + self.val_ratio >= 1.0:
            raise ValueError(
                f"train_ratio ({self.train_ratio}) + val_ratio ({self.val_ratio}) "
                f"must be less than 1.0"
            )
        if self.sequence_length < 1:
            raise ValueError(
                f"sequence_length must be >= 1, got {self.sequence_length}"
            )


@dataclass(frozen=True)
class FeaturesConfig:
    """Configuration for feature engineering."""

    indicators: List[str] = field(
        default_factory=lambda: [
            "rsi", "macd", "macd_signal", "macd_hist", "sma_20", "ema_12"
        ]
    )
    target: Literal["log_return", "direction"] = "log_return"
    normalization: Literal["standard", "minmax"] = "standard"


@dataclass(frozen=True)
class LSTMConfig:
    """LSTM-specific hyperparameters."""

    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.3


@dataclass(frozen=True)
class TransformerConfig:
    """Transformer-specific hyperparameters."""

    d_model: int = 64
    nhead: int = 4
    num_encoder_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.1


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for model architecture selection."""

    architecture: Literal["lstm", "transformer"] = "lstm"
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyperparameters."""

    epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    early_stopping_patience: int = 10
    seed: int = 42


@dataclass(frozen=True)
class BacktestConfig:
    """Backtesting parameters."""

    initial_capital: float = 10_000.0
    transaction_cost_pct: float = 0.001
    threshold: float = 0.0
    enable_short: bool = False
    short_threshold: float = 0.0


@dataclass(frozen=True)
class LoggingConfig:
    """Logging configuration."""

    level: str = "INFO"
    log_dir: str = "logs"


@dataclass(frozen=True)
class Config:
    """Root configuration object aggregating all sub-configs.

    Use ``Config.from_yaml()`` to load from a YAML file.

    Example::

        config = Config.from_yaml("config.yaml")
        print(config.data.ticker)
    """

    data: DataConfig = field(default_factory=DataConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    backtesting: BacktestConfig = field(default_factory=BacktestConfig)
    logging_config: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            A fully initialised ``Config`` instance.

        Raises:
            FileNotFoundError: If the YAML file does not exist.
            yaml.YAMLError: If the file is not valid YAML.
        """
        yaml_path = Path(path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(yaml_path, "r", encoding="utf-8") as fh:
            raw: dict = yaml.safe_load(fh)

        logger.info("Loaded configuration from %s", path)

        return cls(
            data=DataConfig(**raw.get("data", {})),
            features=FeaturesConfig(**raw.get("features", {})),
            model=ModelConfig(
                architecture=raw.get("model", {}).get("architecture", "lstm"),
                lstm=LSTMConfig(**raw.get("model", {}).get("lstm", {})),
                transformer=TransformerConfig(
                    **raw.get("model", {}).get("transformer", {})
                ),
            ),
            training=TrainingConfig(**raw.get("training", {})),
            backtesting=BacktestConfig(**raw.get("backtesting", {})),
            logging_config=LoggingConfig(**raw.get("logging", {})),
        )


def setup_logging(config: LoggingConfig) -> None:
    """Configure the root logger based on the logging configuration.

    Creates the log directory if it does not exist and sets up both
    console and file handlers.

    Args:
        config: Logging configuration with level and directory.
    """
    log_dir = Path(config.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_level = getattr(logging, config.level.upper(), logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)

    # File handler
    file_handler = logging.FileHandler(
        log_dir / "trading_system.log", encoding="utf-8"
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    # Avoid duplicate handlers on repeated calls
    root_logger.handlers.clear()
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    logging.getLogger(__name__).info(
        "Logging initialised — level=%s, dir=%s", config.level, config.log_dir
    )
