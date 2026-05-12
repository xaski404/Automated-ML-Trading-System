"""Evaluation layer — backtesting engine and financial metrics."""

from src.evaluation.backtester import BacktestEngine, BacktestResult
from src.evaluation.metrics import (
    total_return,
    max_drawdown,
    sharpe_ratio,
    directional_accuracy,
)

__all__ = [
    "BacktestEngine",
    "BacktestResult",
    "total_return",
    "max_drawdown",
    "sharpe_ratio",
    "directional_accuracy",
]
