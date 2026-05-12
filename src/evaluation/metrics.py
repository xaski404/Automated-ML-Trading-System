"""Financial performance metrics.

Pure functions computing key risk and return metrics used by the
backtesting engine and for model evaluation.
"""

import logging
from typing import Union

import numpy as np

logger = logging.getLogger(__name__)


def total_return(equity_curve: np.ndarray) -> float:
    """Compute total return from an equity curve.

    Args:
        equity_curve: Array of portfolio values over time.

    Returns:
        Total return as a decimal (e.g. 0.25 = 25% gain).

    Raises:
        ValueError: If the equity curve is empty or initial value is zero.
    """
    if len(equity_curve) == 0:
        raise ValueError("Equity curve is empty")

    initial = equity_curve[0]
    if initial == 0:
        raise ValueError("Initial equity cannot be zero")

    ret = (equity_curve[-1] / initial) - 1.0
    logger.debug("Total return: %.4f (%.2f%%)", ret, ret * 100)
    return float(ret)


def max_drawdown(equity_curve: np.ndarray) -> float:
    """Compute maximum drawdown from an equity curve.

    Maximum drawdown is the largest peak-to-trough decline expressed
    as a positive decimal (e.g. 0.30 = 30% max drawdown).

    Args:
        equity_curve: Array of portfolio values over time.

    Returns:
        Maximum drawdown as a positive decimal.
    """
    if len(equity_curve) < 2:
        return 0.0

    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = (running_max - equity_curve) / np.where(
        running_max > 0, running_max, 1.0
    )
    mdd = float(np.max(drawdowns))
    logger.debug("Max drawdown: %.4f (%.2f%%)", mdd, mdd * 100)
    return mdd


def sharpe_ratio(
    daily_returns: np.ndarray,
    risk_free_rate: float = 0.0,
    trading_days: int = 365,
) -> float:
    """Compute annualised Sharpe ratio.

    Uses 365 trading days by default (crypto markets trade 24/7).

    Args:
        daily_returns: Array of daily percentage returns.
        risk_free_rate: Annual risk-free rate (default: 0).
        trading_days: Number of trading days per year.

    Returns:
        Annualised Sharpe ratio. Returns 0 if standard deviation is zero.
    """
    if len(daily_returns) < 2:
        return 0.0

    daily_rf = risk_free_rate / trading_days
    excess_returns = daily_returns - daily_rf

    std = float(np.std(excess_returns, ddof=1))
    if std == 0:
        logger.warning("Zero standard deviation — Sharpe ratio undefined")
        return 0.0

    sr = float(np.mean(excess_returns) / std * np.sqrt(trading_days))
    logger.debug("Sharpe ratio: %.4f", sr)
    return sr


def directional_accuracy(
    predictions: np.ndarray, actuals: np.ndarray
) -> float:
    """Compute directional accuracy (hit rate).

    For regression: compares sign of predicted vs actual values.
    For classification: compares predicted class vs actual class.

    Args:
        predictions: Model predictions array.
        actuals: Ground-truth values array.

    Returns:
        Directional accuracy as a decimal (0.0 — 1.0).
    """
    if len(predictions) == 0:
        return 0.0

    pred_direction = np.sign(predictions)
    actual_direction = np.sign(actuals)

    correct = np.sum(pred_direction == actual_direction)
    accuracy = float(correct / len(predictions))

    logger.debug(
        "Directional accuracy: %.4f (%d/%d)",
        accuracy,
        correct,
        len(predictions),
    )
    return accuracy
