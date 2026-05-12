"""Backtesting engine — simulates trading on historical test data.

Replays model predictions day-by-day, managing LONG, SHORT and CASH
positions, transaction costs, and equity tracking. Compares strategy
performance against a Buy & Hold benchmark.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Literal

import numpy as np

from src.evaluation.metrics import (
    directional_accuracy,
    max_drawdown,
    sharpe_ratio,
    total_return,
)

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Container for backtesting results.

    Attributes:
        total_return_pct: Strategy total return as a percentage.
        max_drawdown_pct: Maximum drawdown as a percentage.
        sharpe: Annualised Sharpe ratio.
        directional_acc: Directional accuracy (hit rate).
        n_trades: Total number of position changes.
        n_long: Number of LONG positions taken.
        n_short: Number of SHORT positions taken.
        n_cash: Number of days in CASH.
        equity_curve: Array of daily portfolio values.
        bnh_total_return_pct: Buy & Hold total return as a percentage.
        bnh_sharpe: Buy & Hold annualised Sharpe ratio.
    """

    total_return_pct: float
    max_drawdown_pct: float
    sharpe: float
    directional_acc: float
    n_trades: int
    n_long: int
    n_short: int
    n_cash: int
    equity_curve: np.ndarray
    bnh_total_return_pct: float
    bnh_sharpe: float

    def summary(self) -> str:
        """Generate a human-readable summary of backtest results.

        Returns:
            Multi-line formatted string.
        """
        sep = "=" * 55
        return (
            f"\n{sep}\n"
            f"           BACKTEST RESULTS\n"
            f"{sep}\n"
            f"  Strategy Total Return:    {self.total_return_pct:>+10.2f}%\n"
            f"  Max Drawdown:             {self.max_drawdown_pct:>10.2f}%\n"
            f"  Sharpe Ratio:             {self.sharpe:>10.4f}\n"
            f"  Directional Accuracy:     {self.directional_acc:>10.2f}%\n"
            f"{'-' * 55}\n"
            f"  Positions — LONG:         {self.n_long:>10d}\n"
            f"  Positions — SHORT:        {self.n_short:>10d}\n"
            f"  Positions — CASH:         {self.n_cash:>10d}\n"
            f"  Total Trades:             {self.n_trades:>10d}\n"
            f"{'-' * 55}\n"
            f"  Buy & Hold Return:        {self.bnh_total_return_pct:>+10.2f}%\n"
            f"  Buy & Hold Sharpe:        {self.bnh_sharpe:>10.4f}\n"
            f"{sep}\n"
        )


class BacktestEngine:
    """Simulates trading decisions on test data and computes performance.

    Strategy logic (regression mode):
    - ``predicted > threshold`` → go **LONG** (profit from price increase).
    - ``predicted < short_threshold`` → go **SHORT** (profit from price decrease).
    - Otherwise → stay in **CASH** (no market exposure).

    Strategy logic (classification mode):
    - ``predicted == 1`` → go **LONG**.
    - Otherwise → go to **CASH** (no short in classification mode).

    Transaction costs are applied whenever the position changes.

    Args:
        initial_capital: Starting portfolio value.
        transaction_cost_pct: Proportional transaction cost (e.g. 0.001 = 0.1%).
        threshold: Decision threshold for LONG entries.
        enable_short: Whether to allow short positions.
        short_threshold: Decision threshold for SHORT entries (should be negative).

    Example::

        engine = BacktestEngine(
            initial_capital=10_000,
            transaction_cost_pct=0.001,
            threshold=0.002,
            enable_short=True,
            short_threshold=-0.002,
        )
        result = engine.run(predictions, actual_returns, prices, "regression")
        print(result.summary())
    """

    def __init__(
        self,
        initial_capital: float = 10_000.0,
        transaction_cost_pct: float = 0.001,
        threshold: float = 0.0,
        enable_short: bool = False,
        short_threshold: float = 0.0,
    ) -> None:
        self.initial_capital = initial_capital
        self.transaction_cost_pct = transaction_cost_pct
        self.threshold = threshold
        self.enable_short = enable_short
        self.short_threshold = short_threshold

    def run(
        self,
        predictions: np.ndarray,
        actual_returns: np.ndarray,
        actual_prices: np.ndarray,
        output_mode: Literal["regression", "classification"] = "regression",
    ) -> BacktestResult:
        """Execute the backtest simulation.

        Args:
            predictions: Model predictions (log returns or class labels).
            actual_returns: Actual log returns for the test period.
            actual_prices: Actual close prices for the test period.
            output_mode: How to interpret predictions.

        Returns:
            ``BacktestResult`` with all computed metrics.
        """
        n = len(predictions)
        logger.info("Running backtest on %d data points", n)

        # Generate signals: 1 = LONG, 0 = CASH, -1 = SHORT
        signals = self._generate_signals(predictions, output_mode)

        n_long = int(np.sum(signals == 1))
        n_short = int(np.sum(signals == -1))
        n_cash = int(np.sum(signals == 0))

        logger.info(
            "Signals — LONG: %d (%.1f%%), SHORT: %d (%.1f%%), CASH: %d (%.1f%%)",
            n_long, n_long / n * 100,
            n_short, n_short / n * 100,
            n_cash, n_cash / n * 100,
        )

        # Simulate equity
        equity_curve = self._simulate(signals, actual_returns)

        # Daily strategy returns
        strategy_returns = np.diff(equity_curve) / np.where(
            equity_curve[:-1] != 0, equity_curve[:-1], 1.0
        )
        strategy_returns = np.nan_to_num(strategy_returns, 0.0)

        # Buy & Hold benchmark
        bnh_equity = self._buy_and_hold(actual_prices)
        bnh_returns = np.diff(bnh_equity) / bnh_equity[:-1]
        bnh_returns = np.nan_to_num(bnh_returns, 0.0)

        # Count trades (position changes)
        n_trades = int(np.sum(np.diff(signals) != 0))

        # Compute metrics
        result = BacktestResult(
            total_return_pct=total_return(equity_curve) * 100,
            max_drawdown_pct=max_drawdown(equity_curve) * 100,
            sharpe=sharpe_ratio(strategy_returns),
            directional_acc=directional_accuracy(predictions, actual_returns) * 100,
            n_trades=n_trades,
            n_long=n_long,
            n_short=n_short,
            n_cash=n_cash,
            equity_curve=equity_curve,
            bnh_total_return_pct=total_return(bnh_equity) * 100,
            bnh_sharpe=sharpe_ratio(bnh_returns),
        )

        logger.info(
            "Backtest complete — return=%.2f%%, trades=%d, sharpe=%.4f",
            result.total_return_pct,
            n_trades,
            result.sharpe,
        )
        return result

    # ------------------------------------------------------------------
    # Signal generation
    # ------------------------------------------------------------------

    def _generate_signals(
        self,
        predictions: np.ndarray,
        output_mode: str,
    ) -> np.ndarray:
        """Convert model predictions into trading signals.

        Args:
            predictions: Raw model predictions.
            output_mode: ``"regression"`` or ``"classification"``.

        Returns:
            Array of signals: 1 (LONG), 0 (CASH), -1 (SHORT).
        """
        if output_mode == "classification":
            # Classification: 1 = LONG, 0 = CASH (no short)
            return predictions.astype(int)

        # Regression: three-zone system
        signals = np.zeros(len(predictions), dtype=int)
        signals[predictions > self.threshold] = 1  # LONG

        if self.enable_short:
            signals[predictions < self.short_threshold] = -1  # SHORT

        return signals

    # ------------------------------------------------------------------
    # Private simulation methods
    # ------------------------------------------------------------------

    def _simulate(
        self, signals: np.ndarray, actual_returns: np.ndarray
    ) -> np.ndarray:
        """Simulate portfolio equity from signals and actual returns.

        Supports LONG (1), SHORT (-1), and CASH (0) positions.

        Args:
            signals: Position array (1=LONG, 0=CASH, -1=SHORT).
            actual_returns: Actual log returns.

        Returns:
            Array of portfolio equity values.
        """
        n = len(signals)
        equity = np.zeros(n + 1)
        equity[0] = self.initial_capital

        prev_signal = 0  # Start in cash

        for i in range(n):
            # Apply transaction cost on position change
            cost_multiplier = 1.0
            if signals[i] != prev_signal:
                cost_multiplier = 1.0 - self.transaction_cost_pct

            daily_return = np.exp(actual_returns[i]) - 1.0

            if signals[i] == 1:
                # LONG: profit from price increase
                equity[i + 1] = equity[i] * (1.0 + daily_return) * cost_multiplier
            elif signals[i] == -1:
                # SHORT: profit from price decrease
                equity[i + 1] = equity[i] * (1.0 - daily_return) * cost_multiplier
            else:
                # CASH: no market exposure, just pay cost if switching
                equity[i + 1] = equity[i] * cost_multiplier

            prev_signal = signals[i]

        return equity

    def _buy_and_hold(self, prices: np.ndarray) -> np.ndarray:
        """Compute Buy & Hold equity curve.

        Args:
            prices: Array of close prices.

        Returns:
            Array of portfolio values under Buy & Hold strategy.
        """
        if len(prices) < 2:
            return np.array([self.initial_capital])

        returns = prices / prices[0]
        return self.initial_capital * returns
