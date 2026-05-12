"""Training loop with early stopping, device management and model checkpointing.

Provides a ``Trainer`` class that handles the full train/validate cycle,
including reproducible seeding, loss function selection, and saving the
best-performing model weights.
"""

import logging
import random
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Monitor validation loss and stop training when it stagnates.

    Args:
        patience: Number of epochs to wait for improvement.
        min_delta: Minimum decrease in loss to count as an improvement.

    Attributes:
        best_loss: Best validation loss observed so far.
        counter: Number of epochs without improvement.
        should_stop: Whether training should be stopped.
    """

    def __init__(self, patience: int = 10, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, val_loss: float) -> bool:
        """Update state with the latest validation loss.

        Args:
            val_loss: Validation loss from the current epoch.

        Returns:
            ``True`` if training should stop.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info(
                    "Early stopping triggered — no improvement for %d epochs",
                    self.patience,
                )
        return self.should_stop


class Trainer:
    """Manages the training lifecycle for a PyTorch trading model.

    Handles device selection, loss function, optimiser, training loop,
    validation, early stopping, and model checkpointing.

    Args:
        model: The PyTorch model to train.
        output_mode: ``"regression"`` or ``"classification"`` — determines
            the loss function.
        learning_rate: Learning rate for the Adam optimiser.
        weight_decay: L2 regularisation coefficient.
        patience: Early stopping patience in epochs.
        checkpoint_dir: Directory where the best model is saved.

    Example::

        trainer = Trainer(model, output_mode="regression", learning_rate=1e-3)
        trainer.fit(train_loader, val_loader, epochs=100)
        predictions = trainer.predict(test_loader)
    """

    def __init__(
        self,
        model: nn.Module,
        output_mode: Literal["regression", "classification"] = "regression",
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        patience: int = 10,
        checkpoint_dir: str = "checkpoints",
    ) -> None:
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.output_mode = output_mode

        if output_mode == "regression":
            self.criterion = nn.MSELoss()
        else:
            self.criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        self.early_stopping = EarlyStopping(patience=patience)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Trainer initialised — device=%s, loss=%s, lr=%.1e",
            self.device,
            self.criterion.__class__.__name__,
            learning_rate,
        )

    @staticmethod
    def set_seed(seed: int) -> None:
        """Set random seeds for full reproducibility.

        Args:
            seed: Integer seed value.
        """
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        logger.info("Random seed set to %d", seed)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
    ) -> dict:
        """Run the full training loop with validation and early stopping.

        Args:
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
            epochs: Maximum number of epochs.

        Returns:
            Dictionary with ``train_losses`` and ``val_losses`` per epoch.
        """
        history = {"train_losses": [], "val_losses": []}

        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch(train_loader)
            val_loss = self._validate_epoch(val_loader)

            history["train_losses"].append(train_loss)
            history["val_losses"].append(val_loss)

            logger.info(
                "Epoch %3d/%d — train_loss: %.6f, val_loss: %.6f",
                epoch,
                epochs,
                train_loss,
                val_loss,
            )

            # Checkpoint best model
            if val_loss <= self.early_stopping.best_loss:
                self._save_checkpoint(epoch, val_loss)

            if self.early_stopping.step(val_loss):
                logger.info("Stopping at epoch %d", epoch)
                break

        # Load best checkpoint
        self._load_best_checkpoint()
        return history

    def predict(self, data_loader: DataLoader) -> np.ndarray:
        """Generate predictions on the given DataLoader.

        Args:
            data_loader: DataLoader to generate predictions for.

        Returns:
            NumPy array of predictions. For regression, shape ``(N,)``.
            For classification, shape ``(N,)`` with class labels.
        """
        self.model.eval()
        all_predictions = []

        with torch.no_grad():
            for x_batch, _ in data_loader:
                x_batch = x_batch.to(self.device)
                outputs = self.model(x_batch)

                if self.output_mode == "regression":
                    preds = outputs.squeeze(-1).cpu().numpy()
                else:
                    preds = torch.argmax(outputs, dim=1).cpu().numpy()

                all_predictions.append(preds)

        return np.concatenate(all_predictions, axis=0)

    def get_targets(self, data_loader: DataLoader) -> np.ndarray:
        """Extract ground-truth targets from a DataLoader.

        Args:
            data_loader: DataLoader to extract targets from.

        Returns:
            NumPy array of target values, shape ``(N,)``.
        """
        all_targets = []
        for _, y_batch in data_loader:
            all_targets.append(y_batch.numpy())
        return np.concatenate(all_targets, axis=0)

    # ------------------------------------------------------------------
    # Private methods
    # ------------------------------------------------------------------

    def _train_epoch(self, loader: DataLoader) -> float:
        """Run one training epoch.

        Args:
            loader: Training DataLoader.

        Returns:
            Average training loss for the epoch.
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for x_batch, y_batch in loader:
            x_batch = x_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(x_batch)

            if self.output_mode == "regression":
                loss = self.criterion(outputs.squeeze(-1), y_batch)
            else:
                loss = self.criterion(outputs, y_batch.long())

            loss.backward()
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def _validate_epoch(self, loader: DataLoader) -> float:
        """Run one validation epoch.

        Args:
            loader: Validation DataLoader.

        Returns:
            Average validation loss for the epoch.
        """
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                outputs = self.model(x_batch)

                if self.output_mode == "regression":
                    loss = self.criterion(outputs.squeeze(-1), y_batch)
                else:
                    loss = self.criterion(outputs, y_batch.long())

                total_loss += loss.item()
                n_batches += 1

        return total_loss / max(n_batches, 1)

    def _save_checkpoint(self, epoch: int, val_loss: float) -> None:
        """Save model weights as a checkpoint.

        Args:
            epoch: Current epoch number.
            val_loss: Validation loss at this checkpoint.
        """
        path = self.checkpoint_dir / "best_model.pt"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_loss": val_loss,
            },
            path,
        )
        logger.debug("Checkpoint saved — epoch=%d, val_loss=%.6f", epoch, val_loss)

    def _load_best_checkpoint(self) -> None:
        """Load the best model checkpoint from disk."""
        path = self.checkpoint_dir / "best_model.pt"
        if path.exists():
            checkpoint = torch.load(path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            logger.info(
                "Loaded best checkpoint — epoch=%d, val_loss=%.6f",
                checkpoint["epoch"],
                checkpoint["val_loss"],
            )
        else:
            logger.warning("No checkpoint found at %s", path)
