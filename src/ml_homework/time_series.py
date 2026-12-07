"""Training and evaluation helpers for neural time-series forecasts."""

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader


def evaluate_rmse(model: nn.Module, inputs: Tensor, targets: Tensor) -> float:
    """Evaluate a fitted model in the target's original units."""
    model.eval()
    with torch.no_grad():
        predictions = model(inputs)
        return torch.sqrt(torch.mean((predictions - targets) ** 2)).item()


def fit_return_loss(
    num_epochs: int,
    model: nn.Module,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    optimizer: Optimizer,
    train_loader: DataLoader[tuple[Tensor, ...]],
    train_inputs: Tensor,
    train_targets: Tensor,
    validation_inputs: Tensor,
    validation_targets: Tensor,
) -> list[float]:
    """Train a model and report train/validation RMSE every 100 epochs."""
    losses: list[float] = []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        sample_count = 0

        for batch_inputs, batch_targets in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_inputs)
            loss = loss_fn(predictions, batch_targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_inputs.size(0)
            sample_count += batch_inputs.size(0)

        losses.append(total_loss / sample_count)

        if epoch % 100 == 0:
            train_rmse = evaluate_rmse(model, train_inputs, train_targets)
            validation_rmse = evaluate_rmse(
                model, validation_inputs, validation_targets
            )
            print(
                f"Epoch {epoch}: train RMSE {train_rmse:.4f}, "
                f"test RMSE {validation_rmse:.4f}"
            )

    return losses
