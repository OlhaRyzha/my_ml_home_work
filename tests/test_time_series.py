import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml_homework.time_series import evaluate_rmse, fit_return_loss


def test_evaluate_rmse_uses_eval_mode_and_original_units() -> None:
    model = nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(1.0)
        model.bias.zero_()
    model.train()

    result = evaluate_rmse(
        model,
        torch.tensor([[1.0], [2.0]]),
        torch.tensor([[2.0], [4.0]]),
    )

    assert np.isclose(result, np.sqrt(2.5))
    assert not model.training


def test_fit_return_loss_updates_weights_and_records_each_epoch() -> None:
    torch.manual_seed(42)
    inputs = torch.tensor([[1.0], [2.0], [3.0]])
    targets = 2 * inputs
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    original_weight = model.weight.detach().clone()

    losses = fit_return_loss(
        2,
        model,
        nn.functional.mse_loss,
        optimizer,
        loader,
        inputs,
        targets,
        inputs,
        targets,
    )

    assert len(losses) == 2
    assert all(np.isfinite(loss) for loss in losses)
    assert not torch.equal(model.weight, original_weight)
    assert model.training
