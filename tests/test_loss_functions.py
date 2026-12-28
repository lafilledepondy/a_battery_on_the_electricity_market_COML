import torch
import pytest

from src.loss_functions import spo_plus_loss, fenchel_young_loss


def dummy_solver(costs: torch.Tensor) -> torch.Tensor:
    """Simple argmin one-hot solver along the last dimension."""
    idx = costs.argmin(dim=-1)
    y = torch.zeros_like(costs)
    y.scatter_(-1, idx.unsqueeze(-1), 1.0)
    return y


def test_spo_plus_loss_zero_when_c_hat_equals_costs():
    costs = torch.tensor([[1.0, 3.0, 2.0], [4.0, 1.0, 5.0]])
    y_opt = dummy_solver(costs)
    c_hat = costs.clone().requires_grad_(True)

    loss = spo_plus_loss(c_hat, costs, y_opt, dummy_solver)
    assert loss.ndim == 0
    assert torch.allclose(loss, torch.tensor(0.0))


def test_spo_plus_loss_nonnegative_and_backward():
    costs = torch.tensor([[1.0, 4.0, 2.0], [3.0, 1.0, 5.0]])
    y_opt = dummy_solver(costs)
    c_hat = torch.tensor([[3.0, 1.0, 2.0], [1.0, 4.0, 2.0]], requires_grad=True)

    loss = spo_plus_loss(c_hat, costs, y_opt, dummy_solver)
    assert loss.item() > 0.0

    loss.backward()
    assert c_hat.grad is not None
    assert c_hat.grad.shape == c_hat.shape
    assert torch.isfinite(c_hat.grad).all()
    assert not torch.allclose(c_hat.grad, torch.zeros_like(c_hat.grad))


def test_fenchel_young_loss_zero_at_zero_epsilon_when_optimal():
    costs = torch.tensor([[1.0, 4.0, 2.0], [5.0, 1.0, 3.0]])
    y_opt = dummy_solver(costs)
    c_hat = costs.clone().requires_grad_(True)

    loss = fenchel_young_loss(c_hat, y_opt, dummy_solver, epsilon=0.0, n_samples=5)
    assert loss.ndim == 0
    assert torch.allclose(loss, torch.tensor(0.0))


def test_fenchel_young_loss_nonnegative_and_backward():
    torch.manual_seed(42)
    costs = torch.tensor([[1.0, 5.0, 2.0], [4.0, 1.0, 3.0]])
    y_opt = dummy_solver(costs)
    c_hat = torch.tensor([[4.0, 1.0, 2.0], [1.0, 4.0, 2.0]], requires_grad=True)

    loss = fenchel_young_loss(c_hat, y_opt, dummy_solver, epsilon=0.5, n_samples=10)
    assert loss.ndim == 0
    assert loss.item() >= 0.0

    loss.backward()
    assert c_hat.grad is not None
    assert c_hat.grad.shape == c_hat.shape
    assert torch.isfinite(c_hat.grad).all()
    assert not torch.allclose(c_hat.grad, torch.zeros_like(c_hat.grad))
