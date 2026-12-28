import torch
import torch.nn as nn
import pytest

from src.evaluation import solution_cost, normalized_regret, evaluate


def dummy_solver(costs: torch.Tensor) -> torch.Tensor:
    """Simple argmin one-hot solver along the last dimension."""
    idx = costs.argmin(dim=-1)
    y = torch.zeros_like(costs)
    y.scatter_(-1, idx.unsqueeze(-1), 1.0)
    return y


def test_solution_cost_1d_and_batched():
    y = torch.tensor([[1.0, 0.0, 2.0], [0.0, 3.0, -1.0]])
    costs = torch.tensor([[2.0, 5.0, 3.0], [1.0, 4.0, 2.0]])
    out = solution_cost(y, costs)
    expected = torch.tensor([8.0, 10.0])
    assert out.shape == (2,)
    assert torch.allclose(out, expected)


def test_normalized_regret_zero_when_optimal():
    costs = torch.tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    y_opt = dummy_solver(costs)
    regret = normalized_regret(y_opt, costs, y_opt)
    assert torch.allclose(regret, torch.zeros(2))


def test_normalized_regret_positive_suboptimal():
    costs = torch.tensor([[2.0, 5.0, 3.0]])
    y_opt = torch.tensor([[1.0, 0.0, 0.0]])  # best cost = 2.0
    y_sub = torch.tensor([[0.0, 1.0, 0.0]])  # cost = 5.0
    regret = normalized_regret(y_sub, costs, y_opt)
    # (5 - 2) / |2| = 1.5
    assert torch.allclose(regret, torch.tensor([1.5]))


def test_normalized_regret_zero_and_negative_best_cost():
    # Zero best cost: denominator clamped to 1e-8
    costs_zero = torch.tensor([[0.0, 1.0]])
    y_opt_zero = torch.tensor([[1.0, 0.0]])
    y_sub_zero = torch.tensor([[0.0, 1.0]])
    regret_zero = normalized_regret(y_sub_zero, costs_zero, y_opt_zero)
    assert torch.isfinite(regret_zero).all()
    assert regret_zero.item() == pytest.approx(1.0 / 1e-8)

    # Negative best cost (e.g. electricity prices / battery profit): uses abs(best)
    costs_neg = torch.tensor([[-4.0, -1.0]])
    y_opt_neg = torch.tensor([[1.0, 0.0]])  # best = -4.0
    y_sub_neg = torch.tensor([[0.0, 1.0]])  # cost = -1.0
    regret_neg = normalized_regret(y_sub_neg, costs_neg, y_opt_neg)
    # (-1 - (-4)) / |-4| = 3 / 4 = 0.75
    assert torch.allclose(regret_neg, torch.tensor([0.75]))


def test_evaluate_returns_float_and_restores_train_mode():
    torch.manual_seed(0)
    model = nn.Linear(4, 3)
    model.train()

    features = torch.randn(5, 4)
    costs = torch.tensor([
        [1.0, 2.0, 3.0],
        [3.0, 1.0, 2.0],
        [2.0, 3.0, 1.0],
        [1.0, 5.0, 2.0],
        [4.0, 2.0, 1.0],
    ])
    y_opt = dummy_solver(costs)

    regret = evaluate(model, (features, costs, y_opt), dummy_solver)
    assert isinstance(regret, float)
    assert regret >= 0.0
    assert model.training is True


def test_evaluate_perfect_model_zero_regret():
    # Identity-like model that outputs exact costs
    model = nn.Identity()
    features = torch.tensor([[1.0, 4.0, 2.0], [5.0, 1.0, 3.0]])
    costs = features.clone()
    y_opt = dummy_solver(costs)

    regret = evaluate(model, (features, costs, y_opt), dummy_solver)
    assert regret == pytest.approx(0.0)
