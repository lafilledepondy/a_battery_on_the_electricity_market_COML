import pytest
import torch

from src.battery_LP import Battery_LP
from src.battery_solver import BatterySolver, solve_battery
from src.data_loader import LPmodelData
from src.evaluation import normalized_regret
from src.loss_functions import fenchel_young_loss, spo_plus_loss
from src.price_prediction_model import PricePredictionModel


def test_battery_solver_matches_battery_lp_1d():
    pi = [20.0, 50.0, 30.0]
    costs = -torch.tensor(pi)

    data = LPmodelData(T=3, S=1.0, R=1.0, s0=0.0, pi=pi)
    lp = Battery_LP(data, verbose=False)
    try:
        lp.solve_LPmodel()
        lp_sol = lp.get_solution_LPmodel()
        assert lp_sol is not None
        expected_y = torch.tensor(
            [lp_sol["discharging"][t] - lp_sol["charging"][t] for t in range(1, 4)],
            dtype=costs.dtype,
        )
        expected_profit = lp_sol["objective"]
    finally:
        lp.close_LPmodel()

    y = solve_battery(costs, S=1.0, R=1.0, s0=0.0)
    assert y.shape == (3,)
    assert torch.allclose(y, expected_y, atol=1e-5)
    assert float(-(costs * y).sum()) == pytest.approx(expected_profit, abs=1e-5)


def test_battery_solver_batched_2d():
    pi_batch = [
        [20.0, 50.0, 30.0],
        [30.0, 20.0, 10.0],
    ]
    costs = -torch.tensor(pi_batch)

    with BatterySolver(T=3, S=10.0, R=3.0, s0=0.0) as solver:
        y = solver(costs)

    assert y.shape == (2, 3)
    # Day 1: buy at 20 (u=3), sell at 50 (v=3) -> profit = 90 -> cost = -90
    assert float((costs[0] * y[0]).sum()) == pytest.approx(-90.0, abs=1e-5)
    # Day 2: decreasing prices with s0=0 -> no arbitrage -> cost = 0
    assert float((costs[1] * y[1]).sum()) == pytest.approx(0.0, abs=1e-5)


def test_battery_solver_invalid_shapes():
    with BatterySolver(T=3, S=10.0, R=2.0, s0=0.0) as solver:
        with pytest.raises(ValueError):
            solver(torch.zeros(2, 4))  # wrong T
        with pytest.raises(ValueError):
            solver(torch.zeros(2, 1, 3))  # 3D tensor


def test_price_prediction_model_shapes_and_grad():
    torch.manual_seed(0)
    x = torch.randn(4, 24, 5)

    mlp = PricePredictionModel(input_dim=5, hidden_dims=(16, 16))
    linear = PricePredictionModel(input_dim=5, hidden_dims=())

    out_mlp = mlp(x)
    out_linear = linear(x)
    assert out_mlp.shape == (4, 24)
    assert out_linear.shape == (4, 24)

    out_mlp.sum().backward()
    assert any(p.grad is not None for p in mlp.parameters())


def test_end_to_end_with_price_model_and_dfl_losses():
    torch.manual_seed(0)
    B, T, input_dim = 4, 6, 5
    x = torch.randn(B, T, input_dim)
    true_pi = 50.0 + 10.0 * torch.randn(B, T)
    costs = -true_pi

    model = PricePredictionModel(input_dim=input_dim, hidden_dims=(16, 16))
    linear_model = PricePredictionModel(input_dim=input_dim, hidden_dims=())

    pi_hat = model(x)
    assert pi_hat.shape == (B, T)
    assert linear_model(x).shape == (B, T)

    c_hat = -pi_hat
    with BatterySolver(T=T, S=10.0, R=2.0, s0=0.0) as solver:
        y_opt = solver(costs)

        # SPO+ backward
        spo_loss = spo_plus_loss(c_hat, costs, y_opt, solver)
        spo_loss.backward()
        assert any(p.grad is not None for p in model.parameters())

        # Fenchel-Young backward
        model.zero_grad()
        c_hat_fy = -model(x)
        fy_loss = fenchel_young_loss(c_hat_fy, y_opt, solver, epsilon=1.0, n_samples=5)
        fy_loss.backward()
        assert any(p.grad is not None for p in model.parameters())

        # Regret evaluation
        regret = normalized_regret(solver(c_hat.detach()), costs, y_opt)
        assert regret.shape == (B,)
        assert (regret >= -1e-6).all()
