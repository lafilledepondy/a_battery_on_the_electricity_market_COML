import torch

def spo_plus_loss(c_hat: torch.Tensor, costs: torch.Tensor, y_opt: torch.Tensor, solver_fn) -> torch.Tensor:
    """adapted from TP_warcraft `part2_warcraft.py`
    - 1D vector reduction `sum(dim=-1)` instead of 2D grid `sum(dim=(1, 2))`.
    - decoupled solver: takes `solver_fn` instead of hardcoded `shortest_path`.
    - renamed `paths` to `y_opt`.
    """
    y_hat = solver_fn(2 * c_hat - costs)

    loss = (
        -((2 * c_hat - costs) * y_hat).sum(dim=-1)
        + (2 * c_hat * y_opt).sum(dim=-1)
        - (costs * y_opt).sum(dim=-1)
    )
    return loss.mean()


def fenchel_young_loss(
    c_hat: torch.Tensor,
    y_opt: torch.Tensor,
    solver_fn,
    epsilon: float = 1.0,
    n_samples: int = 20,
) -> torch.Tensor:
    """adapted from TP_warcraft `part2_warcraft.py`
    - 1D vector shape `c_hat[None, :, :]` and `sum(dim=-1)` instead of 2D grid.
    - decoupled solver: takes `solver_fn` instead of hardcoded `shortest_path`.
    - renamed `paths` to `y_opt`.
    - added `device=c_hat.device, dtype=c_hat.dtype` to `torch.randn`.
    """
    B = c_hat.shape[0]
    Z = torch.randn(n_samples, *c_hat.shape, device=c_hat.device, dtype=c_hat.dtype)
    perturbed_costs = c_hat[None, :, :] + epsilon * Z
    perturbed_costs_flat = perturbed_costs.reshape(-1, *c_hat.shape[1:])
    perturbed_sols = solver_fn(perturbed_costs_flat)
    perturbed_sols = perturbed_sols.reshape(n_samples, B, *perturbed_sols.shape[1:])
    expected_min = (perturbed_costs * perturbed_sols).sum(dim=-1).mean(dim=0)
    loss = (c_hat * y_opt).sum(dim=-1) - expected_min
    return loss.mean()
