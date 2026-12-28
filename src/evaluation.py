import torch

def solution_cost(y: torch.Tensor, costs: torch.Tensor) -> torch.Tensor:
    """adapted from `path_cost` in TP_warcraft `warcraft_utils.py`
    - 1D vector reduction `sum(dim=-1)` instead of 2D grid `sum(dim=(-2, -1))`.
    """
    return (y * costs).sum(dim=-1)


def normalized_regret(y: torch.Tensor, costs: torch.Tensor, y_opt: torch.Tensor) -> torch.Tensor:
    """adapted from `normalized_regret` in TP_warcraft `warcraft_utils.py`
    - uses `best.abs().clamp(min=1e-8)` in the denominator to guard against zero/negative costs.
    """
    best = solution_cost(y_opt, costs)
    return (solution_cost(y, costs) - best) / best.abs().clamp(min=1e-8)


@torch.no_grad()
def evaluate(model: torch.nn.Module, data: tuple[torch.Tensor, torch.Tensor, torch.Tensor], solver_fn) -> float:
    """adapted from `evaluate` in TP_warcraft `part2_warcraft.py`
    - decoupled solver: takes `solver_fn` instead of hardcoded `shortest_path`.
    - renamed `images` to `features` and `paths` to `y_opt`.
    """
    features, costs, y_opt = data
    model.eval()
    y_pred = solver_fn(model(features))
    regret = normalized_regret(y_pred, costs, y_opt).mean().item()
    model.train()
    return regret
