import torch
from gurobipy import GRB

from src.battery_LP import Battery_LP
from src.data_loader import LPmodelData


class BatterySolver:
    """batched LP solver wrapper around `Battery_LP` for DFL training and evaluation

    Reuses a single Gurobi model and updates only the objective coefficients for each
    instance in a batch. Uses the minimization convention of `loss_functions.py` and
    `evaluation.py`: given `costs` (= -pi), it solves:
        min_{y} costs^T y   <=>   max_{u, v} (-costs)^T (v - u)
    and returns net discharge `y = v - u` of shape `(T,)` or `(B, T)`

    !!!!! SPO+ uses min c^T y
    """

    def __init__(self, T: int, S: float, R: float, s0: float) -> None:
        """creates a dummy LP model"""
        self.T = T
        self.S = S
        self.R = R
        self.s0 = s0

        dummy_data = LPmodelData(T=T, S=S, R=R, s0=s0, pi=[0.0] * T)
        self._battery = Battery_LP(dummy_data, verbose=False)
        self._battery.build_LPmodel()

    def _solve_single(self, cost_vec: torch.Tensor) -> list[float]:
        """solves for one instance and returns the optimal net discharge v-u"""
        assert self._battery.model is not None

        cost_list = cost_vec.detach().cpu().tolist()
        for t in range(1, self.T + 1):
            price = -float(cost_list[t - 1])
            self._battery.v[t].Obj = price
            self._battery.u[t].Obj = -price

        self._battery.model.optimize()
        if self._battery.model.Status != GRB.OPTIMAL:
            raise RuntimeError(f"Battery LP failed with Gurobi status {self._battery.model.Status}.")

        return [self._battery.v[t].X - self._battery.u[t].X for t in range(1, self.T + 1)]

    @torch.no_grad()
    def solve(self, costs: torch.Tensor) -> torch.Tensor:
        if costs.ndim not in (1, 2):
            raise ValueError(f"Expected 1D or 2D tensor for costs, got shape {tuple(costs.shape)}.")
        if costs.shape[-1] != self.T:
            raise ValueError(f"Expected last dimension T={self.T}, got {costs.shape[-1]}.")

        is_single = costs.ndim == 1
        costs_2d = costs.unsqueeze(0) if is_single else costs

        solutions = [self._solve_single(costs_2d[i]) for i in range(costs_2d.shape[0])]
        y = torch.tensor(solutions, dtype=costs.dtype, device=costs.device)
        return y.squeeze(0) if is_single else y

    def __call__(self, costs: torch.Tensor) -> torch.Tensor: # shotcut for `solve()`
        return self.solve(costs)

    def close(self) -> None:
        self._battery.close_LPmodel()

    def __enter__(self) -> "BatterySolver":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def solve_battery(costs: torch.Tensor, S: float, R: float, s0: float) -> torch.Tensor:
    T = costs.shape[-1]
    with BatterySolver(T=T, S=S, R=R, s0=s0) as solver:
        return solver(costs)
