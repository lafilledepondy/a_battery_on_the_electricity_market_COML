import pytest
from gurobipy import GRB

from src.battery_LP import Battery_LP
from src.data_loader import LPmodelData


def assert_feasible_solution(battery: Battery_LP, sol: dict):
    """Verify all LP constraints and objective calculation."""
    tol = 1e-6
    u = sol["charging"]
    v = sol["discharging"]
    s = sol["state_of_charge"]

    assert s[0] == pytest.approx(battery.s0, abs=tol)
    for t in range(1, battery.T + 1):
        assert -tol <= u[t] <= battery.R + tol
        assert -tol <= v[t] <= battery.R + tol
        assert -tol <= s[t] <= battery.S + tol
        assert s[t] == pytest.approx(s[t - 1] + u[t] - v[t], abs=tol)

    expected_obj = sum(battery.pi[t - 1] * (v[t] - u[t]) for t in range(1, battery.T + 1))
    assert sol["objective"] == pytest.approx(expected_obj, abs=tol)


def test_simple_arbitrage():
    data = LPmodelData(T=3, S=1, R=1, s0=0, pi=[20, 50, 30])
    battery = Battery_LP(data, verbose=False)
    try:
        status, _ = battery.solve_LPmodel()
        assert status == GRB.OPTIMAL
        sol = battery.get_solution_LPmodel()
        assert sol is not None
        assert sol["objective"] == pytest.approx(30.0)
        assert_feasible_solution(battery, sol)
    finally:
        battery.close_LPmodel()


def test_decreasing_prices_empty_battery():
    data = LPmodelData(T=3, S=10, R=5, s0=0, pi=[30, 20, 10])
    battery = Battery_LP(data, verbose=False)
    try:
        status, _ = battery.solve_LPmodel()
        assert status == GRB.OPTIMAL
        sol = battery.get_solution_LPmodel()
        assert sol["objective"] == pytest.approx(0.0)
        assert_feasible_solution(battery, sol)
    finally:
        battery.close_LPmodel()


def test_initial_charge_discharges_at_peak():
    data = LPmodelData(T=2, S=10, R=5, s0=4, pi=[30, 10])
    battery = Battery_LP(data, verbose=False)
    try:
        status, _ = battery.solve_LPmodel()
        assert status == GRB.OPTIMAL
        sol = battery.get_solution_LPmodel()
        assert sol["objective"] == pytest.approx(120.0)
        assert_feasible_solution(battery, sol)
    finally:
        battery.close_LPmodel()


def test_rate_limit_caps_arbitrage():
    data = LPmodelData(T=2, S=10, R=3, s0=0, pi=[10, 50])
    battery = Battery_LP(data, verbose=False)
    try:
        status, _ = battery.solve_LPmodel()
        assert status == GRB.OPTIMAL
        sol = battery.get_solution_LPmodel()
        assert sol["objective"] == pytest.approx(120.0)
        assert_feasible_solution(battery, sol)
    finally:
        battery.close_LPmodel()


def test_invalid_inputs():
    with pytest.raises(ValueError):
        Battery_LP(LPmodelData(T=3, S=10, R=5, s0=0, pi=[10, 20]), verbose=False)

    with pytest.raises(ValueError):
        Battery_LP(LPmodelData(T=2, S=10, R=5, s0=-1, pi=[10, 20]), verbose=False)

    with pytest.raises(ValueError):
        Battery_LP(LPmodelData(T=2, S=10, R=5, s0=11, pi=[10, 20]), verbose=False)


def test_get_solution_before_solve_returns_none():
    data = LPmodelData(T=2, S=10, R=5, s0=0, pi=[10, 20])
    battery = Battery_LP(data, verbose=False)
    assert battery.get_solution_LPmodel() is None
