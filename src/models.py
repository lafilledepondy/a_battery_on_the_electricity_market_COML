import time

import gurobipy as gp
from gurobipy import GRB

#from model_stats import Status, snap


def create_empty_model(verbose: bool) -> gp.Model:  #Copier projet GOPP
    """Crée un modèle Gurobi vide.

    verbose : affiche le journal du solveur
    """
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 1 if verbose else 0)   # 0 : n'affiche rien, même pas la licence
    env.start()
    return gp.Model(env=env) 

#Copier projet GOPP
# def solve_model(model: gp.Model, time_lcode_projet_GOPP/model_stats.pyimit: float, threads: int) -> tuple[Status, float | None, float | None, float]:
#     """Résout le modèle. Renvoie (statut, objectif, borne, temps de résolution).

#     model      : modèle à résoudre
#     time_limit : temps limite (s)
#     threads    : nombre de threads
#     """
#     model.Params.TimeLimit = time_limit
#     model.Params.Threads = threads
#     model.Params.MIPGap = 0.0   # par défaut 1e-4 : on exige une optimalité prouvée
#     start = time.perf_counter()
#     model.optimize()
#     solve_time = time.perf_counter() - start

#     if model.Status == GRB.OPTIMAL:
#         return Status.OPTIMAL, snap(model.ObjVal), snap(model.ObjBound), solve_time
#     if model.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
#         return Status.INFEASIBLE, None, None, solve_time
#     if model.SolCount > 0:   # temps limite atteint avec une solution
#         return Status.FEASIBLE, snap(model.ObjVal), snap(model.ObjBound), solve_time
#     return Status.NO_SOLUTION, None, None, solve_time

def build_model():
    T = 3
    S = 1
    R = S
    s0 = 0

    prices = [20,50,30]
    model = create_empty_model(verbose = True)

    u = {}
    for t in range(1, T):
        u[t] = model.addVar(
            lb = 0,
            ub = R,
            vtype = "C",
            name = f"u_{t}"
        )

    s = {}
    for t in range(T):
        s[t] = model.addVar(
            lb = 0,
            ub = S,
            vtype = "C",
            name = f"s_{t}"
        )
    v = {}
    for t in range(1, T):
        v[t] = model.addVar(
            lb = 0,
            ub = R,
            vtype = "C",
            name = f"v_{t}"
        )

    objective = gp.quicksum(
        prices[t-1]*(v[t]-u[t])
        for t in range(1, T)
    )
    model.setObjective(objective, gp.GRB.MAXIMIZE)

    s[0] = 0 

    for t in range(1, T):
        model.addConstr(s[t] == s[t-1] + u[t] - v[t])

    return model, u, v, s

model, u_var, v_var, s_var = build_model()
start = time.perf_counter()
model.optimize()
solve_time = time.perf_counter() - start

print(GRB.OPTIMAL)
print(solve_time)
print(u_var)
print(v_var)
print(s_var)


