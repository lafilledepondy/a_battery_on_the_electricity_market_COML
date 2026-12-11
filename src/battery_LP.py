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
    
    T = 24
    S = 500
    R = 100
    s0 = 0

    pi = [
    35, 30, 28, 25, 27, 32,
    45, 65, 85, 100, 95, 80,
    70, 60, 55, 65, 90, 130,
    160, 145, 110, 80, 55, 40
]
    model = create_empty_model(verbose = True)

    u = {}
    for t in range(1, T+1):
        u[t] = model.addVar(
            lb = 0,
            ub = R,
            vtype = "C",
            name = f"u_{t}"
        )

    s = {}
    for t in range(T+1):
        s[t] = model.addVar(
            lb = 0,
            ub = S,
            vtype = "C",
            name = f"s_{t}"
        )
    v = {}
    for t in range(1, T+1):
        v[t] = model.addVar(
            lb = 0,
            ub = R,
            vtype = "C",
            name = f"v_{t}"
        )

    objective = gp.quicksum(
        pi[t-1]*(v[t]-u[t])
        for t in range(1, T+1)
    )
    model.setObjective(objective, gp.GRB.MAXIMIZE)

    s[0] = 0 

    for t in range(1, T+1):
        model.addConstr(s[t] == s[t-1] + u[t] - v[t])

    return model, u, v, s

model, u_var, v_var, s_var = build_model()
start = time.perf_counter()
model.optimize()
solve_time = time.perf_counter() - start

print(model.ObjVal)
print(solve_time)
# print(u_var)
# print(v_var)
# print(s_var)


