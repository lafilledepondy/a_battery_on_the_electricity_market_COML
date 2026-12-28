import time

import gurobipy as gp
from gurobipy import GRB

from src.data_loader import LPmodelData

class Battery_LP:
    def __init__(self, data: LPmodelData, verbose: bool = True) -> None:
        self.T = data.T
        self.S = data.S
        self.R = data.R
        self.s0 = data.s0
        self.pi = data.pi
        self.verbose = verbose
        # TODO: self.terminal_empty = terminal_empty
        
        if len(self.pi) != self.T:
            raise ValueError("The number of prices must equal T.")

        if not (0 <= self.s0 <= self.S):
            raise ValueError("Initial charge must be between 0 and S.")

        self.model: gp.Model | None = None

        self.u = {}  # Charging
        self.v = {}  # Discharging
        self.s = {}  # State of charge

        self.solve_time = None
        self.status = None

    def create_empty_LPmodel(self):
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 1 if self.verbose else 0)
        env.start()
        self.model = gp.Model(env=env)
        return self.model        

    def build_LPmodel(self):    
        model = self.model if self.model is not None else self.create_empty_LPmodel()
        
        # Decision variables
        for t in range(1, self.T+1):
            self.u[t] = model.addVar(
                lb = 0,
                ub = self.R,
                vtype = GRB.CONTINUOUS,
                name = f"u_{t}"
            )

        for t in range(self.T+1):
            if t == 0:
                self.s[t] = model.addVar(
                    lb=self.s0,
                    ub=self.s0,
                    vtype=GRB.CONTINUOUS,
                    name=f"s_{t}"
                )
            else:
                self.s[t] = model.addVar(
                    lb=0,
                    ub=self.S,
                    vtype=GRB.CONTINUOUS,
                    name=f"s_{t}"
                )

        for t in range(1, self.T+1):
            self.v[t] = model.addVar(
                lb = 0,
                ub = self.R,
                vtype = GRB.CONTINUOUS,
                name = f"v_{t}"
            )

        objective = gp.quicksum(
            self.pi[t-1]*(self.v[t]-self.u[t])
            for t in range(1, self.T+1)
        )
        model.setObjective(objective, gp.GRB.MAXIMIZE)

        for t in range(1, self.T+1):
            model.addConstr(self.s[t] == self.s[t-1] + self.u[t] - self.v[t])

        return model, self.u, self.v, self.s

    def solve_LPmodel(self, time_limit=None, threads=None):
        if self.model is None:
            self.build_LPmodel()
        assert self.model is not None

        if time_limit is not None:
            self.model.Params.TimeLimit = time_limit

        if threads is not None:
            self.model.Params.Threads = threads

        start = time.perf_counter()
        self.model.optimize()
        self.solve_time = time.perf_counter() - start
        self.status = self.model.Status

        return self.status, self.solve_time

    def get_solution_LPmodel(self):
        if self.model is None or self.model.SolCount == 0:
            return None
        
        return {
            "objective": self.model.ObjVal,
            "charging": {
                t: self.u[t].X for t in range(1, self.T + 1)
            },
            "discharging": {
                t: self.v[t].X for t in range(1, self.T + 1)
            },
            "state_of_charge": {
                t: self.s[t].X for t in range(self.T + 1)
            },
            "solve_time": self.solve_time
        }

    def print_solution_LPmodel(self):
        solution = self.get_solution_LPmodel()

        if solution is None:
            print("No feasible solution found.")
            return

        print("\n========== BATTERY OPTIMIZATION ==========")

        if self.model is not None: print(f"Status: {self.model.Status}")
        print(f"Optimal profit: {solution['objective']:.2f} €")
        print(f"Solve time: {solution['solve_time']:.6f} seconds")

        print("\nHour | Price | Charging | Discharging | Storage")

        for t in range(1, self.T + 1):

            print(
                f"{t:4d} | " #4d => 4 digits, right-aligned
                f"{self.pi[t-1]:5.1f} | " #5.1f => 5 digits, 1 decimal, right-aligned
                f"{solution['charging'][t]:8.2f} | "
                f"{solution['discharging'][t]:11.2f} | "
                f"{solution['state_of_charge'][t]:7.2f}"
            )

        print("==========================================")

    def close_LPmodel(self):
        if self.model is not None:
            self.model.dispose()
            self.model = None



# def main():
#     from src.data_loader import load_LP_data
#     data = load_LP_data(
#         csv_path="data/dataset_toy.csv",
#         param_path="data/parameters_toy.txt",
#         s0=0,
#         date=1
#     )
#     battery = Battery_LP(data,
#         verbose=True
#     )
#     battery.build_LPmodel()
#     status, solve_time = battery.solve_LPmodel()
#     battery.print_solution_LPmodel()
#     solution = battery.get_solution_LPmodel()
#     battery.close_LPmodel()
# if __name__ == "__main__": main()

# def build_model():
    
#     T = 24
#     S = 500
#     R = 100
#     s0 = 0

#     pi = [
#     35, 30, 28, 25, 27, 32,
#     45, 65, 85, 100, 95, 80,
#     70, 60, 55, 65, 90, 130,
#     160, 145, 110, 80, 55, 40
# ]
#     model = create_empty_model(verbose = True)

#     u = {}
#     for t in range(1, T+1):
#         u[t] = model.addVar(
#             lb = 0,
#             ub = R,
#             vtype = "C",
#             name = f"u_{t}"
#         )

#     s = {}
#     for t in range(T+1):
#         s[t] = model.addVar(
#             lb = 0,
#             ub = S,
#             vtype = "C",
#             name = f"s_{t}"
#         )
#     v = {}
#     for t in range(1, T+1):
#         v[t] = model.addVar(
#             lb = 0,
#             ub = R,
#             vtype = "C",
#             name = f"v_{t}"
#         )

#     objective = gp.quicksum(
#         pi[t-1]*(v[t]-u[t])
#         for t in range(1, T+1)
#     )
#     model.setObjective(objective, gp.GRB.MAXIMIZE)

#     s[0] = 0 

#     for t in range(1, T+1):
#         model.addConstr(s[t] == s[t-1] + u[t] - v[t])

#     return model, u, v, s

# model, u_var, v_var, s_var = build_model()
# start = time.perf_counter()
# model.optimize()
# solve_time = time.perf_counter() - start

# print(model.ObjVal)
# print(solve_time)
# # print(u_var)
# # print(v_var)
# # print(s_var)


