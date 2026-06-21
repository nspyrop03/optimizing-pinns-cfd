import sympy as sp
from tfc.utils import CeSolver

def recursive_multivariate_tfc(constraints_list, kappas_list, support_functions_list, free_function):
    n_dims = len(constraints_list)
    if not (n_dims == len(kappas_list) == len(support_functions_list)):
        raise ValueError("Constraints, kappas, and support functions lists must have the same length.")

    solvers = []
    current_g = free_function

    for i in range(n_dims):
        solver = CeSolver(
            constraints_list[i], 
            kappas_list[i], 
            support_functions_list[i], 
            current_g
        )
        
        current_g = solver.ce
        solvers.append(solver)

    final_ce = solvers[-1].ce

    checks = []
    for solver in solvers:
        solver.ce = final_ce
        checks.append(solver.checkCe())

    return solvers, final_ce, checks

if __name__ == "__main__":
    x, y = sp.symbols("x y")

    constraints_uv = [
        [
            lambda u: u.subs(x, 0)
        ],
        [
            lambda u: u.subs(y, 0),
            lambda u: u.subs(y, 1)
        ]
    ]

    kappas_u = [[6*(y - y**2)], [sp.S(0), sp.S(0)]]
    kappas_v = [[sp.S(0)], [sp.S(0), sp.S(0)]]

    support_funs_uv = [[sp.S(1)], [sp.S(1), y]]

    constraints_p = [[lambda p: p.subs(x, 1)]]
    kappas_p = [[sp.S(0)]]
    support_funs_p = [[sp.S(1)]]

    u = sp.Function("u_hat") # u = u_NN(x, y)
    _, full_ce_u, check_u = recursive_multivariate_tfc(constraints_uv, kappas_u, support_funs_uv, u(x, y))
    print(f"u(x, y):\n{full_ce_u}\n{check_u}")

    v = sp.Function("v_hat") # v = v_NN(x, y)
    _, full_ce_v, check_v = recursive_multivariate_tfc(constraints_uv, kappas_v, support_funs_uv, v(x, y))
    print(f"v(x, y):\n{full_ce_v}\n{check_v}")

    p = sp.Function("p") # p = p_NN(x, y)
    _, full_ce_p, check_p = recursive_multivariate_tfc(constraints_p, kappas_p, support_funs_p, p(x, y))
    print(f"p(x, y):\n{full_ce_p}\n{check_p}")
    