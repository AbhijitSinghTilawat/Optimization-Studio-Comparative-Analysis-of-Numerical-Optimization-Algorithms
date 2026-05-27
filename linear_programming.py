from scipy.optimize import linprog


def solve_lp():

    objective = [-3,-5]

    constraints = [
        [1,1],
        [2,1]
    ]

    limits = [
        4,
        6
    ]

    result = linprog(
        objective,
        A_ub=constraints,
        b_ub=limits,
        method='highs'
    )

    print("\nLinear Programming Result:\n")

    print(
        f"x = {result.x[0]:.3f}"
    )

    print(
        f"y = {result.x[1]:.3f}"
    )

    print(
        f"Maximum Profit = {-result.fun:.3f}"
    )