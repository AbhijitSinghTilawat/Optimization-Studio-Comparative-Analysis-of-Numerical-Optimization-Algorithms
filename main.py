from function_analyzer import FunctionAnalyzer
from optimization_algorithms import (
    GradientDescent,
    NewtonMethod,
    ConjugateGradient
)

from visualization import convergence_plot
from linear_programming import solve_lp
from genetic_algorithm import GeneticAlgorithm


# ---------- Input ----------

expression = input(
    "Enter function: "
)

analyzer = FunctionAnalyzer(
    expression
)

first, second = analyzer.derivatives()

print("\nFirst derivative:")
print(first)

print("\nSecond derivative:")
print(second)

print("\nCritical Points:")
print(
    analyzer.critical_points()
)

print("\nClassification:")

for point, kind in analyzer.classify_points():

    print(
        f"{point} --> {kind}"
    )


# ---------- Gradient Descent ----------

optimizer = GradientDescent(
    expression
)

minimum, history = optimizer.optimize(
    initial_x=3
)

print(
    f"\nGradient Descent Result:\nMinimum x ≈ {minimum}"
)


# ---------- Newton Method ----------

newton = NewtonMethod(
    expression
)

newton_minimum, newton_history = newton.optimize(
    initial_x=3
)

print(
    f"\nNewton Result:\nMinimum x ≈ {newton_minimum}"
)


# ---------- Conjugate Gradient ----------

cg = ConjugateGradient(
    expression
)

cg_minimum, cg_history = cg.optimize(
    initial_x=3
)

print(
    f"\nConjugate Gradient Result:\nMinimum x ≈ {cg_minimum}"
)


# ---------- Genetic Algorithm ----------

ga = GeneticAlgorithm()

function_numeric = lambda x: float(
    analyzer.function.subs(
        analyzer.x,
        x
    )
)

ga_minimum, ga_history = ga.optimize(
    function_numeric
)

print(
    f"\nGenetic Algorithm Result:\nMinimum x ≈ {ga_minimum}"
)


# ---------- Comparison Table ----------

print("\n")
print("-"*60)
print("Algorithm Comparison")
print("-"*60)

print(
    f"{'Algorithm':<25}"
    f"{'Iterations':<15}"
    f"{'Minimum x'}"
)

print("-"*60)

algorithms = [

    (
        "Gradient Descent",
        len(history),
        minimum
    ),

    (
        "Newton Method",
        len(newton_history),
        newton_minimum
    ),

    (
        "Conjugate Gradient",
        len(cg_history),
        cg_minimum
    ),

    (
        "Genetic Algorithm",
        len(ga_history),
        ga_minimum
    )
]

for name, iterations, value in algorithms:

    print(
        f"{name:<25}"
        f"{iterations:<15}"
        f"{value:.6f}"
    )

print("-"*60)


# ---------- Function Plot ----------

analyzer.plot(
    history,
    newton_history
)


# ---------- Convergence Plot ----------

convergence_plot(
    history,
    newton_history,
    cg_history,
    ga_history,
    function_numeric
)


# ---------- Linear Programming ----------

solve_lp()