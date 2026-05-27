import sympy as sp
import numpy as np


class GradientDescent:

    def __init__(self, expression):

        self.x = sp.symbols('x')

        self.function = sp.sympify(
            expression
        )

        self.gradient = sp.diff(
            self.function,
            self.x
        )

        self.grad_func = sp.lambdify(
            self.x,
            self.gradient,
            "numpy"
        )

    def optimize(
        self,
        initial_x,
        learning_rate=0.01,
        iterations=50,
        tolerance=1e-6
    ):

        x = initial_x

        history = []

        print("\nGradient Descent Steps:\n")

        for i in range(iterations):

            gradient = self.grad_func(x)

            new_x = x - learning_rate * gradient

            history.append(new_x)

            print(
                f"Iteration {i+1}: x={new_x:.6f}"
            )

            if abs(new_x - x) < tolerance:

                print("\nConverged!")

                x = new_x
                break

            x = new_x

        return x, history


class NewtonMethod:

    def __init__(self, expression):

        self.x = sp.symbols('x')

        self.function = sp.sympify(
            expression
        )

        self.first = sp.diff(
            self.function,
            self.x
        )

        self.second = sp.diff(
            self.first,
            self.x
        )

        self.first_func = sp.lambdify(
            self.x,
            self.first,
            "numpy"
        )

        self.second_func = sp.lambdify(
            self.x,
            self.second,
            "numpy"
        )

    def optimize(
        self,
        initial_x,
        iterations=10,
        tolerance=1e-6
    ):

        x = initial_x

        history = []

        print("\nNewton Steps:\n")

        for i in range(iterations):

            first = self.first_func(x)
            second = self.second_func(x)

            if second == 0:

                print(
                    "Division by zero"
                )

                break

            new_x = x - (first / second)

            history.append(new_x)

            print(
                f"Iteration {i+1}: x={new_x:.6f}"
            )

            if abs(new_x - x) < tolerance:

                print("\nConverged!")

                x = new_x
                break

            x = new_x

        return x, history
    
class ConjugateGradient:

    def __init__(self, expression):

        self.x = sp.symbols('x')

        self.function = sp.sympify(
            expression
        )

        self.gradient = sp.diff(
            self.function,
            self.x
        )

        self.grad_func = sp.lambdify(
            self.x,
            self.gradient,
            "numpy"
        )


    def optimize(
        self,
        initial_x,
        learning_rate=0.01,
        iterations=50,
        tolerance=1e-6
    ):

        x = initial_x

        history = []

        print("\nConjugate Gradient Steps:\n")

        gradient = self.grad_func(x)

        direction = -gradient


        for i in range(iterations):

            new_x = x + learning_rate*direction

            history.append(new_x)

            new_gradient = self.grad_func(
                new_x
            )

            beta = (
                (new_gradient**2)
                /
                (gradient**2 + 1e-10)
            )

            direction = (
                -new_gradient
                +
                beta*direction
            )

            print(
                f"Iteration {i+1}: x={new_x:.6f}"
            )

            if abs(
                new_x-x
            ) < tolerance:

                print(
                    "\nConverged!"
                )

                break

            x = new_x
            gradient = new_gradient

        return x, history    