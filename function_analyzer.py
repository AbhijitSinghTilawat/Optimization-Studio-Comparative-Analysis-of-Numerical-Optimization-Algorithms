import sympy as sp
import numpy as np
import matplotlib.pyplot as plt


class FunctionAnalyzer:

    def __init__(self, expression):
        self.x = sp.symbols('x')
        self.function = sp.sympify(expression)

    def derivatives(self):

        first_derivative = sp.diff(
            self.function,
            self.x
        )

        second_derivative = sp.diff(
            first_derivative,
            self.x
        )

        return first_derivative, second_derivative

    def critical_points(self):

        first_derivative, _ = self.derivatives()

        points = sp.solve(
            first_derivative,
            self.x
        )

        return points

    def classify_points(self):

        _, second_derivative = self.derivatives()

        critical = self.critical_points()

        result = []

        for point in critical:

            value = second_derivative.subs(
                self.x,
                point
            )

            if value > 0:

                result.append(
                    (point, "Minimum")
                )

            elif value < 0:

                result.append(
                    (point, "Maximum")
                )

            else:

                result.append(
                    (point, "Unknown")
                )

        return result

    def plot(self, gd_history=None, newton_history=None):

        numerical = sp.lambdify(
            self.x,
            self.function,
            "numpy"
        )

        x=np.linspace(-3,3,1000)

        y = numerical(x)

        plt.figure(figsize=(10, 6))

        plt.plot(
            x,
            y,
            label="Function"
        )

        if gd_history:

            gd_history = np.array(gd_history)

            gd_y = numerical(
                gd_history
            )

            plt.scatter(
                gd_history,
                gd_y,
                label="Gradient Descent"
            )

            plt.plot(
                gd_history,
                gd_y
            )

        if newton_history:

            newton_history = np.array(
                newton_history
            )

            newton_y = numerical(
                newton_history
            )

            plt.scatter(
                newton_history,
                newton_y,
                label="Newton Method"
            )

            plt.plot(
                newton_history,
                newton_y
            )

        plt.xlabel("x")
        plt.ylabel("f(x)")
        plt.title(str(self.function))

        plt.legend()
        plt.grid()
        plt.ylim(-5,20)

        plt.show()