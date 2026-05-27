import matplotlib.pyplot as plt


def convergence_plot(
    gd_history,
    newton_history,
    cg_history,
    ga_history,
    function
):

    # Gradient Descent values
    gd_values = []

    for x in gd_history:
        gd_values.append(
            function(x)
        )


    # Newton values
    newton_values = []

    for x in newton_history:
        newton_values.append(
            function(x)
        )


    # Conjugate Gradient values
    cg_values = []

    for x in cg_history:
        cg_values.append(
            function(x)
        )


    # Genetic Algorithm values
    ga_values = []

    for x in ga_history:
        ga_values.append(
            function(x)
        )


    plt.figure(
        figsize=(10,6)
    )


    plt.plot(
        range(
            len(gd_values)
        ),
        gd_values,
        marker='o',
        label='Gradient Descent'
    )


    plt.plot(
        range(
            len(newton_values)
        ),
        newton_values,
        marker='o',
        label='Newton Method'
    )


    plt.plot(
        range(
            len(cg_values)
        ),
        cg_values,
        marker='o',
        label='Conjugate Gradient'
    )


    plt.plot(
        range(
            len(ga_values)
        ),
        ga_values,
        marker='o',
        label='Genetic Algorithm'
    )


    plt.xlabel(
        "Iteration Number"
    )

    plt.ylabel(
        "Function Value f(x)"
    )

    plt.title(
        "Convergence Comparison"
    )

    plt.legend()

    plt.grid()

    plt.show()