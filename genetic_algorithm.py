import random


class GeneticAlgorithm:

    def optimize(
        self,
        function,
        population_size=20,
        generations=50,
        mutation_rate=0.1
    ):

        population=[

            random.uniform(-5,5)

            for _ in range(
                population_size
            )
        ]

        history=[]

        print(
            "\nGenetic Algorithm Steps:\n"
        )

        for generation in range(
            generations
        ):

            population.sort(
                key=function
            )

            best=population[0]

            history.append(
                best
            )

            print(
                f"Generation {generation+1}: x={best:.6f}"
            )

            new_population=population[:10]

            while len(
                new_population
            )<population_size:

                parent=random.choice(
                    population[:10]
                )

                child=parent

                if random.random()<mutation_rate:

                    child+=random.uniform(
                        -0.5,
                        0.5
                    )

                new_population.append(
                    child
                )

            population=new_population

        return population[0],history