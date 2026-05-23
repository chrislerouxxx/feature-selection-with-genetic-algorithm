"""Run a toy fitness function that maximizes selected features."""

import random

from feature_selection import Chromosome, GeneticAlgorithm


def count_selected_features(chromosome: Chromosome) -> float:
    """Return the number of selected features as the fitness score."""
    return float(chromosome.n_selected())


def main() -> None:
    """Run the demo genetic algorithm."""
    random.seed(42)

    ga = GeneticAlgorithm(
        chromosome_length=20,
        fitness_function=count_selected_features,
        population_size=30,
        n_generations=40,
        mutation_probability=0.02,
        tournament_size=3,
        verbose=True,
    )

    best = ga.run()

    print("\n" + "=" * 50)
    print("FINAL RESULT")
    print("=" * 50)
    print(f"Best chromosome: {best}")
    print("Theoretical optimum: 20.0")
    print(f"Converged: {best.fitness == 20.0}")


if __name__ == "__main__":
    main()
