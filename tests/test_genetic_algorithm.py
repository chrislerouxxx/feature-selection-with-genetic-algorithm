import random

import pytest

from feature_selection import Chromosome, GeneticAlgorithm, Population


def test_chromosome_reports_selected_indices() -> None:
    chromosome = Chromosome([1, 0, 1, 1])

    assert chromosome.selected_indices() == [0, 2, 3]
    assert chromosome.n_selected() == 3


def test_population_best_requires_evaluated_fitness() -> None:
    population = Population([Chromosome([1, 0]), Chromosome([0, 1])])

    with pytest.raises(ValueError, match="evaluated fitness"):
        population.best()


def test_reproduction_preserves_odd_population_size() -> None:
    random.seed(3)
    ga = GeneticAlgorithm(
        chromosome_length=8,
        fitness_function=lambda chromosome: float(chromosome.n_selected()),
        population_size=5,
        n_generations=3,
        mutation_probability=0.05,
        tournament_size=2,
        verbose=False,
    )

    ga.run()

    assert ga.population is not None
    assert len(ga.population) == 5


def test_genetic_algorithm_improves_toward_selected_features() -> None:
    random.seed(42)
    ga = GeneticAlgorithm(
        chromosome_length=12,
        fitness_function=lambda chromosome: float(chromosome.n_selected()),
        population_size=30,
        n_generations=30,
        mutation_probability=0.02,
        tournament_size=3,
        verbose=False,
    )

    best = ga.run()

    assert best.fitness is not None
    assert best.fitness >= 10.0


def test_invalid_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="chromosome_length"):
        GeneticAlgorithm(
            chromosome_length=1,
            fitness_function=lambda chromosome: float(chromosome.n_selected()),
        )
