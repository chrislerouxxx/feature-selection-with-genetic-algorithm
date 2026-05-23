"""Genetic algorithm implementation for binary feature selection."""

from __future__ import annotations

import math
import random
from collections.abc import Callable

from ..chromosome import Chromosome
from ..population import Population


class GeneticAlgorithm:
    """A simple genetic algorithm for selecting feature subsets."""

    def __init__(
        self,
        chromosome_length: int,
        fitness_function: Callable[[Chromosome], float],
        population_size: int = 50,
        mutation_probability: float = 0.05,
        n_generations: int = 30,
        tournament_size: int = 3,
        verbose: bool = True,
        invalid_fitness: float = -1.0,
    ):
        """Configure the genetic algorithm.

        Parameters
        ----------
        chromosome_length:
            Number of available features. Each chromosome has this many genes.
        fitness_function:
            Function that receives a chromosome and returns a numeric score.
        population_size:
            Number of chromosomes kept in each generation.
        mutation_probability:
            Probability that a gene flips during mutation.
        n_generations:
            Number of generations to simulate.
        tournament_size:
            Number of candidates sampled for tournament selection.
        verbose:
            If true, print generation-level progress.
        invalid_fitness:
            Fallback score used when the fitness function fails or returns a
            non-finite value.
        """
        self._validate_parameters(
            chromosome_length=chromosome_length,
            population_size=population_size,
            mutation_probability=mutation_probability,
            n_generations=n_generations,
            tournament_size=tournament_size,
            invalid_fitness=invalid_fitness,
        )

        self.chromosome_length = chromosome_length
        self.fitness_function = fitness_function
        self.population_size = population_size
        self.mutation_probability = mutation_probability
        self.n_generations = n_generations
        self.tournament_size = tournament_size
        self.verbose = verbose
        self.invalid_fitness = invalid_fitness

        self.population: Population | None = None
        self.history: list[dict[str, float | int]] = []
        self.best_ever: Chromosome | None = None

    def run(self) -> Chromosome:
        """Run the algorithm and return the best chromosome found."""
        self.population = Population.random(
            size=self.population_size,
            chromosome_length=self.chromosome_length,
        )

        for generation in range(self.n_generations):
            self._evaluate_population(self.population)
            current_best = self.population.best()

            if (
                self.best_ever is None
                or self._fitness_key(current_best) > self._fitness_key(self.best_ever)
            ):
                self.best_ever = current_best

            self._log_generation(generation)

            if generation < self.n_generations - 1:
                self.population = self._reproduce(self.population)

        if self.best_ever is None:
            raise RuntimeError("The genetic algorithm did not produce a result.")

        return self.best_ever

    def _evaluate_population(self, population: Population) -> None:
        """Evaluate all chromosomes that do not already have a fitness score."""
        for chromosome in population.chromosomes:
            if chromosome.fitness is not None:
                continue

            try:
                fitness = float(self.fitness_function(chromosome))
            except Exception:
                fitness = self.invalid_fitness

            if not math.isfinite(fitness):
                fitness = self.invalid_fitness

            chromosome.fitness = fitness

    def _reproduce(self, population: Population) -> Population:
        """Create the next generation through selection, crossover, and mutation."""
        children: list[Chromosome] = []

        while len(children) < self.population_size:
            parent1 = self._tournament_select(population)
            parent2 = self._tournament_select(population)
            child1, child2 = self._crossover(parent1, parent2)

            for child in (child1, child2):
                self._mutate(child)
                children.append(child)

                if len(children) == self.population_size:
                    break

        return Population(children)

    def _tournament_select(self, population: Population) -> Chromosome:
        """Sample contenders and return the fittest chromosome."""
        contenders = random.sample(list(population), self.tournament_size)
        return max(contenders, key=self._fitness_key)

    def _crossover(
        self,
        parent1: Chromosome,
        parent2: Chromosome,
    ) -> tuple[Chromosome, Chromosome]:
        """Perform one-point crossover between two parents."""
        if len(parent1) != len(parent2):
            raise ValueError("Parents must have the same chromosome length.")

        length = len(parent1)
        if length < 2:
            raise ValueError("Chromosomes must have at least two genes for crossover.")

        locus = random.randint(1, length - 1)
        child1_genes = parent1.genes[:locus] + parent2.genes[locus:]
        child2_genes = parent2.genes[:locus] + parent1.genes[locus:]
        return Chromosome(child1_genes), Chromosome(child2_genes)

    def _mutate(self, chromosome: Chromosome) -> None:
        """Mutate a chromosome in place."""
        for i in range(len(chromosome)):
            if random.random() < self.mutation_probability:
                chromosome.genes[i] = 1 - chromosome.genes[i]

        chromosome.fitness = None

    def _log_generation(self, generation: int) -> None:
        """Store and optionally print statistics for one generation."""
        if self.population is None:
            raise RuntimeError("Population is not initialized.")

        best = self.population.best()
        mean = self.population.mean_fitness()

        record = {
            "generation": generation,
            "best_fitness": float(best.fitness),
            "mean_fitness": mean,
            "best_n_selected": best.n_selected(),
        }
        self.history.append(record)

        if self.verbose:
            print(
                f"Gen {generation:3d} | "
                f"best={best.fitness:.4f} | "
                f"mean={mean:.4f} | "
                f"n_selected={best.n_selected()}"
            )

    def _fitness_key(self, chromosome: Chromosome) -> float:
        fitness = chromosome.fitness
        if fitness is None:
            return self.invalid_fitness

        fitness = float(fitness)
        if not math.isfinite(fitness):
            return self.invalid_fitness

        return fitness

    @staticmethod
    def _validate_parameters(
        chromosome_length: int,
        population_size: int,
        mutation_probability: float,
        n_generations: int,
        tournament_size: int,
        invalid_fitness: float,
    ) -> None:
        if chromosome_length < 2:
            raise ValueError("chromosome_length must be at least 2.")
        if population_size <= 0:
            raise ValueError("population_size must be positive.")
        if not 0 <= mutation_probability <= 1:
            raise ValueError("mutation_probability must be between 0 and 1.")
        if n_generations <= 0:
            raise ValueError("n_generations must be positive.")
        if tournament_size <= 0:
            raise ValueError("tournament_size must be positive.")
        if tournament_size > population_size:
            raise ValueError("tournament_size cannot exceed population_size.")
        if not math.isfinite(float(invalid_fitness)):
            raise ValueError("invalid_fitness must be finite.")
