"""Population helpers for genetic feature selection."""

from __future__ import annotations

import math
from collections.abc import Iterator

from .chromosome import Chromosome


class Population:
    """A collection of chromosomes with aggregate fitness utilities."""

    def __init__(self, chromosomes: list[Chromosome]):
        if not chromosomes:
            raise ValueError("A population must contain at least one chromosome.")

        self.chromosomes = list(chromosomes)

    @classmethod
    def random(cls, size: int, chromosome_length: int) -> "Population":
        """Create a population of random chromosomes."""
        if size <= 0:
            raise ValueError("Population size must be positive.")

        chromosomes = [
            Chromosome.random(chromosome_length)
            for _ in range(size)
        ]
        return cls(chromosomes)

    def best(self) -> Chromosome:
        """Return the chromosome with the highest evaluated fitness."""
        self._require_evaluated_fitness()
        return max(self.chromosomes, key=_finite_fitness)

    def mean_fitness(self) -> float:
        """Return the mean fitness of the evaluated population."""
        self._require_evaluated_fitness()
        values = [_finite_fitness(chromosome) for chromosome in self.chromosomes]
        return sum(values) / len(values)

    def _require_evaluated_fitness(self) -> None:
        if any(chromosome.fitness is None for chromosome in self.chromosomes):
            raise ValueError("All chromosomes must have an evaluated fitness.")

    def __len__(self) -> int:
        return len(self.chromosomes)

    def __iter__(self) -> Iterator[Chromosome]:
        return iter(self.chromosomes)

    def __getitem__(self, index: int) -> Chromosome:
        return self.chromosomes[index]

    def __repr__(self) -> str:
        return f"Population(size={len(self)})"


def _finite_fitness(chromosome: Chromosome) -> float:
    fitness = float(chromosome.fitness)
    if not math.isfinite(fitness):
        return -1.0
    return fitness
