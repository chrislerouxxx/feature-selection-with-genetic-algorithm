"""Chromosome representation for binary feature subsets."""

from __future__ import annotations

import random
from typing import Optional


class Chromosome:
    """A candidate feature subset encoded as a binary vector."""

    def __init__(self, genes: list[int]):
        if not genes:
            raise ValueError("A chromosome must contain at least one gene.")
        if any(gene not in (0, 1) for gene in genes):
            raise ValueError("Chromosome genes must be binary values: 0 or 1.")

        self.genes = list(genes)
        self.fitness: Optional[float] = None

    @classmethod
    def random(cls, length: int) -> "Chromosome":
        """Create a chromosome with a random binary gene sequence."""
        if length <= 0:
            raise ValueError("Chromosome length must be positive.")

        genes = [random.randint(0, 1) for _ in range(length)]
        return cls(genes)

    def selected_indices(self) -> list[int]:
        """Return the indices of selected features."""
        return [i for i, gene in enumerate(self.genes) if gene == 1]

    def n_selected(self) -> int:
        """Return the number of selected features."""
        return sum(self.genes)

    def __len__(self) -> int:
        return len(self.genes)

    def __repr__(self) -> str:
        if len(self.genes) <= 20:
            genes_str = "".join(str(gene) for gene in self.genes)
        else:
            head = "".join(str(gene) for gene in self.genes[:10])
            tail = "".join(str(gene) for gene in self.genes[-5:])
            genes_str = f"{head}...{tail}"

        fitness = f"{self.fitness:.4f}" if self.fitness is not None else "?"
        return (
            f"Chromosome(genes={genes_str}, "
            f"n_selected={self.n_selected()}, "
            f"fitness={fitness})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Chromosome):
            return NotImplemented
        return self.genes == other.genes

    def __hash__(self) -> int:
        return hash(tuple(self.genes))
