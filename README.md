# Feature Selection GA

A small, dependency-light Python package for feature selection experiments with a binary genetic algorithm.

The package represents candidate feature subsets as chromosomes, evaluates them with a user-provided fitness function, and evolves populations with tournament selection, one-point crossover, and mutation.

## Features

- Binary chromosome representation for selected and ignored features.
- Population-level best and mean fitness utilities.
- Configurable genetic algorithm parameters.
- Safe handling for failed or non-finite fitness scores.
- Minimal example and focused test coverage.

## Installation

```bash
python -m pip install -e ".[dev]"
```

## Quick Start

```python
from feature_selection import Chromosome, GeneticAlgorithm


def fitness(chromosome: Chromosome) -> float:
    return float(chromosome.n_selected())


ga = GeneticAlgorithm(
    chromosome_length=20,
    fitness_function=fitness,
    population_size=30,
    n_generations=40,
    mutation_probability=0.02,
    tournament_size=3,
    verbose=True,
)

best = ga.run()
print(best.selected_indices())
```

## Example

After installing the project in editable mode, run:

```bash
python examples/dummy_fitness.py
```

The example uses a toy fitness function that rewards chromosomes with more selected features. It is useful for checking that the genetic algorithm mechanics converge as expected.

## Development

Run the test suite:

```bash
python -m pytest
```

Recommended project layout:

```text
src/feature_selection/   Package source code
examples/                Runnable examples
tests/                   Pytest test suite
```

## License

This project is licensed under the MIT License. See the LICENSE file for details.