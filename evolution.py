"""
Main evolutionary loop for graph-constrained multi-agent architecture optimization.
"""

from __future__ import annotations
import random
import json
from pathlib import Path
from typing import List, Dict, Callable, Optional
from encoding import Individual, random_individual
from operators import tournament_selection, uniform_crossover, mutate, apply_elitism
from fitness import compute_fitness


class EvolutionaryOptimizer:
    def __init__(self, config: Dict, evaluate_fn: Callable[[Individual], List[Dict]]):
        """
        evaluate_fn: function that takes an Individual and returns a list of
                     per-instance result dicts (correct, tokens, latency).
        """
        self.config = config
        self.evaluate_fn = evaluate_fn
        evo = config["evolutionary"]
        self.pop_size = evo["population_size"]
        self.max_gen = evo["max_generations"]
        self.p_m = evo["mutation_probability"]
        self.tour_size = evo["tournament_size"]
        self.elite_rate = evo["elitism_rate"]
        self.weights = evo["fitness_weights"]
        self.history: List[Dict] = []

    def initialize_population(self, rng: random.Random) -> List[Individual]:
        return [random_individual(rng) for _ in range(self.pop_size)]

    def evaluate_population(self, population: List[Individual]) -> None:
        for ind in population:
            results = self.evaluate_fn(ind)
            compute_fitness(ind, results, self.weights)

    def step(self, population: List[Individual], rng: random.Random) -> List[Individual]:
        # Elites
        elites = apply_elitism(population, self.elite_rate)

        # Generate offspring
        offspring = []
        while len(offspring) < self.pop_size - len(elites):
            p1 = tournament_selection(population, self.tour_size, rng)
            p2 = tournament_selection(population, self.tour_size, rng)
            c1, c2 = uniform_crossover(p1, p2, rng)
            mutate(c1, self.p_m, rng)
            mutate(c2, self.p_m, rng)
            offspring.extend([c1, c2])

        new_pop = elites + offspring[:self.pop_size - len(elites)]
        self.evaluate_population(new_pop)
        return new_pop

    def run(self, seed: int) -> Individual:
        rng = random.Random(seed)
        population = self.initialize_population(rng)
        self.evaluate_population(population)

        best = max(population, key=lambda ind: ind.fitness or -float("inf"))

        for gen in range(self.max_gen):
            population = self.step(population, rng)
            current_best = max(population, key=lambda ind: ind.fitness or -float("inf"))
            if (current_best.fitness or -float("inf")) > (best.fitness or -float("inf")):
                best = current_best.copy()

            self.history.append({
                "generation": gen,
                "best_fitness": best.fitness,
                "best_accuracy": best.metrics.get("accuracy"),
                "mean_fitness": sum(ind.fitness or 0 for ind in population) / len(population),
                "seed": seed
            })

        return best

    def save_history(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
