"""
Multi-objective fitness evaluation.
f(x) = wa * Acc - wc * Cost_norm - wl * Lat_norm + ws * Stab
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import statistics
from encoding import Individual


def normalize(value: float, min_v: float, max_v: float) -> float:
    if max_v - min_v < 1e-8:
        return 0.0
    return (value - min_v) / (max_v - min_v)


def compute_fitness(individual: Individual,
                    task_results: List[Dict],
                    weights: Dict[str, float],
                    cost_range: Tuple[float, float] = (0.0, 5000.0),
                    lat_range: Tuple[float, float] = (0.0, 30.0)) -> float:
    """
    task_results: list of per-instance dictionaries containing
        - correct: bool
        - tokens: int
        - latency: float (seconds)
    Multiple evaluations of the same architecture are used for stability.
    """
    if not task_results:
        individual.fitness = -float("inf")
        return individual.fitness

    accuracies = [1.0 if r.get("correct", False) else 0.0 for r in task_results]
    costs = [r.get("tokens", 0) for r in task_results]
    latencies = [r.get("latency", 0.0) for r in task_results]

    acc = statistics.mean(accuracies)
    cost = statistics.mean(costs)
    lat = statistics.mean(latencies)

    # stability = 1 - std of accuracy (higher is better)
    if len(accuracies) > 1:
        stab = 1.0 - statistics.stdev(accuracies)
    else:
        stab = 1.0
    stab = max(0.0, min(1.0, stab))

    cost_n = normalize(cost, *cost_range)
    lat_n = normalize(lat, *lat_range)

    wa = weights.get("accuracy", 0.45)
    wc = weights.get("cost", 0.25)
    wl = weights.get("latency", 0.15)
    ws = weights.get("stability", 0.15)

    fitness = wa * acc - wc * cost_n - wl * lat_n + ws * stab

    individual.fitness = fitness
    individual.metrics = {
        "accuracy": acc,
        "token_cost": cost,
        "latency": lat,
        "stability": stab,
        "fitness": fitness
    }
    return fitness
