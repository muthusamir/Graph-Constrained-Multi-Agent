"""
Evolutionary operators: selection, crossover, mutation.
"""

from __future__ import annotations
import random
from typing import List, Tuple
from encoding import Individual, ReasoningProgram, ROLES


def tournament_selection(population: List[Individual],
                         k: int,
                         rng: random.Random) -> Individual:
    """Tournament selection of size k. Higher fitness is better."""
    contestants = rng.sample(population, k)
    return max(contestants, key=lambda ind: ind.fitness if ind.fitness is not None else -float("inf"))


def uniform_crossover(parent_a: Individual,
                      parent_b: Individual,
                      rng: random.Random) -> Tuple[Individual, Individual]:
    """
    Uniform crossover on the three components of the encoding:
    - role assignment
    - edge set
    - program modules
    """
    child1 = parent_a.copy()
    child2 = parent_b.copy()

    # Role assignment
    for node in child1.role_assignment:
        if rng.random() < 0.5:
            child1.role_assignment[node], child2.role_assignment[node] = \
                child2.role_assignment[node], child1.role_assignment[node]

    # Edges
    all_edges = list(child1.edges | child2.edges)
    new_edges1, new_edges2 = set(), set()
    for e in all_edges:
        if rng.random() < 0.5:
            new_edges1.add(e)
        else:
            new_edges2.add(e)
    # keep some edges from each parent to maintain validity
    child1.edges = new_edges1 | set(rng.sample(list(parent_a.edges), min(2, len(parent_a.edges))))
    child2.edges = new_edges2 | set(rng.sample(list(parent_b.edges), min(2, len(parent_b.edges))))

    # Programs
    for role in ROLES:
        if role in child1.programs and role in child2.programs:
            if rng.random() < 0.5:
                child1.programs[role], child2.programs[role] = \
                    child2.programs[role], child1.programs[role]

    return child1, child2


def mutate(individual: Individual,
           p_m: float,
           rng: random.Random) -> None:
    """
    Three mutation operators applied with probability p_m:
    1. Role mutation
    2. Edge mutation (add/remove while preserving connectivity)
    3. Program mutation
    """
    if rng.random() > p_m:
        return

    op = rng.choice(["role", "edge", "program"])

    if op == "role":
        node = rng.choice(individual.nodes())
        individual.role_assignment[node] = rng.choice(ROLES)

    elif op == "edge":
        nodes = individual.nodes()
        if rng.random() < 0.5 and individual.edges:
            # remove a random edge
            e = rng.choice(list(individual.edges))
            individual.edges.discard(e)
        else:
            # add a random edge
            u, v = rng.sample(nodes, 2)
            individual.edges.add((u, v))
        # simple repair if disconnected
        if not individual.is_valid():
            # restore a backbone
            for i in range(len(nodes)-1):
                individual.edges.add((nodes[i], nodes[i+1]))

    elif op == "program":
        role = rng.choice(ROLES)
        if role in individual.programs:
            individual.programs[role].mutate(rng)


def apply_elitism(population: List[Individual],
                  elite_rate: float) -> List[Individual]:
    """Return the top elite_rate fraction of the population (already sorted by fitness)."""
    n_elite = max(1, int(len(population) * elite_rate))
    sorted_pop = sorted(population,
                        key=lambda ind: ind.fitness if ind.fitness is not None else -float("inf"),
                        reverse=True)
    return [ind.copy() for ind in sorted_pop[:n_elite]]
