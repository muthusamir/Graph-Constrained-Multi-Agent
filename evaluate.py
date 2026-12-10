"""
Evaluation interface.
In a real deployment this would call the LLM API with the architecture
(role prompts + graph-ordered message passing) and collect metrics.
Here we provide a deterministic stub that can be replaced by a real LLM backend.
"""

from __future__ import annotations
from typing import List, Dict
import random
from encoding import Individual


def stub_evaluate(individual: Individual,
                  n_instances: int = 20,
                  seed: int = 0) -> List[Dict]:
    """
    Placeholder evaluator.
    Replace this function with a real LLM multi-agent execution engine
    that respects the role assignment and edge constraints of the individual.
    """
    rng = random.Random(seed + hash(frozenset(individual.edges)) % 10000)
    results = []
    for i in range(n_instances):
        # Simulated performance that slightly prefers more structured graphs
        base_acc = 0.55 + 0.15 * (len(individual.edges) / 10.0)
        noise = rng.gauss(0, 0.08)
        correct = (base_acc + noise) > 0.5
        tokens = rng.randint(800, 2500) + len(individual.edges) * 50
        latency = rng.uniform(1.5, 8.0)
        results.append({
            "instance_id": i,
            "correct": correct,
            "tokens": tokens,
            "latency": latency
        })
    return results
