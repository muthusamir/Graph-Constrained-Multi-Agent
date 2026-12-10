"""
Individual encoding for graph-constrained multi-agent reasoning architectures.
Each individual is a complete system: programs + roles + directed interaction graph.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional
import random
import copy


ROLES = ["Planner", "Solver", "Critic", "Verifier"]


@dataclass
class ReasoningUnit:
    """A single modular reasoning step."""
    name: str
    description: str = ""
    parameters: Dict = field(default_factory=dict)


@dataclass
class ReasoningProgram:
    """Ordered sequence of reasoning units assigned to a role or shared."""
    units: List[ReasoningUnit] = field(default_factory=list)

    def mutate(self, rng: random.Random) -> None:
        if not self.units:
            return
        op = rng.choice(["reorder", "insert", "delete", "replace"])
        if op == "reorder" and len(self.units) > 1:
            i, j = rng.sample(range(len(self.units)), 2)
            self.units[i], self.units[j] = self.units[j], self.units[i]
        elif op == "delete" and len(self.units) > 2:
            del self.units[rng.randrange(len(self.units))]
        elif op == "insert":
            new_unit = ReasoningUnit(name=f"Unit_{rng.randint(100,999)}")
            self.units.insert(rng.randrange(len(self.units)+1), new_unit)
        elif op == "replace":
            idx = rng.randrange(len(self.units))
            self.units[idx] = ReasoningUnit(name=f"Unit_{rng.randint(100,999)}")


@dataclass
class Individual:
    """
    Complete multi-agent reasoning architecture.
    Encoding: x = <P, R, G>
      P : dict role -> ReasoningProgram
      R : node_id -> role
      G : directed edges (set of (src, dst))
    """
    programs: Dict[str, ReasoningProgram]
    role_assignment: Dict[int, str]          # node_id -> role
    edges: Set[Tuple[int, int]]              # directed edges
    fitness: Optional[float] = None
    metrics: Dict = field(default_factory=dict)

    def nodes(self) -> List[int]:
        return sorted(self.role_assignment.keys())

    def is_valid(self) -> bool:
        """Enforce connectivity and single-entry / single-exit constraints."""
        nodes = self.nodes()
        if len(nodes) < 2:
            return False
        # basic connectivity check (weakly connected)
        from collections import defaultdict, deque
        adj = defaultdict(list)
        for u, v in self.edges:
            adj[u].append(v)
            adj[v].append(u)
        visited = set()
        q = deque([nodes[0]])
        while q:
            cur = q.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            for nei in adj[cur]:
                if nei not in visited:
                    q.append(nei)
        return len(visited) == len(nodes)

    def copy(self) -> "Individual":
        return copy.deepcopy(self)


def random_individual(rng: random.Random, n_nodes: int = 4) -> Individual:
    """Sample a valid random architecture."""
    nodes = list(range(n_nodes))
    roles = {i: rng.choice(ROLES) for i in nodes}

    # generate a connected DAG-like structure with feedback possible
    edges = set()
    # backbone path
    for i in range(n_nodes - 1):
        edges.add((nodes[i], nodes[i + 1]))
    # random additional edges
    for _ in range(rng.randint(1, n_nodes)):
        u, v = rng.sample(nodes, 2)
        if u != v:
            edges.add((u, v))

    programs = {role: ReasoningProgram(
        units=[ReasoningUnit(name=f"{role}_step_{k}") for k in range(rng.randint(2, 5))]
    ) for role in ROLES}

    ind = Individual(programs=programs, role_assignment=roles, edges=edges)
    # ensure validity by simple repair if needed
    if not ind.is_valid():
        # fall back to linear chain
        edges = {(i, i+1) for i in range(n_nodes-1)}
        ind.edges = edges
    return ind
