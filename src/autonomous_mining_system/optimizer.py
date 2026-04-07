from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class CandidateScore:
    truck_id: str
    candidate_idx: int
    score: float


def greedy_assign(candidates_by_truck: dict[str, list[CandidateScore]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for truck_id, cands in candidates_by_truck.items():
        if not cands:
            continue
        best = max(cands, key=lambda c: c.score)
        out[truck_id] = best.candidate_idx
    return out


def simulated_annealing_refine(
    initial: dict[str, int],
    candidates_by_truck: dict[str, list[CandidateScore]],
    evaluate: callable,
    rnd: random.Random,
    iterations: int = 180,
) -> dict[str, int]:
    if not initial:
        return {}
    current = dict(initial)
    best = dict(current)
    current_score = evaluate(current)
    best_score = current_score

    for k in range(1, iterations + 1):
        t = max(0.01, 1.0 - k / iterations)
        proposal = dict(current)
        truck_id = rnd.choice(list(proposal.keys()))
        options = candidates_by_truck.get(truck_id, [])
        if not options:
            continue
        proposal[truck_id] = rnd.choice(options).candidate_idx
        p_score = evaluate(proposal)
        delta = p_score - current_score
        if delta >= 0 or rnd.random() < math.exp(delta / (0.12 + t)):
            current = proposal
            current_score = p_score
            if p_score > best_score:
                best = dict(proposal)
                best_score = p_score
    return best


class RLPlacementPolicy:
    """Simple tabular Q-learning policy for placement rank selection."""

    def __init__(self, learning_rate: float = 0.12, gamma: float = 0.92, epsilon: float = 0.15) -> None:
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.q: dict[tuple[int, int, int], list[float]] = {}

    @staticmethod
    def _state_key(packing_density: float, free_ratio: float, truck_size_norm: float) -> tuple[int, int, int]:
        return (
            int(max(0, min(9, packing_density * 10.0))),
            int(max(0, min(9, free_ratio * 10.0))),
            int(max(0, min(9, truck_size_norm * 10.0))),
        )

    def choose_rank(self, packing_density: float, free_ratio: float, truck_size_norm: float, num_actions: int) -> int:
        key = self._state_key(packing_density, free_ratio, truck_size_norm)
        if key not in self.q:
            self.q[key] = [0.0 for _ in range(max(1, num_actions))]
        qvals = self.q[key]
        if len(qvals) < num_actions:
            qvals.extend([0.0] * (num_actions - len(qvals)))
        if random.random() < self.epsilon:
            return random.randrange(num_actions)
        return int(max(range(num_actions), key=lambda i: qvals[i]))

    def update(
        self,
        prev_state: tuple[int, int, int],
        action: int,
        reward: float,
        next_state: tuple[int, int, int],
    ) -> None:
        if prev_state not in self.q:
            self.q[prev_state] = [0.0, 0.0, 0.0]
        if next_state not in self.q:
            self.q[next_state] = [0.0, 0.0, 0.0]
        while len(self.q[prev_state]) <= action:
            self.q[prev_state].append(0.0)
        best_next = max(self.q[next_state]) if self.q[next_state] else 0.0
        old = self.q[prev_state][action]
        self.q[prev_state][action] = old + self.lr * (reward + self.gamma * best_next - old)

