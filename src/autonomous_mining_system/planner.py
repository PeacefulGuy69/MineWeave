from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from .config import Weights
from .environment import DumpEnvironment
from .models import DumpTask, TruckMode, TruckSpec, TruckState
from .optimizer import CandidateScore, RLPlacementPolicy, greedy_assign, simulated_annealing_refine
from .path_planner import PathPlanner, path_length


@dataclass
class _Candidate:
    truck_id: str
    zone_id: int
    xy: tuple[float, float]
    score: float
    path: list[tuple[float, float]]


class DumpPlanner:
    def __init__(
        self,
        env: DumpEnvironment,
        path_planner: PathPlanner,
        weights: Weights,
        rnd: random.Random,
        rl_policy: RLPlacementPolicy | None = None,
    ) -> None:
        self.env = env
        self.path_planner = path_planner
        self.weights = weights
        self.rnd = rnd
        self.rl_policy = rl_policy

    def allocate_tasks(
        self,
        trucks: list[TruckState],
        specs: dict[str, TruckSpec],
        dynamic_blocked: set[tuple[int, int]],
    ) -> list[DumpTask]:
        task_trucks = [t for t in trucks if t.mode in (TruckMode.IDLE, TruckMode.WAITING)]
        if not task_trucks:
            return []

        zones = self._voronoi_like_zones(task_trucks)
        candidates_by_truck: dict[str, list[_Candidate]] = {}

        for i, truck in enumerate(task_trucks):
            spec = specs[truck.truck_id]
            zone_pts = zones.get(truck.truck_id, [])
            cands = self._generate_candidates_for_zone(
                truck=truck,
                spec=spec,
                zone_points=zone_pts,
                zone_id=i,
                dynamic_blocked=dynamic_blocked,
            )
            if cands:
                candidates_by_truck[truck.truck_id] = cands

        if not candidates_by_truck:
            return []

        # Optional RL rank bias: choose a preferred rank, then slightly boost that rank.
        if self.rl_policy is not None:
            density = self.env.packing_density()
            free_ratio = self.env.available_area_ratio()
            for truck in task_trucks:
                cands = candidates_by_truck.get(truck.truck_id, [])
                if not cands:
                    continue
                size_norm = min(1.0, specs[truck.truck_id].width_m / 6.0)
                rank = self.rl_policy.choose_rank(density, free_ratio, size_norm, len(cands))
                for idx, cand in enumerate(cands):
                    if idx == rank:
                        cand.score += 0.35

        score_table: dict[str, list[CandidateScore]] = {}
        for truck_id, candidates in candidates_by_truck.items():
            score_table[truck_id] = [
                CandidateScore(truck_id=truck_id, candidate_idx=i, score=c.score) for i, c in enumerate(candidates)
            ]

        initial = greedy_assign(score_table)

        def evaluate(solution: dict[str, int]) -> float:
            s = 0.0
            points: list[tuple[float, float]] = []
            for truck_id, idx in solution.items():
                c = candidates_by_truck[truck_id][idx]
                s += c.score
                points.append(c.xy)
            # Penalize too-close concurrent dump targets.
            for i in range(len(points)):
                for j in range(i + 1, len(points)):
                    d = math.hypot(points[i][0] - points[j][0], points[i][1] - points[j][1])
                    if d < 11.0:
                        s -= (11.0 - d) * 0.8
            return s

        refined = simulated_annealing_refine(initial, score_table, evaluate, self.rnd, iterations=220)
        tasks: list[DumpTask] = []
        for truck_id, idx in refined.items():
            c = candidates_by_truck[truck_id][idx]
            tasks.append(
                DumpTask(
                    truck_id=truck_id,
                    target_xy=c.xy,
                    score=c.score,
                    zone_id=c.zone_id,
                    planned_path=c.path,
                )
            )
        return tasks

    def _voronoi_like_zones(self, trucks: list[TruckState]) -> dict[str, list[tuple[float, float]]]:
        zones: dict[str, list[tuple[float, float]]] = {t.truck_id: [] for t in trucks}
        truck_xy = {t.truck_id: (t.x_m, t.y_m) for t in trucks}
        for gy in range(self.env.grid_h):
            for gx in range(self.env.grid_w):
                if not self.env.inside_mask[gy, gx]:
                    continue
                if self.env.state.occupancy[gy, gx] >= 0.82:
                    continue
                x, y = self.env.grid_to_world(gx, gy)
                nearest = min(
                    truck_xy.keys(),
                    key=lambda tid: (truck_xy[tid][0] - x) ** 2 + (truck_xy[tid][1] - y) ** 2,
                )
                zones[nearest].append((x, y))
        return zones

    def _generate_candidates_for_zone(
        self,
        truck: TruckState,
        spec: TruckSpec,
        zone_points: list[tuple[float, float]],
        zone_id: int,
        dynamic_blocked: set[tuple[int, int]],
    ) -> list[_Candidate]:
        if not zone_points:
            return []

        poisson = self._poisson_disk(zone_points, min_dist_m=self.env.cfg.poisson_radius_m, max_samples=16)
        adaptive = self._adaptive_clusters(zone_points, k=5)
        space_fill = self._space_fill(zone_points, count=8)

        merged: list[tuple[float, float]] = []
        for pt in poisson + adaptive + space_fill:
            if all(math.hypot(pt[0] - p[0], pt[1] - p[1]) > 2.5 for p in merged):
                merged.append(pt)

        candidates: list[_Candidate] = []
        for pt in merged:
            if not self.env.truck_fully_inside(spec, pt[0], pt[1]):
                continue
            if self.env.estimate_dump_blocks_access(pt[0], pt[1], spread_m=self.env.cfg.dump_spread_m):
                continue

            path = self.path_planner.plan(truck, spec, pt, dynamic_blocked=dynamic_blocked)
            if len(path) < 2:
                continue
            score = self._score_candidate(truck, spec, pt, zone_points, path)
            candidates.append(_Candidate(truck_id=truck.truck_id, zone_id=zone_id, xy=pt, score=score, path=path))

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:10]

    def _score_candidate(
        self,
        truck: TruckState,
        spec: TruckSpec,
        pt: tuple[float, float],
        zone_points: list[tuple[float, float]],
        path: list[tuple[float, float]],
    ) -> float:
        remaining = self.env.local_remaining_space_score(pt[0], pt[1], radius_m=12.0)
        distance = path_length(path)
        zone_balance = min(1.0, len(zone_points) / 300.0)
        size_fit = min(1.0, 1.2 - abs(spec.width_m - 4.6) / 2.5)

        # Estimated path risk from occupied cells along path.
        risk_vals = []
        for x, y in path[:: max(1, len(path) // 10)]:
            gx, gy = self.env.world_to_grid(x, y)
            risk_vals.append(float(self.env.state.occupancy[gy, gx]))
        path_risk = float(np.mean(risk_vals)) if risk_vals else 0.0

        score = (
            self.weights.w_remaining_space * remaining
            + self.weights.w_truck_size_fit * size_fit
            + self.weights.w_zone_balance * zone_balance
            - self.weights.w_travel_distance * (distance / 80.0)
            - self.weights.w_path_risk * path_risk
        )
        if truck.mode == TruckMode.WAITING:
            score += 0.2
        return float(score)

    def _poisson_disk(
        self,
        points: list[tuple[float, float]],
        min_dist_m: float,
        max_samples: int,
    ) -> list[tuple[float, float]]:
        if not points:
            return []
        shuffled = list(points)
        self.rnd.shuffle(shuffled)
        selected: list[tuple[float, float]] = []
        for p in shuffled:
            if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 >= min_dist_m * min_dist_m for q in selected):
                selected.append(p)
            if len(selected) >= max_samples:
                break
        return selected

    def _space_fill(self, points: list[tuple[float, float]], count: int) -> list[tuple[float, float]]:
        # Prefer lower density cells (more remaining space)
        scored = []
        for x, y in points:
            gx, gy = self.env.world_to_grid(x, y)
            score = 1.0 - float(self.env.state.density_map[gy, gx])
            scored.append((score, (x, y)))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [p for _, p in scored[:count]]

    def _adaptive_clusters(self, points: list[tuple[float, float]], k: int) -> list[tuple[float, float]]:
        if len(points) <= k:
            return points
        pts = np.array(points, dtype=np.float64)
        seeds = pts[self.rnd.sample(range(len(pts)), k)]
        for _ in range(6):
            d = np.linalg.norm(pts[:, None, :] - seeds[None, :, :], axis=2)
            labels = np.argmin(d, axis=1)
            new_seeds = []
            for i in range(k):
                cluster = pts[labels == i]
                if cluster.size == 0:
                    new_seeds.append(seeds[i])
                else:
                    new_seeds.append(np.mean(cluster, axis=0))
            seeds = np.array(new_seeds)
        return [(float(c[0]), float(c[1])) for c in seeds]
