from __future__ import annotations

import heapq
import math
import random

import numpy as np
from shapely.geometry import LineString

from .environment import DumpEnvironment
from .models import TruckSpec, TruckState


class PathPlanner:
    def __init__(self, env: DumpEnvironment, rnd: random.Random) -> None:
        self.env = env
        self.rnd = rnd

    def plan(
        self,
        truck: TruckState,
        spec: TruckSpec,
        goal_xy: tuple[float, float],
        dynamic_blocked: set[tuple[int, int]] | None = None,
    ) -> list[tuple[float, float]]:
        path = self.astar_plan(truck, spec, goal_xy, dynamic_blocked=dynamic_blocked)
        if path:
            return path
        return self.rrt_star_plan(truck, spec, goal_xy, dynamic_blocked=dynamic_blocked)

    def astar_plan(
        self,
        truck: TruckState,
        spec: TruckSpec,
        goal_xy: tuple[float, float],
        dynamic_blocked: set[tuple[int, int]] | None = None,
    ) -> list[tuple[float, float]]:
        start = self.env.world_to_grid(truck.x_m, truck.y_m)
        goal = self.env.world_to_grid(goal_xy[0], goal_xy[1])
        blocked = dynamic_blocked or set()

        if self.env.cell_blocked(*goal):
            return []

        headings = 16
        start_heading_bin = int(((truck.heading_rad + math.pi) / (2.0 * math.pi)) * headings) % headings
        start_state = (start[0], start[1], start_heading_bin)

        g_cost: dict[tuple[int, int, int], float] = {start_state: 0.0}
        came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        queue: list[tuple[float, tuple[int, int, int]]] = []
        heapq.heappush(queue, (0.0, start_state))
        visited: set[tuple[int, int, int]] = set()

        move_dirs = [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (-1, -1),
            (1, -1),
            (-1, 1),
        ]
        cell_size = self.env.cfg.grid_resolution_m
        min_turn_cells = max(1.0, spec.turn_radius_m / cell_size)

        while queue:
            _, current = heapq.heappop(queue)
            if current in visited:
                continue
            visited.add(current)
            cx, cy, ch = current
            if (cx, cy) == goal:
                return self._reconstruct_world_path(came_from, current)

            for dx, dy in move_dirs:
                nx, ny = cx + dx, cy + dy
                if (nx, ny) in blocked or self.env.cell_blocked(nx, ny):
                    continue
                next_heading = self._dir_to_heading_bin(dx, dy, headings)

                # Turn penalty approximates turning radius and operational constraints.
                turn_steps = self._heading_distance(ch, next_heading, headings)
                turn_penalty = (turn_steps / headings) * (2.4 * min_turn_cells)

                step_cost = cell_size * (math.sqrt(2.0) if dx != 0 and dy != 0 else 1.0)
                ng = g_cost[current] + step_cost + turn_penalty
                nxt = (nx, ny, next_heading)
                if ng >= g_cost.get(nxt, 1e18):
                    continue

                g_cost[nxt] = ng
                came_from[nxt] = current
                hx = (goal[0] - nx) * cell_size
                hy = (goal[1] - ny) * cell_size
                h = math.hypot(hx, hy)
                f = ng + h
                heapq.heappush(queue, (f, nxt))

        return []

    def rrt_star_plan(
        self,
        truck: TruckState,
        spec: TruckSpec,
        goal_xy: tuple[float, float],
        dynamic_blocked: set[tuple[int, int]] | None = None,
    ) -> list[tuple[float, float]]:
        _ = spec
        blocked = dynamic_blocked or set()
        start = np.array([truck.x_m, truck.y_m], dtype=np.float64)
        goal = np.array([goal_xy[0], goal_xy[1]], dtype=np.float64)
        nodes = [start]
        parent = {0: -1}

        def valid_segment(a: np.ndarray, b: np.ndarray) -> bool:
            line = LineString([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))])
            if not self.env.polygon.contains(line):
                return False
            steps = max(2, int(line.length / self.env.cfg.grid_resolution_m))
            for i in range(steps + 1):
                p = line.interpolate(i / steps, normalized=True)
                gx, gy = self.env.world_to_grid(p.x, p.y)
                if (gx, gy) in blocked or self.env.cell_blocked(gx, gy):
                    return False
            return True

        for _ in range(500):
            if self.rnd.random() < 0.2:
                sample = goal
            else:
                min_x, min_y, max_x, max_y = self.env.polygon.bounds
                sample = np.array(
                    [self.rnd.uniform(min_x, max_x), self.rnd.uniform(min_y, max_y)],
                    dtype=np.float64,
                )
            dists = [np.linalg.norm(n - sample) for n in nodes]
            nearest_idx = int(np.argmin(dists))
            nearest = nodes[nearest_idx]
            direction = sample - nearest
            norm = float(np.linalg.norm(direction))
            if norm < 1e-6:
                continue
            step = min(8.0, norm)
            new_node = nearest + direction / norm * step
            if not self.env.in_polygon(float(new_node[0]), float(new_node[1])):
                continue
            if not valid_segment(nearest, new_node):
                continue

            nodes.append(new_node)
            new_idx = len(nodes) - 1
            parent[new_idx] = nearest_idx
            if np.linalg.norm(new_node - goal) < 8.0 and valid_segment(new_node, goal):
                nodes.append(goal)
                goal_idx = len(nodes) - 1
                parent[goal_idx] = new_idx
                # reconstruct
                path: list[tuple[float, float]] = []
                idx = goal_idx
                while idx != -1:
                    node = nodes[idx]
                    path.append((float(node[0]), float(node[1])))
                    idx = parent[idx]
                path.reverse()
                return self._smooth_path(path, blocked)
        return []

    def _smooth_path(self, path: list[tuple[float, float]], blocked: set[tuple[int, int]]) -> list[tuple[float, float]]:
        if len(path) <= 2:
            return path
        out = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            found = False
            while j > i + 1:
                if self._segment_clear(path[i], path[j], blocked):
                    out.append(path[j])
                    i = j
                    found = True
                    break
                j -= 1
            if not found:
                out.append(path[i + 1])
                i += 1
        return out

    def _segment_clear(self, a: tuple[float, float], b: tuple[float, float], blocked: set[tuple[int, int]]) -> bool:
        line = LineString([a, b])
        if not self.env.polygon.contains(line):
            return False
        steps = max(2, int(line.length / self.env.cfg.grid_resolution_m))
        for i in range(steps + 1):
            p = line.interpolate(i / steps, normalized=True)
            gx, gy = self.env.world_to_grid(p.x, p.y)
            if (gx, gy) in blocked or self.env.cell_blocked(gx, gy):
                return False
        return True

    @staticmethod
    def _heading_distance(a: int, b: int, bins: int) -> int:
        d = abs(a - b)
        return min(d, bins - d)

    @staticmethod
    def _dir_to_heading_bin(dx: int, dy: int, bins: int) -> int:
        theta = math.atan2(dy, dx)
        return int(((theta + math.pi) / (2.0 * math.pi)) * bins) % bins

    def _reconstruct_world_path(
        self,
        came_from: dict[tuple[int, int, int], tuple[int, int, int]],
        current: tuple[int, int, int],
    ) -> list[tuple[float, float]]:
        path_cells = [current]
        while current in came_from:
            current = came_from[current]
            path_cells.append(current)
        path_cells.reverse()
        return [self.env.grid_to_world(cx, cy) for cx, cy, _ in path_cells]


def path_length(path: list[tuple[float, float]]) -> float:
    if len(path) <= 1:
        return 0.0
    total = 0.0
    for i in range(1, len(path)):
        dx = path[i][0] - path[i - 1][0]
        dy = path[i][1] - path[i - 1][1]
        total += math.hypot(dx, dy)
    return total

