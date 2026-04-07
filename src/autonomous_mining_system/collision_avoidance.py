from __future__ import annotations

import math

from .environment import DumpEnvironment
from .models import TruckMode, TruckState


class CollisionAvoidance:
    def __init__(self, env: DumpEnvironment) -> None:
        self.env = env

    def dynamic_blocked_cells(self, trucks: list[TruckState], radius_m: float = 5.0) -> set[tuple[int, int]]:
        blocked: set[tuple[int, int]] = set()
        rad_cells = max(1, int(radius_m / self.env.cfg.grid_resolution_m))
        for t in trucks:
            gx, gy = self.env.world_to_grid(t.x_m, t.y_m)
            for yy in range(gy - rad_cells, gy + rad_cells + 1):
                for xx in range(gx - rad_cells, gx + rad_cells + 1):
                    if (xx - gx) ** 2 + (yy - gy) ** 2 <= rad_cells * rad_cells:
                        blocked.add((xx, yy))
        return blocked

    def speed_scale_for_truck(self, truck: TruckState, all_trucks: list[TruckState]) -> float:
        # Velocity obstacle-inspired guard: slow down when close and converging.
        if truck.mode != TruckMode.MOVING:
            return 1.0
        min_dist = 1e9
        for other in all_trucks:
            if other.truck_id == truck.truck_id:
                continue
            d = math.hypot(truck.x_m - other.x_m, truck.y_m - other.y_m)
            min_dist = min(min_dist, d)
        if min_dist < 6.0:
            return 0.20
        if min_dist < 10.0:
            return 0.45
        if min_dist < 14.0:
            return 0.65
        return 1.0

    def count_collisions(self, trucks: list[TruckState], collision_distance_m: float = 3.4) -> int:
        collisions = 0
        n = len(trucks)
        for i in range(n):
            for j in range(i + 1, n):
                d = math.hypot(trucks[i].x_m - trucks[j].x_m, trucks[i].y_m - trucks[j].y_m)
                if d < collision_distance_m:
                    collisions += 1
        return collisions
