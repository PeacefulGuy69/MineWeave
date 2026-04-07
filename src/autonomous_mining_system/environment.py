from __future__ import annotations

from collections import deque

import numpy as np
from shapely.geometry import Point, Polygon

from .config import SimulationConfig
from .models import EnvironmentState, TruckSpec


class DumpEnvironment:
    def __init__(self, cfg: SimulationConfig, polygon: Polygon) -> None:
        self.cfg = cfg
        self.polygon = polygon
        self.grid_w = int(np.ceil(cfg.world_width_m / cfg.grid_resolution_m))
        self.grid_h = int(np.ceil(cfg.world_height_m / cfg.grid_resolution_m))
        self.state = EnvironmentState(
            occupancy=np.zeros((self.grid_h, self.grid_w), dtype=np.float32),
            height_map=np.zeros((self.grid_h, self.grid_w), dtype=np.float32),
            density_map=np.zeros((self.grid_h, self.grid_w), dtype=np.float32),
        )
        self.inside_mask = self._compute_inside_mask()

    def _compute_inside_mask(self) -> np.ndarray:
        mask = np.zeros((self.grid_h, self.grid_w), dtype=bool)
        for gy in range(self.grid_h):
            for gx in range(self.grid_w):
                x, y = self.grid_to_world(gx, gy)
                mask[gy, gx] = self.polygon.contains(Point(x, y))
        return mask

    def world_to_grid(self, x_m: float, y_m: float) -> tuple[int, int]:
        gx = int(np.clip(x_m / self.cfg.grid_resolution_m, 0, self.grid_w - 1))
        gy = int(np.clip(y_m / self.cfg.grid_resolution_m, 0, self.grid_h - 1))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        x = (gx + 0.5) * self.cfg.grid_resolution_m
        y = (gy + 0.5) * self.cfg.grid_resolution_m
        return x, y

    def in_polygon(self, x_m: float, y_m: float) -> bool:
        return self.polygon.contains(Point(x_m, y_m))

    def truck_fully_inside(self, spec: TruckSpec, x_m: float, y_m: float) -> bool:
        # Conservative circular footprint approximation using half diagonal.
        r = (spec.length_m ** 2 + spec.width_m ** 2) ** 0.5 * 0.5
        footprint = Point(x_m, y_m).buffer(r)
        return self.polygon.contains(footprint)

    def cell_blocked(self, gx: int, gy: int) -> bool:
        if gx < 0 or gy < 0 or gx >= self.grid_w or gy >= self.grid_h:
            return True
        if not self.inside_mask[gy, gx]:
            return True
        return self.state.occupancy[gy, gx] >= 0.82

    def traversable_grid(self) -> np.ndarray:
        traversable = self.inside_mask.copy()
        traversable[self.state.occupancy >= 0.82] = False
        return traversable

    def apply_dump(self, x_m: float, y_m: float, payload_tons: float) -> None:
        gx, gy = self.world_to_grid(x_m, y_m)
        spread_cells = max(1, int(self.cfg.dump_spread_m / self.cfg.grid_resolution_m))
        intensity = payload_tons / 40.0

        for yy in range(max(0, gy - 3 * spread_cells), min(self.grid_h, gy + 3 * spread_cells + 1)):
            for xx in range(max(0, gx - 3 * spread_cells), min(self.grid_w, gx + 3 * spread_cells + 1)):
                if not self.inside_mask[yy, xx]:
                    continue
                dx = xx - gx
                dy = yy - gy
                dist2 = dx * dx + dy * dy
                sigma2 = max(1.0, float(spread_cells * spread_cells))
                w = np.exp(-dist2 / (2.0 * sigma2))
                self.state.height_map[yy, xx] += float(intensity * w * 0.35)
                self.state.density_map[yy, xx] = float(np.clip(self.state.density_map[yy, xx] + w * 0.08, 0.0, 1.0))
                self.state.occupancy[yy, xx] = float(np.clip(self.state.height_map[yy, xx] / 2.2, 0.0, 1.0))

    def local_remaining_space_score(self, x_m: float, y_m: float, radius_m: float) -> float:
        gx, gy = self.world_to_grid(x_m, y_m)
        rad = max(1, int(radius_m / self.cfg.grid_resolution_m))
        vals: list[float] = []
        for yy in range(max(0, gy - rad), min(self.grid_h, gy + rad + 1)):
            for xx in range(max(0, gx - rad), min(self.grid_w, gx + rad + 1)):
                if not self.inside_mask[yy, xx]:
                    continue
                vals.append(1.0 - float(self.state.density_map[yy, xx]))
        if not vals:
            return 0.0
        return float(np.mean(vals))

    def estimate_dump_blocks_access(self, x_m: float, y_m: float, spread_m: float) -> bool:
        # Simulate candidate pile and verify free-space connectivity remains mostly intact.
        sim_occ = self.state.occupancy.copy()
        gx, gy = self.world_to_grid(x_m, y_m)
        rad = max(1, int(spread_m / self.cfg.grid_resolution_m))
        for yy in range(max(0, gy - rad), min(self.grid_h, gy + rad + 1)):
            for xx in range(max(0, gx - rad), min(self.grid_w, gx + rad + 1)):
                if (xx - gx) ** 2 + (yy - gy) ** 2 <= rad * rad and self.inside_mask[yy, xx]:
                    sim_occ[yy, xx] = 1.0

        base = self._largest_connected_ratio(self.traversable_grid())
        new_traversable = self.inside_mask.copy()
        new_traversable[sim_occ >= 0.82] = False
        after = self._largest_connected_ratio(new_traversable)
        return after < max(0.55, base - 0.22)

    def _largest_connected_ratio(self, traversable: np.ndarray) -> float:
        total = int(np.sum(traversable))
        if total == 0:
            return 0.0
        seen = np.zeros_like(traversable, dtype=bool)

        def neighbors(cx: int, cy: int):
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.grid_w and 0 <= ny < self.grid_h:
                    yield nx, ny

        best = 0
        for gy in range(self.grid_h):
            for gx in range(self.grid_w):
                if not traversable[gy, gx] or seen[gy, gx]:
                    continue
                q: deque[tuple[int, int]] = deque([(gx, gy)])
                seen[gy, gx] = True
                size = 0
                while q:
                    cx, cy = q.popleft()
                    size += 1
                    for nx, ny in neighbors(cx, cy):
                        if traversable[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            q.append((nx, ny))
                best = max(best, size)
        return best / total

    def packing_density(self) -> float:
        vals = self.state.density_map[self.inside_mask]
        if vals.size == 0:
            return 0.0
        return float(np.mean(vals))

    def available_area_ratio(self) -> float:
        traversable = self.traversable_grid()
        inside = np.sum(self.inside_mask)
        if inside == 0:
            return 0.0
        return float(np.sum(traversable) / inside)

