from __future__ import annotations

import math
import random

import numpy as np
from shapely.geometry import Point

from .config import SimulationConfig
from .environment import DumpEnvironment
from .models import TruckSpec, TruckState


def _build_fixed_spots(env: DumpEnvironment, spacing_m: float) -> list[tuple[float, float]]:
    min_x, min_y, max_x, max_y = env.polygon.bounds
    xs = np.arange(min_x, max_x + 0.1, spacing_m)
    ys = np.arange(min_y, max_y + 0.1, spacing_m)
    spots: list[tuple[float, float]] = []
    for j, y in enumerate(ys):
        offset = (spacing_m * 0.5) if (j % 2 == 1) else 0.0
        for x in xs:
            px = x + offset
            if env.polygon.contains(Point(px, y)):
                spots.append((float(px), float(y)))
    return spots


def run_baseline_spot_point(
    cfg: SimulationConfig,
    polygon_env: DumpEnvironment,
    trucks: list[TruckState],
    specs: dict[str, TruckSpec],
    rnd: random.Random,
) -> dict:
    # Clone environment state to keep baseline independent.
    env = DumpEnvironment(cfg, polygon_env.polygon)
    env.state.occupancy[:] = polygon_env.state.occupancy
    env.state.height_map[:] = polygon_env.state.height_map
    env.state.density_map[:] = polygon_env.state.density_map

    baseline_trucks = [TruckState(**vars(t)) for t in trucks]
    spots = _build_fixed_spots(env, cfg.baseline_fixed_spacing_m)
    if not spots:
        return {
            "density_curve": [],
            "final_density": 0.0,
            "dumps": 0,
        }

    occupied_spot_idx: set[int] = set()
    dumps = 0
    density_curve: list[float] = []
    t = 0.0
    while t < cfg.duration_s:
        for tr in baseline_trucks:
            # Choose the nearest free predefined spot.
            best_idx = -1
            best_dist = 1e18
            for i, s in enumerate(spots):
                if i in occupied_spot_idx:
                    continue
                d = math.hypot(s[0] - tr.x_m, s[1] - tr.y_m)
                if d < best_dist:
                    best_dist = d
                    best_idx = i
            if best_idx < 0:
                continue
            sx, sy = spots[best_idx]
            spec = specs[tr.truck_id]
            if not env.truck_fully_inside(spec, sx, sy):
                continue
            occupied_spot_idx.add(best_idx)
            env.apply_dump(sx, sy, tr.payload_tons)
            tr.x_m, tr.y_m = sx, sy
            tr.payload_tons = spec.payload_capacity_tons * rnd.uniform(0.65, 1.0)
            dumps += 1
        density_curve.append(env.packing_density())
        t += cfg.dt_s
    final_density = density_curve[-1] if density_curve else 0.0
    return {
        "density_curve": density_curve,
        "final_density": final_density,
        "dumps": dumps,
    }

