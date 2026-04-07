from __future__ import annotations

import math
import random

import numpy as np
from shapely.geometry import Point, Polygon

from .config import GeoReference, SimulationConfig


def random_irregular_polygon(cfg: SimulationConfig, rnd: random.Random) -> Polygon:
    vertex_count = rnd.randint(cfg.random_polygon_vertices_min, cfg.random_polygon_vertices_max)
    cx = cfg.world_width_m * rnd.uniform(0.42, 0.58)
    cy = cfg.world_height_m * rnd.uniform(0.42, 0.58)
    base_radius = min(cfg.world_width_m, cfg.world_height_m) * rnd.uniform(0.26, 0.34)

    points: list[tuple[float, float]] = []
    for i in range(vertex_count):
        theta = (2.0 * math.pi * i / vertex_count) + rnd.uniform(-0.2, 0.2)
        radius = base_radius * rnd.uniform(0.78, 1.22)
        x = float(np.clip(cx + radius * math.cos(theta), 5.0, cfg.world_width_m - 5.0))
        y = float(np.clip(cy + radius * math.sin(theta), 5.0, cfg.world_height_m - 5.0))
        points.append((x, y))
    points.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))

    polygon = Polygon(points).buffer(0)
    if polygon.is_empty or not polygon.is_valid:
        # Fallback to centered rectangle-like polygon
        polygon = Polygon(
            [
                (cfg.world_width_m * 0.2, cfg.world_height_m * 0.2),
                (cfg.world_width_m * 0.8, cfg.world_height_m * 0.2),
                (cfg.world_width_m * 0.78, cfg.world_height_m * 0.78),
                (cfg.world_width_m * 0.25, cfg.world_height_m * 0.8),
            ]
        )
    return polygon


def sample_point_in_polygon(polygon: Polygon, rnd: random.Random) -> tuple[float, float]:
    min_x, min_y, max_x, max_y = polygon.bounds
    for _ in range(500):
        x = rnd.uniform(min_x, max_x)
        y = rnd.uniform(min_y, max_y)
        if polygon.contains(Point(x, y)):
            return x, y
    c = polygon.centroid
    return c.x, c.y


def meters_to_latlon(x_m: float, y_m: float, geo: GeoReference) -> tuple[float, float]:
    theta = math.radians(geo.rotation_deg)
    east = x_m * math.cos(theta) - y_m * math.sin(theta)
    north = x_m * math.sin(theta) + y_m * math.cos(theta)

    meters_per_deg_lat = 111_320.0
    lat = geo.origin_lat + (north / meters_per_deg_lat)
    meters_per_deg_lon = meters_per_deg_lat * math.cos(math.radians(geo.origin_lat))
    lon = geo.origin_lon if abs(meters_per_deg_lon) < 1e-9 else geo.origin_lon + (east / meters_per_deg_lon)
    return lat, lon


def clamp(v: float, low: float, high: float) -> float:
    return max(low, min(high, v))

