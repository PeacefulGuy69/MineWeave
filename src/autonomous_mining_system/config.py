from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GeoReference:
    origin_lat: float = 23.8145
    origin_lon: float = 86.4412
    rotation_deg: float = 0.0


@dataclass
class SimulationConfig:
    seed: int = 42
    duration_s: float = 420.0
    dt_s: float = 1.0
    truck_count: int = 12
    max_concurrent_dumpers: int = 6
    grid_resolution_m: float = 2.0
    world_width_m: float = 240.0
    world_height_m: float = 220.0
    random_polygon_vertices_min: int = 7
    random_polygon_vertices_max: int = 10
    poisson_radius_m: float = 8.0
    dump_spread_m: float = 4.0
    min_access_width_m: float = 9.0
    deadlock_timeout_s: float = 20.0
    deadlock_cooldown_s: float = 8.0
    reservation_horizon_s: float = 55.0
    reservation_cell_radius: int = 1
    planning_interval_steps: int = 2
    baseline_fixed_spacing_m: float = 14.0
    enable_rl_policy: bool = True
    output_dir: str = "outputs/latest_run"
    geo_reference: GeoReference = field(default_factory=GeoReference)


@dataclass
class Weights:
    w_remaining_space: float = 1.8
    w_travel_distance: float = 0.7
    w_path_risk: float = 1.1
    w_truck_size_fit: float = 0.8
    w_zone_balance: float = 0.9
    w_uncertainty: float = 0.5
