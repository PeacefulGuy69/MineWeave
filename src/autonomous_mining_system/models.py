from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class TruckMode(str, Enum):
    IDLE = "idle"
    MOVING = "moving"
    DUMPING = "dumping"
    WAITING = "waiting"


@dataclass
class TruckSpec:
    truck_id: str
    length_m: float
    width_m: float
    max_speed_mps: float
    turn_radius_m: float
    payload_capacity_tons: float


@dataclass
class TruckState:
    truck_id: str
    x_m: float
    y_m: float
    heading_rad: float
    speed_mps: float
    payload_tons: float
    mode: TruckMode = TruckMode.IDLE
    planned_path: list[tuple[float, float]] = field(default_factory=list)
    current_target: tuple[float, float] | None = None
    waiting_since_s: float = 0.0
    dumps_completed: int = 0


@dataclass
class DumpTask:
    truck_id: str
    target_xy: tuple[float, float]
    score: float
    zone_id: int
    planned_path: list[tuple[float, float]] = field(default_factory=list)
    planned_arrival_s: float = 0.0


@dataclass
class Reservation:
    truck_id: str
    cells: list[tuple[int, int]]
    t_start: float
    t_end: float


@dataclass
class DumpEvent:
    time_s: float
    truck_id: str
    x_m: float
    y_m: float
    payload_tons: float
    density_after_dump: float


@dataclass
class StepMetrics:
    time_s: float
    packing_density: float
    active_trucks: int
    pending_trucks: int
    collision_count: int
    deadlock_count: int
    dumps_completed: int


@dataclass
class SimulationArtifacts:
    output_dir: str
    snapshot_path: str
    density_curve_path: str
    efficiency_curve_path: str
    motion_frames_dir: str
    events_csv_path: str
    summary_json_path: str
    run_report_path: str = ""


@dataclass
class EnvironmentState:
    occupancy: np.ndarray
    height_map: np.ndarray
    density_map: np.ndarray
