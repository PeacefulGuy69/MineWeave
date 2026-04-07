from __future__ import annotations

import math
import random

import numpy as np

from .models import DumpTask, TruckMode, TruckSpec, TruckState


class TruckAgent:
    def __init__(self, spec: TruckSpec, state: TruckState) -> None:
        self.spec = spec
        self.state = state
        self.current_task: DumpTask | None = None
        self.time_in_mode_s = 0.0

    def assign_task(self, task: DumpTask) -> None:
        self.current_task = task
        self.state.current_target = task.target_xy
        self.state.planned_path = list(task.planned_path)
        self.state.mode = TruckMode.MOVING
        self.time_in_mode_s = 0.0

    def clear_task(self) -> None:
        self.current_task = None
        self.state.current_target = None
        self.state.planned_path = []
        self.state.mode = TruckMode.IDLE
        self.time_in_mode_s = 0.0

    def needs_task(self) -> bool:
        return self.state.mode in (TruckMode.IDLE, TruckMode.WAITING)

    def step(self, dt_s: float, speed_scale: float = 1.0) -> bool:
        self.time_in_mode_s += dt_s
        dump_completed = False

        if self.state.mode == TruckMode.MOVING:
            dump_completed = self._step_moving(dt_s, speed_scale=speed_scale)
        elif self.state.mode == TruckMode.DUMPING:
            if self.time_in_mode_s >= 3.0:
                dump_completed = True
                self.state.mode = TruckMode.IDLE
                self.state.dumps_completed += 1
                self.time_in_mode_s = 0.0
        elif self.state.mode == TruckMode.WAITING:
            self.state.waiting_since_s += dt_s

        return dump_completed

    def _step_moving(self, dt_s: float, speed_scale: float) -> bool:
        if len(self.state.planned_path) == 0:
            self.state.mode = TruckMode.WAITING
            return False

        target_x, target_y = self.state.planned_path[0]
        dx = target_x - self.state.x_m
        dy = target_y - self.state.y_m
        dist = math.hypot(dx, dy)
        step_len = min(self.spec.max_speed_mps * speed_scale * dt_s, max(0.0, dist))

        if dist <= 1e-6:
            self.state.planned_path.pop(0)
            if len(self.state.planned_path) == 0:
                self.state.mode = TruckMode.DUMPING
                self.time_in_mode_s = 0.0
            return False

        self.state.heading_rad = math.atan2(dy, dx)
        self.state.x_m += dx / dist * step_len
        self.state.y_m += dy / dist * step_len
        self.state.speed_mps = self.spec.max_speed_mps * speed_scale

        if math.hypot(target_x - self.state.x_m, target_y - self.state.y_m) < 1.0:
            self.state.planned_path.pop(0)
            if len(self.state.planned_path) == 0:
                self.state.mode = TruckMode.DUMPING
                self.time_in_mode_s = 0.0
        return False


def generate_mixed_fleet(count: int, rnd: random.Random) -> list[TruckSpec]:
    specs: list[TruckSpec] = []
    for i in range(count):
        # Blend of small and large haul trucks.
        scale = rnd.uniform(0.85, 1.25)
        spec = TruckSpec(
            truck_id=f"T{i+1:02d}",
            length_m=8.0 * scale,
            width_m=3.8 * scale,
            max_speed_mps=rnd.uniform(4.0, 6.8),
            turn_radius_m=rnd.uniform(7.0, 12.5) * scale,
            payload_capacity_tons=rnd.uniform(28.0, 55.0),
        )
        specs.append(spec)
    return specs


def build_initial_state(spec: TruckSpec, xy: tuple[float, float], rnd: random.Random) -> TruckState:
    return TruckState(
        truck_id=spec.truck_id,
        x_m=float(xy[0]),
        y_m=float(xy[1]),
        heading_rad=rnd.uniform(-np.pi, np.pi),
        speed_mps=0.0,
        payload_tons=spec.payload_capacity_tons * rnd.uniform(0.65, 1.0),
        mode=TruckMode.IDLE,
    )

