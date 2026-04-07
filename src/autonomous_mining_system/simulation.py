from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass

import numpy as np

from .baseline import run_baseline_spot_point
from .collision_avoidance import CollisionAvoidance
from .config import SimulationConfig, Weights
from .coordination import CoordinationManager
from .environment import DumpEnvironment
from .geometry import random_irregular_polygon, sample_point_in_polygon
from .models import DumpEvent, StepMetrics, TruckMode, TruckSpec, TruckState
from .optimizer import RLPlacementPolicy
from .path_planner import PathPlanner
from .planner import DumpPlanner
from .truck_agent import TruckAgent, build_initial_state, generate_mixed_fleet


@dataclass
class SimulationResult:
    summary: dict
    metrics: list[StepMetrics]
    dump_events: list[DumpEvent]
    path_traces: list[dict]
    truck_history: list[dict[str, tuple[float, float, str]]]
    polygon_vertices: list[tuple[float, float]]
    environment: DumpEnvironment
    baseline: dict


class MiningSimulation:
    def __init__(self, cfg: SimulationConfig, weights: Weights) -> None:
        self.cfg = cfg
        self.weights = weights
        self.runtime_seed = int((cfg.seed * 1_000_003) ^ (time.time_ns() & 0xFFFFFFFF))
        self.rnd = random.Random(self.runtime_seed)

        self.polygon = random_irregular_polygon(cfg, self.rnd)
        self.env = DumpEnvironment(cfg, self.polygon)
        self.path_planner = PathPlanner(self.env, self.rnd)
        self.rl_policy = RLPlacementPolicy() if cfg.enable_rl_policy else None
        self.dump_planner = DumpPlanner(self.env, self.path_planner, weights, self.rnd, self.rl_policy)
        self.coordinator = CoordinationManager(self.env)
        self.collision = CollisionAvoidance(self.env)

        specs = generate_mixed_fleet(cfg.truck_count, self.rnd)
        self.specs: dict[str, TruckSpec] = {s.truck_id: s for s in specs}

        self.agents: dict[str, TruckAgent] = {}
        for spec in specs:
            xy = sample_point_in_polygon(self.polygon, self.rnd)
            state = build_initial_state(spec, xy, self.rnd)
            self.agents[spec.truck_id] = TruckAgent(spec=spec, state=state)

        self.metrics: list[StepMetrics] = []
        self.dump_events: list[DumpEvent] = []
        self.path_traces: list[dict] = []
        self.truck_history: list[dict[str, tuple[float, float, str]]] = []
        self.time_s = 0.0
        self.deadlock_count = 0
        self.total_collisions = 0
        self.deadlock_cooldown_until: dict[str, float] = {}

    def run(self) -> SimulationResult:
        steps = int(self.cfg.duration_s / self.cfg.dt_s)
        planning_interval = max(1, int(self.cfg.planning_interval_steps))

        for step_idx in range(steps):
            if step_idx % planning_interval == 0:
                self._planning_phase()
            self._movement_phase()
            self._metrics_phase()
            self.time_s += self.cfg.dt_s

        baseline = run_baseline_spot_point(
            cfg=self.cfg,
            polygon_env=self.env,
            trucks=[a.state for a in self.agents.values()],
            specs=self.specs,
            rnd=self.rnd,
        )

        summary = self._build_summary(baseline)
        return SimulationResult(
            summary=summary,
            metrics=self.metrics,
            dump_events=self.dump_events,
            path_traces=self.path_traces,
            truck_history=self.truck_history,
            polygon_vertices=[(float(x), float(y)) for x, y in self.polygon.exterior.coords[:-1]],
            environment=self.env,
            baseline=baseline,
        )

    def _planning_phase(self) -> None:
        states = [agent.state for agent in self.agents.values()]
        eligible_states = [
            s for s in states if self.time_s >= self.deadlock_cooldown_until.get(s.truck_id, 0.0)
        ]
        dynamic_blocked = self.collision.dynamic_blocked_cells([s for s in states if s.mode == TruckMode.MOVING], radius_m=4.5)
        proposed_tasks = self.dump_planner.allocate_tasks(eligible_states, self.specs, dynamic_blocked=dynamic_blocked)
        if not proposed_tasks:
            return

        # Priority allocation for mixed fleet.
        priority = self.coordinator.priority_queue(eligible_states, current_time_s=self.time_s)
        priority_rank = {truck_id: rank for rank, (_, truck_id) in enumerate(priority)}
        proposed_tasks.sort(key=lambda t: priority_rank.get(t.truck_id, 1_000_000))
        proposed_tasks = proposed_tasks[: self.cfg.max_concurrent_dumpers]

        accepted, blockers_map, reservations = self.coordinator.reserve_task_paths(
            proposed_tasks,
            current_time_s=self.time_s,
            horizon_s=self.cfg.reservation_horizon_s,
        )
        blocked_by_deadlock = self.coordinator.resolve_deadlocks()
        self.deadlock_count += len(blocked_by_deadlock)

        accepted_ids = {t.truck_id for t in accepted if t.truck_id not in blocked_by_deadlock}
        for task in accepted:
            if task.truck_id in blocked_by_deadlock:
                continue
            agent = self.agents[task.truck_id]
            agent.assign_task(task)
            self.path_traces.append(
                {
                    "time_s": self.time_s,
                    "truck_id": task.truck_id,
                    "path": list(task.planned_path),
                }
            )

        for truck_id, blockers in blockers_map.items():
            agent = self.agents[truck_id]
            if truck_id not in accepted_ids and agent.state.mode == TruckMode.IDLE:
                agent.state.mode = TruckMode.WAITING
                agent.state.waiting_since_s = self.time_s
                # Light-weight conflict resolution by task reset if waiting too long.
                if len(blockers) == 0:
                    agent.state.waiting_since_s = self.time_s

        # deadlock recovery: release blocked trucks back to idle for re-plan.
        for truck_id in blocked_by_deadlock:
            agent = self.agents.get(truck_id)
            if agent is None:
                continue
            agent.clear_task()
            agent.state.mode = TruckMode.WAITING
            agent.state.waiting_since_s = self.time_s
            self.deadlock_cooldown_until[truck_id] = self.time_s + self.cfg.deadlock_cooldown_s

        # Track reservation windows on trucks for visualization/debug.
        res_by_truck = {r.truck_id: r for r in reservations}
        for t in accepted:
            r = res_by_truck.get(t.truck_id)
            if r is not None:
                t.planned_arrival_s = r.t_end

    def _movement_phase(self) -> None:
        all_states = [a.state for a in self.agents.values()]
        for agent in self.agents.values():
            speed_scale = self.collision.speed_scale_for_truck(agent.state, all_states)
            dump_done = agent.step(self.cfg.dt_s, speed_scale=speed_scale)

            if dump_done:
                self.env.apply_dump(agent.state.x_m, agent.state.y_m, agent.state.payload_tons)
                density_after = self.env.packing_density()
                self.dump_events.append(
                    DumpEvent(
                        time_s=self.time_s,
                        truck_id=agent.state.truck_id,
                        x_m=agent.state.x_m,
                        y_m=agent.state.y_m,
                        payload_tons=agent.state.payload_tons,
                        density_after_dump=density_after,
                    )
                )
                # Refill payload for next cycle.
                agent.state.payload_tons = agent.spec.payload_capacity_tons * self.rnd.uniform(0.62, 1.0)
                agent.clear_task()

            if agent.state.mode == TruckMode.WAITING:
                if self.time_s - agent.state.waiting_since_s > self.cfg.deadlock_timeout_s:
                    self.deadlock_count += 1
                    agent.clear_task()
                    agent.state.mode = TruckMode.IDLE
                    self.deadlock_cooldown_until[agent.state.truck_id] = self.time_s + self.cfg.deadlock_cooldown_s

        self._enforce_separation(min_sep_m=3.8)
        collisions = self.collision.count_collisions([a.state for a in self.agents.values()])
        self.total_collisions += collisions

    def _enforce_separation(self, min_sep_m: float) -> None:
        states = [a.state for a in self.agents.values()]

        # Multi-pass pair separation correction.
        for _ in range(3):
            n = len(states)
            for i in range(n):
                for j in range(i + 1, n):
                    a = states[i]
                    b = states[j]
                    dx = b.x_m - a.x_m
                    dy = b.y_m - a.y_m
                    d = (dx * dx + dy * dy) ** 0.5
                    if d >= min_sep_m:
                        continue
                    if d < 1e-6:
                        dx, dy, d = 1.0, 0.0, 1.0
                    ux, uy = dx / d, dy / d
                    shift = 0.5 * (min_sep_m - d)

                    asp = self.specs[a.truck_id]
                    bsp = self.specs[b.truck_id]
                    ax_new = a.x_m - ux * shift
                    ay_new = a.y_m - uy * shift
                    bx_new = b.x_m + ux * shift
                    by_new = b.y_m + uy * shift

                    moved_a = False
                    moved_b = False
                    if self.env.truck_fully_inside(asp, ax_new, ay_new):
                        a.x_m, a.y_m = ax_new, ay_new
                        moved_a = True
                    if self.env.truck_fully_inside(bsp, bx_new, by_new):
                        b.x_m, b.y_m = bx_new, by_new
                        moved_b = True

                    # If symmetric move is impossible for one side, try pushing the other side further.
                    if not moved_a:
                        ax_new2 = a.x_m - ux * (2.0 * shift)
                        ay_new2 = a.y_m - uy * (2.0 * shift)
                        if self.env.truck_fully_inside(asp, ax_new2, ay_new2):
                            a.x_m, a.y_m = ax_new2, ay_new2
                            moved_a = True
                    if not moved_b:
                        bx_new2 = b.x_m + ux * (2.0 * shift)
                        by_new2 = b.y_m + uy * (2.0 * shift)
                        if self.env.truck_fully_inside(bsp, bx_new2, by_new2):
                            b.x_m, b.y_m = bx_new2, by_new2
                            moved_b = True

                    if not moved_a:
                        a.mode = TruckMode.WAITING
                    if not moved_b:
                        b.mode = TruckMode.WAITING

        # Final fallback: if still too close, snap to nearest local safe positions.
        for state in states:
            others = [o for o in states if o.truck_id != state.truck_id]
            if not any(math.hypot(state.x_m - o.x_m, state.y_m - o.y_m) < min_sep_m for o in others):
                continue

            spec = self.specs[state.truck_id]
            safe = self._find_nearest_safe_position(state, spec, others, min_sep_m)
            if safe is None:
                state.mode = TruckMode.WAITING
                continue
            state.x_m, state.y_m = safe

    def _find_nearest_safe_position(
        self,
        state: TruckState,
        spec: TruckSpec,
        others: list[TruckState],
        min_sep_m: float,
    ) -> tuple[float, float] | None:
        # Local radial search for a valid, non-conflicting position.
        if self.env.truck_fully_inside(spec, state.x_m, state.y_m):
            ok = True
            for o in others:
                if math.hypot(state.x_m - o.x_m, state.y_m - o.y_m) < min_sep_m:
                    ok = False
                    break
            if ok:
                return (state.x_m, state.y_m)

        for radius in np.linspace(0.8, 10.0, num=14):
            for ang in np.linspace(0.0, 2.0 * math.pi, num=20, endpoint=False):
                x = state.x_m + radius * math.cos(ang)
                y = state.y_m + radius * math.sin(ang)
                if not self.env.truck_fully_inside(spec, x, y):
                    continue
                ok = True
                for o in others:
                    if math.hypot(x - o.x_m, y - o.y_m) < min_sep_m:
                        ok = False
                        break
                if ok:
                    return (float(x), float(y))
        return None

    def _metrics_phase(self) -> None:
        density = self.env.packing_density()
        active = sum(1 for a in self.agents.values() if a.state.mode in (TruckMode.MOVING, TruckMode.DUMPING))
        pending = sum(1 for a in self.agents.values() if a.state.mode == TruckMode.WAITING)
        dumps = sum(a.state.dumps_completed for a in self.agents.values())
        collisions_step = self.collision.count_collisions([a.state for a in self.agents.values()])

        self.metrics.append(
            StepMetrics(
                time_s=self.time_s,
                packing_density=density,
                active_trucks=active,
                pending_trucks=pending,
                collision_count=collisions_step,
                deadlock_count=self.deadlock_count,
                dumps_completed=dumps,
            )
        )

        frame: dict[str, tuple[float, float, str]] = {}
        for agent in self.agents.values():
            frame[agent.state.truck_id] = (
                agent.state.x_m,
                agent.state.y_m,
                str(agent.state.mode.value),
            )
        self.truck_history.append(frame)

        if self.rl_policy and len(self.metrics) > 1:
            prev = self.metrics[-2]
            curr = self.metrics[-1]
            reward = (
                2.0 * (curr.packing_density - prev.packing_density)
                - 0.02 * (curr.collision_count - prev.collision_count)
                - 0.01 * max(0, curr.pending_trucks - prev.pending_trucks)
            )
            prev_state = self.rl_policy._state_key(prev.packing_density, self.env.available_area_ratio(), 0.6)
            next_state = self.rl_policy._state_key(curr.packing_density, self.env.available_area_ratio(), 0.6)
            self.rl_policy.update(prev_state, action=0, reward=reward, next_state=next_state)

    def _build_summary(self, baseline: dict) -> dict:
        final_density = self.metrics[-1].packing_density if self.metrics else 0.0
        total_dumps = sum(a.state.dumps_completed for a in self.agents.values())
        baseline_density = float(baseline.get("final_density", 0.0))
        efficiency_ratio = final_density / baseline_density if baseline_density > 1e-9 else 0.0
        return {
            "runtime_seed": self.runtime_seed,
            "duration_s": self.cfg.duration_s,
            "truck_count": self.cfg.truck_count,
            "random_polygon_vertices": [(float(x), float(y)) for x, y in self.polygon.exterior.coords[:-1]],
            "final_density_dynamic": final_density,
            "final_density_baseline": baseline_density,
            "efficiency_vs_baseline": efficiency_ratio,
            "total_dumps_dynamic": total_dumps,
            "total_dumps_baseline": int(baseline.get("dumps", 0)),
            "collision_count": int(self.total_collisions),
            "deadlock_count": int(self.deadlock_count),
        }

    def summary_json(self) -> str:
        return json.dumps(self._build_summary({"final_density": 0.0, "dumps": 0}), indent=2)
