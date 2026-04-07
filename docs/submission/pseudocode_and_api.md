# Pseudocode + Module-Level API Design

## 1) End-to-end pseudocode

```text
function RUN_SIMULATION(cfg, weights):
    polygon <- random_irregular_polygon(cfg)
    env <- DumpEnvironment(cfg, polygon)
    path_planner <- PathPlanner(env)
    planner <- DumpPlanner(env, path_planner, weights, rl_policy)
    coordinator <- CoordinationManager(env)
    collision <- CollisionAvoidance(env)
    agents <- initialize_mixed_fleet(cfg.truck_count, polygon)

    for t in range(0, cfg.duration_s, cfg.dt_s):
        states <- collect(agent.state for agent in agents)
        blocked <- collision.dynamic_blocked_cells(moving_states(states))

        tasks <- planner.allocate_tasks(states, specs, blocked)
        tasks <- priority_sort(tasks, coordinator.priority_queue(states, t))
        tasks <- cap(tasks, cfg.max_concurrent_dumpers)

        accepted, blockers, reservations <- coordinator.reserve_task_paths(tasks, t, cfg.reservation_horizon_s)
        deadlocked <- coordinator.resolve_deadlocks()
        accepted <- accepted - deadlocked

        for task in accepted:
            agents[task.truck_id].assign_task(task)

        for agent in agents:
            speed_scale <- collision.speed_scale_for_truck(agent.state, states)
            dump_done <- agent.step(cfg.dt_s, speed_scale)
            if dump_done:
                env.apply_dump(agent.state.x_m, agent.state.y_m, agent.state.payload_tons)
                refill_payload(agent)
                agent.clear_task()

        enforce_minimum_separation(agents, env)
        metrics.append(compute_metrics(env, agents, collision))
        history.append(snapshot_states(agents))

    baseline <- run_baseline_spot_point(cfg, env, agents)
    summary <- build_summary(metrics, baseline)
    artifacts <- export_visuals_csv_json(summary, history, env)
    return summary, artifacts
```

## 2) Core APIs (directly implementable)

### Module 1 - environment.py

```python
class DumpEnvironment:
    def __init__(self, cfg: SimulationConfig, polygon: Polygon) -> None: ...
    def world_to_grid(self, x_m: float, y_m: float) -> tuple[int, int]: ...
    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]: ...
    def truck_fully_inside(self, spec: TruckSpec, x_m: float, y_m: float) -> bool: ...
    def apply_dump(self, x_m: float, y_m: float, payload_tons: float) -> None: ...
    def estimate_dump_blocks_access(self, x_m: float, y_m: float, spread_m: float) -> bool: ...
    def local_remaining_space_score(self, x_m: float, y_m: float, radius_m: float) -> float: ...
    def packing_density(self) -> float: ...
    def available_area_ratio(self) -> float: ...
```

### Module 2 - planner.py

```python
class DumpPlanner:
    def allocate_tasks(
        self,
        trucks: list[TruckState],
        specs: dict[str, TruckSpec],
        dynamic_blocked: set[tuple[int, int]],
    ) -> list[DumpTask]: ...
```

Internal planning primitives:

```python
def _voronoi_like_zones(self, trucks: list[TruckState]) -> dict[str, list[tuple[float, float]]]: ...
def _poisson_disk(self, points: list[tuple[float, float]], min_dist_m: float, max_samples: int) -> list[tuple[float, float]]: ...
def _adaptive_clusters(self, points: list[tuple[float, float]], k: int) -> list[tuple[float, float]]: ...
def _space_fill(self, points: list[tuple[float, float]], count: int) -> list[tuple[float, float]]: ...
def _score_candidate(self, truck: TruckState, spec: TruckSpec, pt: tuple[float, float], zone_points: list[tuple[float, float]], path: list[tuple[float, float]]) -> float: ...
```

### Module 3 - coordination.py

```python
class CoordinationManager:
    def priority_queue(self, states: list[TruckState], current_time_s: float) -> list[tuple[float, str]]: ...
    def reserve_task_paths(
        self,
        tasks: list[DumpTask],
        current_time_s: float,
        horizon_s: float,
    ) -> tuple[list[DumpTask], dict[str, list[str]], list[Reservation]]: ...
    def resolve_deadlocks(self) -> set[str]: ...
```

### Module 4 - path_planner.py

```python
class PathPlanner:
    def plan(
        self,
        truck: TruckState,
        spec: TruckSpec,
        target_xy: tuple[float, float],
        dynamic_blocked: set[tuple[int, int]],
    ) -> list[tuple[float, float]]: ...
```

### Module 5 - collision_avoidance.py

```python
class CollisionAvoidance:
    def dynamic_blocked_cells(self, moving_trucks: list[TruckState], radius_m: float) -> set[tuple[int, int]]: ...
    def speed_scale_for_truck(self, truck: TruckState, all_trucks: list[TruckState]) -> float: ...
    def count_collisions(self, all_trucks: list[TruckState]) -> int: ...
```

### Module 6 - optimizer.py

```python
def greedy_assign(score_table: dict[str, list[CandidateScore]]) -> dict[str, int]: ...
def simulated_annealing_refine(
    initial_solution: dict[str, int],
    score_table: dict[str, list[CandidateScore]],
    objective_fn: Callable[[dict[str, int]], float],
    rnd: random.Random,
    iterations: int,
) -> dict[str, int]: ...

class RLPlacementPolicy:
    def choose_rank(self, density: float, free_ratio: float, size_norm: float, candidate_count: int) -> int: ...
    def update(self, state_key: tuple[int, int, int], action: int, reward: float, next_state: tuple[int, int, int]) -> None: ...
```

### Simulation orchestration - simulation.py / run_simulation.py / gui.py

```python
class MiningSimulation:
    def run(self) -> SimulationResult: ...

def run(cfg: SimulationConfig, weights: Weights) -> tuple[dict, SimulationArtifacts]: ...
def main() -> int: ...
```

## 3) Data Contracts

```python
@dataclass
class TruckState:
    truck_id: str
    x_m: float
    y_m: float
    heading_rad: float
    speed_mps: float
    payload_tons: float
    mode: TruckMode
    planned_path: list[tuple[float, float]]
    current_target: tuple[float, float] | None
    waiting_since_s: float
    dumps_completed: int
```

```python
@dataclass
class DumpTask:
    truck_id: str
    target_xy: tuple[float, float]
    score: float
    zone_id: int
    planned_path: list[tuple[float, float]]
    planned_arrival_s: float
```

```python
@dataclass
class SimulationArtifacts:
    output_dir: str
    snapshot_path: str
    density_curve_path: str
    efficiency_curve_path: str
    motion_frames_dir: str
    events_csv_path: str
    summary_json_path: str
```

## 4) KPI Computation

```text
packing_density = mean(density_map over inside_polygon_cells)
efficiency_vs_baseline = final_density_dynamic / max(final_density_baseline, epsilon)
throughput = total_dumps_dynamic / duration_s
safety = (collision_count == 0) and (deadlock_count == 0)
```

