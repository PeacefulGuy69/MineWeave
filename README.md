# Autonomous Mining System (Option #2)

Dynamic multi-agent dump planning simulator for irregular mine dump polygons.

## Features
- Random irregular dump polygon generated every run.
- Mixed fleet (heterogeneous trucks) with turning-radius constraints.
- Global density map + occupancy + height map.
- Adaptive zone planner:
  - Voronoi-like partitioning
  - Poisson disk sampling
  - Space-filling heuristics
  - Adaptive clustering
- Multi-agent coordination:
  - Priority queues
  - Reservation-based path scheduling
  - Deadlock detection / recovery
- Path planning:
  - A* (primary)
  - RRT* fallback
- Collision avoidance:
  - Dynamic obstacle blocking
  - Velocity obstacle-inspired speed scaling
- Packing optimization:
  - Greedy task assignment
  - Simulated annealing refinement
  - Optional tabular RL placement bias
- Visualization outputs:
  - Dump map with polygon, paths, trucks, events, and lat/lon labels
  - Density-over-time chart
  - Efficiency vs baseline chart
  - Motion frame sequence (moving trucks)

## Install
```powershell
cd "C:\Users\anshu\Desktop\Hackathon\Caterpillar"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
```

## Run
```powershell
ams-run --seed 42 --trucks 12 --duration 420 --dt 1.0
```

Optional:
```powershell
ams-run --seed 99 --trucks 20 --duration 600 --dt 1.0 --disable-rl --output-dir outputs/run_20_trucks
```

## GUI Run
```powershell
ams-gui --seed 42 --trucks 12 --duration 240 --dt 1.0 --planning-interval 2
```

Headless export only:
```powershell
ams-gui --seed 42 --trucks 12 --duration 240 --planning-interval 2 --no-show --output-dir outputs/run_gui_headless
```

Faster interactive check:
```powershell
ams-gui --seed 42 --trucks 8 --duration 60 --planning-interval 2
```

## Artifacts
Each run writes:
- `dump_map_snapshot.png`
- `packing_density_over_time.png`
- `efficiency_vs_baseline.png`
- `motion_frames/overview/frame_*.png`
- `motion_frames/truck_paths/frame_*.png`
- `motion_frames/dump_spots/frame_*.png`
- `dump_events_latlon.csv`
- `summary.json`
- `run_data_report.txt`

## Modules
- `environment.py`: polygon geometry + occupancy/height/density maps
- `planner.py`: adaptive zone generation + candidate scoring + allocation
- `coordination.py`: reservations + priority + deadlock handling
- `path_planner.py`: A* and RRT* path planning
- `collision_avoidance.py`: dynamic obstacle and speed control
- `simulation.py`: full multi-agent loop
- `visualization.py`: map and metric plots
- `run_simulation.py`: runner entrypoint
- `gui.py`: interactive GUI animation runner

## Submission Docs
- `docs/submission/architecture_diagram.md`
- `docs/submission/flowchart.md`
- `docs/submission/ppt_narrative.md`
- `docs/submission/pseudocode_and_api.md`
