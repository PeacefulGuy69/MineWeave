# PPT Narrative - Optimal Dump Packing (Option #2)

## Slide 1 - Title
- Title: Optimal Dump Packing for Mixed Autonomous Fleet
- Subtitle: Dynamic Zone-Based Multi-Agent Planning (Problem Statement 4, Option #2)
- Team and challenge identifiers

## Slide 2 - Problem Context
- Current approach uses static pre-defined spot points.
- In irregular paddocks, static points create missed regions and low spots.
- Mixed fleet sequences are hard to pre-plan and often reduce packing consistency.

## Slide 3 - Challenge Requirements
- Dump only inside irregular polygon.
- Avoid truck-truck collisions and deadlocks.
- Maintain accessibility (avoid isolating polygon sections).
- Support concurrent dumping with kinematic constraints (turn radius, footprint).

## Slide 4 - Proposed System (One-Line)
- A global, continuously updated dump density map drives adaptive zone planning and multi-truck coordination in real time.

## Slide 5 - Architecture Overview
- Module 1: Geometry + occupancy/height/density maps.
- Module 2: Adaptive planner (Voronoi-like + Poisson + clustering + space-fill).
- Module 3: Coordination (priority queue + reservations + deadlock recovery).
- Module 4/5: A* or RRT* + dynamic collision avoidance.
- Module 6: Optimization (greedy + simulated annealing + optional RL bias).

## Slide 6 - Planning Method
- Generate candidate dump points per zone.
- Score each candidate using space, fit, path, and risk terms.
- Allocate tasks to trucks with global objective optimization.
- Replan every cycle after map updates.

## Slide 7 - Multi-Agent Safety Method
- Time-space reservations for planned paths.
- Wait-for graph cycle detection to prevent deadlock.
- Dynamic obstacle blocking and speed scaling near conflicts.
- Hard separation enforcement before metrics update.

## Slide 8 - Novelty
- Dynamic target generation (not static spot points).
- Mixed-fleet-aware scoring and assignment.
- Connectivity-aware dump rejection to prevent area isolation.
- Multi-layer safety stack: reservation + VO-style speed control + separation projection.

## Slide 9 - Mathematical Model
- Objective: maximize packing utility while minimizing travel and path risk.
- Constraints: polygon containment, kinematics, collision-free reservations, connectivity.
- Policy layer: optional tabular RL to bias rank selection under varying density states.

## Slide 10 - KPIs
- Packing density over time.
- Final density vs static baseline.
- Efficiency ratio (dynamic/baseline).
- Collision count and deadlock count.
- Throughput: dumps completed per time.

## Slide 11 - Demo Plan
- Demo A: 12-truck mixed fleet, full duration.
- Demo B: 20-truck stress test.
- Show live GUI map with paths and event points.
- Show exported artifacts:
  - dump map snapshot with lat/lon labels
  - density curve
  - baseline comparison chart
  - dump events CSV with coordinates

## Slide 12 - Results Snapshot
- Highlight zero-collision and zero-deadlock behavior in validated runs.
- Discuss observed efficiency gap vs staffed/baseline and reasons:
  - conservative safety buffers
  - randomized polygon complexity
  - non-learned policy warm start

## Slide 13 - Deployment Roadmap
- SIL -> HIL -> supervised field deployment.
- Integrate RTK-GNSS, LiDAR pile segmentation, V2X message bus.
- Add certified safety controller interface and geofence supervisor.

## Slide 14 - Future Work
- Deeper RL (multi-agent actor-critic).
- Better uncertainty model for terrain deformation.
- Lift from 2D occupancy to 3D pile morphology and compaction model.

## Slide 15 - Closing
- Dynamic planning is viable for Option #2 with mixed fleet concurrency and strict safety constraints.
- System is implementation-ready and extensible for mine-grade integration.

