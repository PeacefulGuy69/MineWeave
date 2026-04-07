# Problem Statement 4 (Option #2) - Runtime Flowchart

```mermaid
flowchart TD
    S0["Start Simulation"] --> S1["Generate Random Irregular Polygon"]
    S1 --> S2["Initialize Maps: occupancy, height, density"]
    S2 --> S3["Spawn Mixed Fleet Truck Agents"]
    S3 --> L0["For each timestep t"]

    L0 --> P1["Collect Live Truck States"]
    P1 --> P2["Build Dynamic Blocked Cells"]
    P2 --> P3["Generate Adaptive Zones (Voronoi-like)"]
    P3 --> P4["Sample Candidates (Poisson + Clusters + Space-Fill)"]
    P4 --> P5["Score Candidates with travel/risk/fit terms"]
    P5 --> P6["Assign tasks (Greedy -> Simulated Annealing)"]
    P6 --> P7{"RL enabled?"}
    P7 -- Yes --> P8["Apply RL rank bias"]
    P7 -- No --> P9["Skip RL bias"]
    P8 --> C1
    P9 --> C1

    C1["Reserve path-time windows"] --> C2{"Reservation conflict?"}
    C2 -- Yes --> C3["Wait-for graph + deadlock resolution"]
    C2 -- No --> C4["Accept tasks"]
    C3 --> C4

    C4 --> M1["Plan path: A* (fallback RRT*)"]
    M1 --> M2["Move trucks with collision speed scaling"]
    M2 --> M3{"Reached target?"}
    M3 -- No --> M6["Update truck state and continue"]
    M3 -- Yes --> M4["Dump payload"]
    M4 --> M5["Update occupancy/height/density maps"]
    M5 --> M6

    M6 --> M7["Enforce separation and inside-polygon constraints"]
    M7 --> M8["Compute KPI metrics for timestep"]
    M8 --> L1{"t < duration?"}
    L1 -- Yes --> L0
    L1 -- No --> E1["Run static spot-point baseline"]

    E1 --> E2["Compute final comparison KPIs"]
    E2 --> E3["Export snapshot, charts, frames, CSV, JSON"]
    E3 --> E4["End"]
```

