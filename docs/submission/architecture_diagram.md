# Problem Statement 4 (Option #2) - Architecture Diagram

```mermaid
flowchart LR
    subgraph Inputs["Inputs"]
        A1["Irregular Dump Polygon"]
        A2["Mixed Fleet Truck Specs"]
        A3["Real-Time Truck States"]
        A4["Config + KPI Targets"]
    end

    subgraph M1["Module 1: Dump Area Representation"]
        B1["Polygon Geometry (Shapely)"]
        B2["Occupancy Grid"]
        B3["Height Map"]
        B4["Density Map"]
        B5["Access Connectivity Checker"]
    end

    subgraph M2["Module 2: Dump Planner"]
        C1["Voronoi-Like Zone Split"]
        C2["Poisson Disk Candidate Sampling"]
        C3["Space-Filling Heuristic"]
        C4["Adaptive Clustering"]
        C5["Score + Rank (Greedy/SA/RL Bias)"]
    end

    subgraph M3["Module 3: Multi-Agent Coordination"]
        D1["Task Allocation Queue"]
        D2["Reservation Table (Cell, Time)"]
        D3["Conflict Graph + Deadlock Resolver"]
    end

    subgraph M4["Module 4: Path Planning"]
        E1["A* Planner (Primary)"]
        E2["RRT* Planner (Fallback)"]
        E3["Turn Radius + Polygon Feasibility"]
    end

    subgraph M5["Module 5: Collision Avoidance"]
        F1["Dynamic Obstacles from Live Trucks"]
        F2["Velocity Obstacle Speed Scaling"]
        F3["Minimum Separation Enforcement"]
    end

    subgraph M6["Module 6: Optimization + Learning"]
        G1["Greedy Assignment"]
        G2["Simulated Annealing Refinement"]
        G3["Tabular RL Placement Bias (Optional)"]
    end

    subgraph Runtime["Runtime Loop"]
        H1["Agent FSM: idle -> moving -> dumping -> idle/waiting"]
        H2["Map Update After Each Dump"]
        H3["Metrics + Event Logging"]
    end

    subgraph Outputs["Outputs"]
        O1["Map Snapshot with Paths + Lat/Lon"]
        O2["Packing Density vs Time"]
        O3["Efficiency vs Baseline Spot-Point"]
        O4["Motion Frames"]
        O5["Dump Events CSV (Lat/Lon)"]
        O6["Summary JSON"]
    end

    A1 --> B1
    A2 --> H1
    A3 --> D1
    A4 --> C5
    B1 --> B2
    B2 --> B3
    B3 --> B4
    B4 --> B5
    B5 --> C1
    C1 --> C2
    C2 --> C3
    C3 --> C4
    C4 --> C5
    C5 --> G1
    G1 --> G2
    G2 --> G3
    G3 --> D1
    D1 --> D2
    D2 --> D3
    D3 --> E1
    E1 --> E2
    E2 --> E3
    E3 --> F1
    F1 --> F2
    F2 --> F3
    F3 --> H1
    H1 --> H2
    H2 --> B2
    H2 --> B3
    H2 --> B4
    H2 --> C1
    H1 --> H3
    H3 --> O1
    H3 --> O2
    H3 --> O3
    H3 --> O4
    H3 --> O5
    H3 --> O6
```

