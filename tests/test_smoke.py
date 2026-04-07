from autonomous_mining_system.config import SimulationConfig, Weights
from autonomous_mining_system.simulation import MiningSimulation


def test_simulation_smoke():
    cfg = SimulationConfig(duration_s=20.0, dt_s=1.0, truck_count=4, enable_rl_policy=False)
    sim = MiningSimulation(cfg=cfg, weights=Weights())
    result = sim.run()
    assert len(result.metrics) > 0
    assert result.summary["truck_count"] == 4
    assert result.summary["final_density_dynamic"] >= 0.0

