from __future__ import annotations

import argparse
import json
import os
from datetime import datetime

from .config import SimulationConfig, Weights
from .models import SimulationArtifacts
from .simulation import MiningSimulation
from .visualization import (
    save_density_curve,
    save_efficiency_chart,
    save_events_csv,
    save_motion_frames,
    save_run_report_txt,
    save_snapshot,
    save_summary_json,
)


def run(cfg: SimulationConfig, weights: Weights) -> tuple[dict, SimulationArtifacts]:
    sim = MiningSimulation(cfg=cfg, weights=weights)
    result = sim.run()

    os.makedirs(cfg.output_dir, exist_ok=True)
    snapshot_path = save_snapshot(result, cfg, cfg.output_dir)
    density_curve_path = save_density_curve(result, cfg.output_dir)
    efficiency_curve_path = save_efficiency_chart(result, cfg.output_dir)
    motion_frames_dir = save_motion_frames(result, cfg, cfg.output_dir, frame_stride=5)
    events_csv_path = save_events_csv(result, cfg, cfg.output_dir)
    summary_json_path = save_summary_json(result, cfg.output_dir)
    run_report_path = save_run_report_txt(result, cfg, cfg.output_dir)

    result.summary["artifacts"] = {
        "snapshot_path": snapshot_path,
        "density_curve_path": density_curve_path,
        "efficiency_curve_path": efficiency_curve_path,
        "motion_frames_dir": motion_frames_dir,
        "events_csv_path": events_csv_path,
        "summary_json_path": summary_json_path,
        "run_report_path": run_report_path,
    }
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(result.summary, f, indent=2)

    artifacts = SimulationArtifacts(
        output_dir=cfg.output_dir,
        snapshot_path=snapshot_path,
        density_curve_path=density_curve_path,
        efficiency_curve_path=efficiency_curve_path,
        motion_frames_dir=motion_frames_dir,
        events_csv_path=events_csv_path,
        summary_json_path=summary_json_path,
        run_report_path=run_report_path,
    )
    return result.summary, artifacts


def _arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Autonomous Mining Dynamic Dump Packing Simulator")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trucks", type=int, default=12)
    p.add_argument("--duration", type=float, default=420.0)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--planning-interval", type=int, default=2)
    p.add_argument("--output-dir", type=str, default="")
    p.add_argument("--disable-rl", action="store_true")
    return p


def main() -> int:
    args = _arg_parser().parse_args()
    out_dir = args.output_dir or os.path.join(
        "outputs",
        f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )
    cfg = SimulationConfig(
        seed=args.seed,
        truck_count=args.trucks,
        duration_s=args.duration,
        dt_s=args.dt,
        planning_interval_steps=max(1, args.planning_interval),
        output_dir=out_dir,
        enable_rl_policy=not args.disable_rl,
    )
    weights = Weights()

    summary, artifacts = run(cfg, weights)

    print("Simulation complete")
    print(f"Output directory: {artifacts.output_dir}")
    print(f"Final density (dynamic): {summary['final_density_dynamic']:.4f}")
    print(f"Final density (baseline): {summary['final_density_baseline']:.4f}")
    print(f"Efficiency vs baseline: {summary['efficiency_vs_baseline']:.3f}")
    print(f"Collisions: {summary['collision_count']} | Deadlocks: {summary['deadlock_count']}")
    print(f"Map snapshot: {artifacts.snapshot_path}")
    print(f"Density curve: {artifacts.density_curve_path}")
    print(f"Efficiency chart: {artifacts.efficiency_curve_path}")
    print(f"Motion frames dir: {artifacts.motion_frames_dir}")
    print(f"Events CSV: {artifacts.events_csv_path}")
    print(f"Summary JSON: {artifacts.summary_json_path}")
    print(f"Run TXT report: {artifacts.run_report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
