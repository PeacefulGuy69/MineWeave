from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

from .config import SimulationConfig, Weights
from .geometry import meters_to_latlon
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


def _arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GUI runner for Autonomous Mining Dump Packing Simulator")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trucks", type=int, default=12)
    p.add_argument("--duration", type=float, default=240.0)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--output-dir", type=str, default="")
    p.add_argument("--disable-rl", action="store_true")
    p.add_argument("--planning-interval", type=int, default=2, help="Run full planning every N timesteps")
    p.add_argument("--frame-step", type=int, default=3, help="Animation frame stride for faster playback")
    p.add_argument("--with-motion-frames", action="store_true", help="Export frame_*.png sequence (slower)")
    p.add_argument("--no-show", action="store_true", help="Run and export artifacts without opening GUI window")
    return p


def _truck_color(truck_id: str) -> str:
    palette = [
        "#005f73",
        "#0a9396",
        "#3a86ff",
        "#8338ec",
        "#ff006e",
        "#fb5607",
        "#6d6875",
        "#b5179e",
        "#e63946",
        "#457b9d",
    ]
    idx = sum(ord(c) for c in truck_id) % len(palette)
    return palette[idx]


def _run_simulation_and_export(
    cfg: SimulationConfig,
    weights: Weights,
    export_motion_frames: bool,
) -> tuple[object, dict, SimulationArtifacts]:
    sim = MiningSimulation(cfg=cfg, weights=weights)
    result = sim.run()

    os.makedirs(cfg.output_dir, exist_ok=True)
    snapshot_path = save_snapshot(result, cfg, cfg.output_dir)
    density_curve_path = save_density_curve(result, cfg.output_dir)
    efficiency_curve_path = save_efficiency_chart(result, cfg.output_dir)
    motion_frames_dir = ""
    if export_motion_frames:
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
    return result, result.summary, artifacts


def _show_gui(result: object, cfg: SimulationConfig, frame_step: int) -> None:
    env = result.environment
    density = env.state.density_map.copy()
    density[~env.inside_mask] = np.nan
    verts = np.array(result.polygon_vertices)

    fig = plt.figure(figsize=(13, 7))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1.0])
    ax_map = fig.add_subplot(gs[0, 0])
    ax_kpi = fig.add_subplot(gs[0, 1])

    ax_map.imshow(
        np.flipud(density),
        cmap="YlOrRd",
        interpolation="nearest",
        extent=[0, cfg.world_width_m, 0, cfg.world_height_m],
        vmin=0.0,
        vmax=1.0,
        alpha=0.55,
    )
    # Occupancy overlay and height contours for full dump context.
    occupancy = env.state.occupancy.copy()
    occupancy[~env.inside_mask] = np.nan
    occ_mask = (occupancy >= 0.82).astype(np.float32)
    occ_mask[~env.inside_mask] = np.nan
    ax_map.imshow(
        np.flipud(occ_mask),
        cmap="Greys",
        interpolation="nearest",
        extent=[0, cfg.world_width_m, 0, cfg.world_height_m],
        vmin=0.0,
        vmax=1.0,
        alpha=0.25,
    )
    height = env.state.height_map.copy()
    height[~env.inside_mask] = np.nan
    if np.isfinite(height).any():
        try:
            ax_map.contour(
                np.linspace(0, cfg.world_width_m, num=height.shape[1]),
                np.linspace(0, cfg.world_height_m, num=height.shape[0]),
                height,
                levels=6,
                colors="#3a3a3a",
                linewidths=0.5,
                alpha=0.5,
            )
        except Exception:
            pass
    ax_map.plot(verts[:, 0], verts[:, 1], color="black", linewidth=2.2, linestyle="--")
    ax_map.plot([verts[-1, 0], verts[0, 0]], [verts[-1, 1], verts[0, 1]], color="black", linewidth=2.2, linestyle="--")

    for trace in result.path_traces:
        path = trace["path"]
        if len(path) < 2:
            continue
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax_map.plot(xs, ys, linewidth=1.0, color=_truck_color(trace["truck_id"]), alpha=0.45)

    ax_map.set_xlim(0, cfg.world_width_m)
    ax_map.set_ylim(0, cfg.world_height_m)
    ax_map.set_xlabel("X (m)")
    ax_map.set_ylabel("Y (m)")
    ax_map.set_title("Dynamic Dump Planner GUI (Option #2)")
    ax_map.grid(alpha=0.15)

    event_pts = ax_map.scatter([], [], s=30, c="#d90429", zorder=5, label="Dump events")
    truck_artists: dict[str, object] = {}
    truck_labels: dict[str, object] = {}
    first_frame = result.truck_history[0] if result.truck_history else {}
    for truck_id, (x, y, _) in first_frame.items():
        (pt,) = ax_map.plot([x], [y], marker="o", markersize=7, color=_truck_color(truck_id), linestyle="")
        truck_artists[truck_id] = pt
        truck_labels[truck_id] = ax_map.text(x + 1.0, y + 1.0, truck_id, fontsize=8, color=_truck_color(truck_id))

    t = [m.time_s for m in result.metrics]
    d = [m.packing_density for m in result.metrics]
    ax_kpi.plot(t, d, color="#1d3557", linewidth=2.2)
    ax_kpi.set_title("Packing Density Over Time")
    ax_kpi.set_xlabel("Time (s)")
    ax_kpi.set_ylabel("Density")
    ax_kpi.grid(alpha=0.2)
    if len(t) > 0:
        ax_kpi.set_xlim(min(t), max(t))
    ax_kpi.set_ylim(0, max(0.15, max(d) * 1.15 if d else 0.2))
    kpi_marker = ax_kpi.scatter([t[0] if t else 0], [d[0] if d else 0], c="#e63946", s=40)

    summary = result.summary
    geo = cfg.geo_reference
    event_lines: list[str] = []
    for i, ev in enumerate(result.dump_events[:6], start=1):
        lat, lon = meters_to_latlon(ev.x_m, ev.y_m, geo)
        event_lines.append(f"E{i}: {lat:.6f}, {lon:.6f}")

    overlay_text = ax_map.text(
        1.02,
        0.98,
        (
            f"Trucks: {summary['truck_count']}\n"
            f"Dumps: {summary['total_dumps_dynamic']}\n"
            f"Collisions: {summary['collision_count']}\n"
            f"Deadlocks: {summary['deadlock_count']}\n"
            f"Density: {summary['final_density_dynamic']:.3f}\n"
            f"Baseline: {summary['final_density_baseline']:.3f}\n"
            f"Efficiency: {summary['efficiency_vs_baseline']:.3f}\n"
            f"Geo Origin: {geo.origin_lat:.6f}, {geo.origin_lon:.6f}\n"
            + "\n".join(event_lines)
        ),
        transform=ax_map.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88),
    )

    history = result.truck_history[:: max(1, frame_step)]

    def _update(frame_idx: int) -> list[object]:
        if frame_idx >= len(history):
            return []
        frame = history[frame_idx]

        artists: list[object] = []
        for truck_id, (x, y, mode) in frame.items():
            pt = truck_artists.get(truck_id)
            if pt is None:
                continue
            pt.set_data([x], [y])
            label = truck_labels[truck_id]
            label.set_position((x + 1.0, y + 1.0))
            label.set_text(f"{truck_id}:{mode[:1]}")
            artists.extend([pt, label])

        # Reveal dump events up to current simulation time.
        now_t = result.metrics[min(len(result.metrics) - 1, frame_idx * max(1, frame_step))].time_s if result.metrics else 0.0
        ev_x = [ev.x_m for ev in result.dump_events if ev.time_s <= now_t]
        ev_y = [ev.y_m for ev in result.dump_events if ev.time_s <= now_t]
        event_pts.set_offsets(np.column_stack([ev_x, ev_y]) if ev_x else np.empty((0, 2)))
        artists.append(event_pts)

        if result.metrics:
            idx = min(len(result.metrics) - 1, frame_idx * max(1, frame_step))
            kpi_marker.set_offsets([[result.metrics[idx].time_s, result.metrics[idx].packing_density]])
            artists.append(kpi_marker)

        overlay_text.set_text(overlay_text.get_text())
        artists.append(overlay_text)
        return artists

    frames = max(1, len(history))
    _ = FuncAnimation(fig, _update, frames=frames, interval=160, blit=False, repeat=True)
    plt.tight_layout()
    plt.show()


def main() -> int:
    args = _arg_parser().parse_args()
    out_dir = args.output_dir or os.path.join("outputs", f"run_gui_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    cfg = SimulationConfig(
        seed=args.seed,
        truck_count=args.trucks,
        duration_s=args.duration,
        dt_s=args.dt,
        output_dir=out_dir,
        planning_interval_steps=max(1, args.planning_interval),
        enable_rl_policy=not args.disable_rl,
    )
    weights = Weights()
    expected_steps = int(cfg.duration_s / cfg.dt_s)
    print(
        "Launching GUI simulation "
        f"(trucks={cfg.truck_count}, duration={cfg.duration_s:.0f}s, steps={expected_steps}, "
        f"planning_every={cfg.planning_interval_steps} step(s))."
    )
    print("Running planner + simulation first; this can take 30-180+ seconds based on settings.")
    t0 = time.perf_counter()
    result, summary, artifacts = _run_simulation_and_export(
        cfg,
        weights,
        export_motion_frames=args.with_motion_frames,
    )
    elapsed = time.perf_counter() - t0
    print("GUI simulation complete")
    print(f"Elapsed: {elapsed:.1f}s")
    print(f"Output directory: {artifacts.output_dir}")
    print(f"Final density (dynamic): {summary['final_density_dynamic']:.4f}")
    print(f"Final density (baseline): {summary['final_density_baseline']:.4f}")
    print(f"Efficiency vs baseline: {summary['efficiency_vs_baseline']:.3f}")
    print(f"Collisions: {summary['collision_count']} | Deadlocks: {summary['deadlock_count']}")
    print(f"Snapshot: {artifacts.snapshot_path}")
    print(f"Events CSV: {artifacts.events_csv_path}")
    print(f"Summary JSON: {artifacts.summary_json_path}")
    print(f"Run TXT report: {artifacts.run_report_path}")

    if not args.no_show:
        _show_gui(result, cfg, frame_step=max(1, args.frame_step))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
