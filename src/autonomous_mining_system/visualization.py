from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .config import GeoReference, SimulationConfig
from .geometry import meters_to_latlon
from .simulation import SimulationResult


def _ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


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


def save_snapshot(result: SimulationResult, cfg: SimulationConfig, out_dir: str) -> str:
    _ensure_dir(out_dir)
    path = os.path.join(out_dir, "dump_map_snapshot.png")

    env = result.environment
    density = env.state.density_map.copy()
    density[~env.inside_mask] = np.nan
    height = env.state.height_map.copy()
    height[~env.inside_mask] = np.nan
    occupancy = env.state.occupancy.copy()
    occupancy[~env.inside_mask] = np.nan

    fig, ax = plt.subplots(figsize=(12, 9))
    img = ax.imshow(
        np.flipud(density),
        cmap="YlOrRd",
        interpolation="nearest",
        extent=[0, cfg.world_width_m, 0, cfg.world_height_m],
        vmin=0.0,
        vmax=1.0,
        alpha=0.9,
    )
    # Occupancy overlay for full dump map context.
    occ_mask = (occupancy >= 0.82).astype(np.float32)
    occ_mask[~env.inside_mask] = np.nan
    ax.imshow(
        np.flipud(occ_mask),
        cmap="Greys",
        interpolation="nearest",
        extent=[0, cfg.world_width_m, 0, cfg.world_height_m],
        vmin=0.0,
        vmax=1.0,
        alpha=0.25,
    )
    # Height contours to expose pile gradients.
    if np.isfinite(height).any():
        try:
            ax.contour(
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
    verts = np.array(result.polygon_vertices)
    ax.plot(verts[:, 0], verts[:, 1], color="black", linewidth=2.2, linestyle="--", label="Random Dump Polygon")
    ax.plot([verts[-1, 0], verts[0, 0]], [verts[-1, 1], verts[0, 1]], color="black", linewidth=2.2, linestyle="--")

    # Path traces.
    for trace in result.path_traces:
        path_pts = trace["path"]
        if len(path_pts) < 2:
            continue
        xs = [p[0] for p in path_pts]
        ys = [p[1] for p in path_pts]
        ax.plot(xs, ys, color=_truck_color(trace["truck_id"]), linewidth=1.2, alpha=0.85)

    # Final truck positions from history.
    final_pos: dict[str, tuple[float, float]] = {}
    if result.truck_history:
        last = result.truck_history[-1]
        for truck_id, (x, y, _) in last.items():
            final_pos[truck_id] = (x, y)
    for truck_id, xy in final_pos.items():
        ax.scatter([xy[0]], [xy[1]], s=56, c=_truck_color(truck_id), edgecolor="white", linewidth=0.8, zorder=6)
        ax.text(xy[0] + 1.2, xy[1] + 1.2, truck_id, fontsize=8, color=_truck_color(truck_id))

    # Dump events with labels.
    geo = cfg.geo_reference
    for i, ev in enumerate(result.dump_events, start=1):
        ax.scatter([ev.x_m], [ev.y_m], s=30, c="#d90429", zorder=7)
        ax.text(ev.x_m + 0.8, ev.y_m - 0.8, f"E{i}", fontsize=8, color="#d90429")

    text_lines = [
        f"Events: {len(result.dump_events)}",
        f"Collisions: {result.summary['collision_count']}",
        f"Deadlocks: {result.summary['deadlock_count']}",
        f"Density (dynamic): {result.summary['final_density_dynamic']:.3f}",
        f"Density (baseline): {result.summary['final_density_baseline']:.3f}",
        f"Efficiency vs baseline: {result.summary['efficiency_vs_baseline']:.3f}",
        f"Geo origin: {geo.origin_lat:.6f}, {geo.origin_lon:.6f}",
    ]

    for i, ev in enumerate(result.dump_events[:8], start=1):
        lat, lon = meters_to_latlon(ev.x_m, ev.y_m, geo)
        text_lines.append(f"E{i}: lat={lat:.7f}, lon={lon:.7f}")

    ax.text(
        1.02,
        0.98,
        "\n".join(text_lines),
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88),
    )
    cb = plt.colorbar(img, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("Density")

    ax.set_title("Autonomous Mining Dump Map (Dynamic Planning + Paths + Lat/Lon)", fontsize=13)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_xlim(0, cfg.world_width_m)
    ax.set_ylim(0, cfg.world_height_m)
    ax.grid(alpha=0.18)
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_motion_frames(result: SimulationResult, cfg: SimulationConfig, out_dir: str, frame_stride: int = 5) -> str:
    frames_dir = os.path.join(out_dir, "motion_frames")
    overview_dir = os.path.join(frames_dir, "overview")
    truck_paths_dir = os.path.join(frames_dir, "truck_paths")
    dump_spots_dir = os.path.join(frames_dir, "dump_spots")
    _ensure_dir(overview_dir)
    _ensure_dir(truck_paths_dir)
    _ensure_dir(dump_spots_dir)

    env = result.environment
    verts = np.array(result.polygon_vertices)

    density = env.state.density_map.copy()
    density[~env.inside_mask] = np.nan
    height = env.state.height_map.copy()
    height[~env.inside_mask] = np.nan
    occupancy = env.state.occupancy.copy()
    occupancy[~env.inside_mask] = np.nan

    history_stride = result.truck_history[:: max(1, frame_stride)]
    truck_ids: list[str] = sorted(history_stride[0].keys()) if history_stride else []

    def _draw_base(ax: object) -> None:
        img = ax.imshow(
            np.flipud(density),
            cmap="YlOrRd",
            interpolation="nearest",
            extent=[0, cfg.world_width_m, 0, cfg.world_height_m],
            vmin=0.0,
            vmax=1.0,
            alpha=0.55,
        )
        occ_mask = (occupancy >= 0.82).astype(np.float32)
        occ_mask[~env.inside_mask] = np.nan
        ax.imshow(
            np.flipud(occ_mask),
            cmap="Greys",
            interpolation="nearest",
            extent=[0, cfg.world_width_m, 0, cfg.world_height_m],
            vmin=0.0,
            vmax=1.0,
            alpha=0.25,
        )
        # Add contour lines from height map to show full dump map details.
        if np.isfinite(height).any():
            level_count = 6
            try:
                ax.contour(
                    np.linspace(0, cfg.world_width_m, num=height.shape[1]),
                    np.linspace(0, cfg.world_height_m, num=height.shape[0]),
                    height,
                    levels=level_count,
                    colors="#3a3a3a",
                    linewidths=0.45,
                    alpha=0.45,
                )
            except Exception:
                pass
        ax.plot(verts[:, 0], verts[:, 1], color="black", linewidth=2.0, linestyle="--")
        ax.plot([verts[-1, 0], verts[0, 0]], [verts[-1, 1], verts[0, 1]], color="black", linewidth=2.0, linestyle="--")
        ax.set_xlim(0, cfg.world_width_m)
        ax.set_ylim(0, cfg.world_height_m)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.grid(alpha=0.15)
        cb = plt.colorbar(img, ax=ax, fraction=0.03, pad=0.01)
        cb.set_label("Density")

    for i, frame in enumerate(history_stride):
        raw_idx = i * max(1, frame_stride)
        now_t = result.metrics[min(len(result.metrics) - 1, raw_idx)].time_s if result.metrics else 0.0
        curr_density = result.metrics[min(len(result.metrics) - 1, raw_idx)].packing_density if result.metrics else 0.0

        # Build cumulative truck trails up to this frame.
        trails: dict[str, list[tuple[float, float]]] = {tid: [] for tid in truck_ids}
        for hist_frame in result.truck_history[: raw_idx + 1]:
            for tid, (x, y, _) in hist_frame.items():
                trails.setdefault(tid, []).append((x, y))

        visible_events = [ev for ev in result.dump_events if ev.time_s <= now_t]

        # 1) Overview frames: map details + all paths + dump spots + truck states.
        fig, ax = plt.subplots(figsize=(11, 8))
        _draw_base(ax)
        for tid, pts in trails.items():
            if len(pts) < 2:
                continue
            ax.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                linewidth=1.2,
                color=_truck_color(tid),
                alpha=0.9,
            )
        for tid, (x, y, mode) in frame.items():
            ax.scatter([x], [y], s=52, c=_truck_color(tid), edgecolor="white", linewidth=0.6, zorder=6)
            ax.text(x + 0.8, y + 0.6, f"{tid}:{mode[:1]}", fontsize=7, color=_truck_color(tid))
        if visible_events:
            ax.scatter(
                [ev.x_m for ev in visible_events],
                [ev.y_m for ev in visible_events],
                s=24,
                c="#d90429",
                marker="x",
                linewidths=1.0,
                zorder=7,
            )
        ax.set_title(f"Overview Frame {i:03d} | t={now_t:.1f}s | density={curr_density:.3f}")
        plt.tight_layout()
        fig.savefig(os.path.join(overview_dir, f"frame_{i:04d}.png"), dpi=150)
        plt.close(fig)

        # 2) Truck path frames: explicit individual truck path rendering.
        fig, ax = plt.subplots(figsize=(11, 8))
        _draw_base(ax)
        for tid, pts in trails.items():
            if len(pts) < 2:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], linewidth=1.6, color=_truck_color(tid), alpha=0.95)
            last_pt = pts[-1]
            ax.text(last_pt[0] + 0.7, last_pt[1] + 0.7, tid, fontsize=8, color=_truck_color(tid))
        ax.set_title(f"Truck Paths Frame {i:03d} | t={now_t:.1f}s")
        plt.tight_layout()
        fig.savefig(os.path.join(truck_paths_dir, f"frame_{i:04d}.png"), dpi=150)
        plt.close(fig)

        # 3) Dump spot frames: dump spot progression by time.
        fig, ax = plt.subplots(figsize=(11, 8))
        _draw_base(ax)
        if visible_events:
            ax.scatter(
                [ev.x_m for ev in visible_events],
                [ev.y_m for ev in visible_events],
                s=30,
                c="#d90429",
                marker="o",
                edgecolor="white",
                linewidth=0.6,
                zorder=6,
            )
            latest = visible_events[-1]
            ax.scatter([latest.x_m], [latest.y_m], s=70, c="#ffbe0b", marker="*", zorder=7)
            ax.text(latest.x_m + 1.0, latest.y_m + 0.8, f"latest:{latest.truck_id}", fontsize=8, color="#111111")
        ax.set_title(f"Dump Spots Frame {i:03d} | events={len(visible_events)} | t={now_t:.1f}s")
        plt.tight_layout()
        fig.savefig(os.path.join(dump_spots_dir, f"frame_{i:04d}.png"), dpi=150)
        plt.close(fig)

    return frames_dir


def save_density_curve(result: SimulationResult, out_dir: str) -> str:
    _ensure_dir(out_dir)
    path = os.path.join(out_dir, "packing_density_over_time.png")

    t = [m.time_s for m in result.metrics]
    d = [m.packing_density for m in result.metrics]
    b = result.baseline.get("density_curve", [])
    tb = np.linspace(0, t[-1] if t else 0, num=len(b)) if b else np.array([])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t, d, label="Dynamic Option#2", color="#1d3557", linewidth=2.2)
    if len(b) > 0:
        ax.plot(tb, b, label="Baseline Spot Points", color="#e63946", linewidth=2.0, linestyle="--")
    ax.set_title("Packing Density Over Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Packing Density")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.2)
    ax.legend()
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_efficiency_chart(result: SimulationResult, out_dir: str) -> str:
    _ensure_dir(out_dir)
    path = os.path.join(out_dir, "efficiency_vs_baseline.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    categories = ["Dynamic Option#2", "Baseline Spot Points"]
    values = [result.summary["final_density_dynamic"], result.summary["final_density_baseline"]]
    colors = ["#1d3557", "#e63946"]
    bars = ax.bar(categories, values, color=colors)
    ax.set_title("Final Packing Density Comparison")
    ax.set_ylabel("Density")
    ax.set_ylim(0, max(0.12, max(values) * 1.25))
    for b in bars:
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.01,
            f"{b.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_events_csv(result: SimulationResult, cfg: SimulationConfig, out_dir: str) -> str:
    _ensure_dir(out_dir)
    path = os.path.join(out_dir, "dump_events_latlon.csv")
    geo = cfg.geo_reference
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "time_s",
                "truck_id",
                "x_m",
                "y_m",
                "payload_tons",
                "density_after_dump",
                "latitude",
                "longitude",
            ],
        )
        writer.writeheader()
        for ev in result.dump_events:
            lat, lon = meters_to_latlon(ev.x_m, ev.y_m, geo)
            writer.writerow(
                {
                    "time_s": f"{ev.time_s:.1f}",
                    "truck_id": ev.truck_id,
                    "x_m": f"{ev.x_m:.3f}",
                    "y_m": f"{ev.y_m:.3f}",
                    "payload_tons": f"{ev.payload_tons:.2f}",
                    "density_after_dump": f"{ev.density_after_dump:.4f}",
                    "latitude": f"{lat:.8f}",
                    "longitude": f"{lon:.8f}",
                }
            )
    return path


def save_summary_json(result: SimulationResult, out_dir: str) -> str:
    _ensure_dir(out_dir)
    path = os.path.join(out_dir, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result.summary, f, indent=2)
    return path


def save_run_report_txt(
    result: SimulationResult,
    cfg: SimulationConfig,
    out_dir: str,
) -> str:
    _ensure_dir(out_dir)
    path = os.path.join(out_dir, "run_data_report.txt")
    lines: list[str] = []
    lines.append("Autonomous Mining System - Run Data Report")
    lines.append("=" * 52)
    lines.append(f"Seed: {result.summary.get('runtime_seed', cfg.seed)}")
    lines.append(f"Duration(s): {cfg.duration_s}")
    lines.append(f"Truck count: {cfg.truck_count}")
    lines.append(f"Final density (dynamic): {result.summary.get('final_density_dynamic', 0.0):.6f}")
    lines.append(f"Final density (baseline): {result.summary.get('final_density_baseline', 0.0):.6f}")
    lines.append(f"Efficiency vs baseline: {result.summary.get('efficiency_vs_baseline', 0.0):.6f}")
    lines.append(f"Collisions: {result.summary.get('collision_count', 0)}")
    lines.append(f"Deadlocks: {result.summary.get('deadlock_count', 0)}")
    lines.append(f"Total dumps(dynamic): {result.summary.get('total_dumps_dynamic', 0)}")
    lines.append(f"Total dumps(baseline): {result.summary.get('total_dumps_baseline', 0)}")
    lines.append("")
    lines.append("Polygon vertices (x_m, y_m):")
    for v in result.polygon_vertices:
        lines.append(f"  - ({v[0]:.3f}, {v[1]:.3f})")
    lines.append("")
    lines.append("Dump events (time_s, truck_id, x_m, y_m, payload_tons, density_after, lat, lon):")
    geo = cfg.geo_reference
    for ev in result.dump_events:
        lat, lon = meters_to_latlon(ev.x_m, ev.y_m, geo)
        lines.append(
            f"  - {ev.time_s:.1f}, {ev.truck_id}, {ev.x_m:.3f}, {ev.y_m:.3f}, "
            f"{ev.payload_tons:.2f}, {ev.density_after_dump:.4f}, {lat:.8f}, {lon:.8f}"
        )

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")
    return path
