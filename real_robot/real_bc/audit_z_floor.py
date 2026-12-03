"""Replay recorded follower feedback through the actual deployment height guard.

No policy, trajectory repair, projection feedback, robot or camera is used.
Frame indices refer to the original untrimmed recordings and are zero-based.
"""
import argparse
from collections import Counter
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import z_floor
from .io_utils import file_sha256, read_json, write_json
from .z_floor import ZFloorGuard, calibrate_training_floor, load_piper_fk, nonnegative_floor_margin


def load_raw_episodes(root, expected_episodes):
    episodes, excluded = [], []
    for folder in sorted(Path(root).expanduser().resolve().glob("ep_*")):
        if not folder.is_dir():
            continue
        if folder.name.endswith("_DISCARDED"):
            excluded.append({"episode": folder.name, "reason": "discarded directory; never recurse inside"})
            continue
        meta_path = folder / "meta.json"
        meta = read_json(meta_path) if meta_path.exists() else {}
        if meta.get("keep") is False:
            excluded.append({"episode": folder.name, "reason": "meta.keep=false"})
            continue
        condition = meta.get("condition", folder.name.rsplit("_", 1)[-1])
        if condition == "clear":
            condition = "none"
        if condition not in ("none", "low", "high"):
            raise ValueError(f"Unknown condition: {folder}")
        path = folder / "lowdim.npz"
        with np.load(path, allow_pickle=False) as data:
            state = np.asarray(data["state"], dtype=np.float64)
            timestamps = np.asarray(data["t"], dtype=np.float64)
            if "joint_names" in data and data["joint_names"].tolist() != ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]:
                raise ValueError(f"Unexpected joint order: {path}")
        if (state.ndim != 2 or state.shape[1] != 7 or len(state) < 2
                or timestamps.shape != (len(state),) or not np.isfinite(state).all()
                or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0)):
            raise ValueError(f"Invalid raw follower trajectory: {path}")
        episodes.append(SimpleNamespace(path=folder, condition=condition, state=state, timestamps=timestamps,
                                        meta_missing=not meta_path.exists(),
                                        source_hashes={"lowdim.npz": file_sha256(path)}))
    if len(episodes) != expected_episodes:
        raise ValueError(f"Expected {expected_episodes} episodes, found {len(episodes)}; inspect the selection")
    return episodes, excluded


def violations(values):
    values = np.asarray(values, dtype=np.float64)
    active = values > 0
    return {"trigger_frames": int(active.sum()),
            "trigger_runs": int((active & ~np.r_[False, active[:-1]]).sum()),
            "max_deficit_mm": float(max(0, values.max()))}


def audit_episode(episode, guard, grasp_near_min_mm=1.0, alignment_tolerance_mm=5.0):
    """Observe each original state once; the floor comes only from ZFloorGuard."""
    state, t = episode.state, episode.timestamps
    minimum_opening = float(state[:, 6].min())
    near = state[:, 6] <= minimum_opening + grasp_near_min_mm / 1000
    frames, events = [], []
    active_event = None
    for index, q in enumerate(state):
        was_latched = guard.z_grasp_mm is not None
        guard.observe(q)  # EXACT function used in deploy_bc.run_trial
        z = guard.measured_z_mm
        grasp_floor = guard.grasp_floor_mm
        floor = guard.floor_mm  # EXACT effective lower bound used in project()
        if not was_latched and guard.z_grasp_mm is not None:
            active_event = {"latch_frame": index, "latch_time_s": float(t[index] - t[0]),
                            "latch_z_mm": guard.z_grasp_mm, "latch_opening_m": float(q[6]),
                            "release_frame": None, "release_time_s": None}
            events.append(active_event)
        if was_latched and guard.z_grasp_mm is None:
            active_event.update(release_frame=index, release_time_s=float(t[index] - t[0]))
            active_event = None
        global_gap = max(0.0, guard.global_floor_mm - z)
        grasp_gap = max(0.0, grasp_floor - z) if grasp_floor is not None else 0.0
        frames.append({"frame": index, "time_s": float(t[index] - t[0]), "opening_m": float(q[6]),
                       "z_mm": z, "global_floor_mm": guard.global_floor_mm,
                       "grasp_floor_mm": grasp_floor, "floor_mm": floor, "z_grasp_mm": guard.z_grasp_mm,
                       "grasp_floor_enabled": guard.grasp_floor_enabled,
                       "global_deficit_mm": global_gap, "grasp_deficit_mm": grasp_gap,
                       "effective_deficit_mm": max(0.0, floor - z)})
    first_near = int(np.flatnonzero(near)[0])
    exact_min = int(state[:, 6].argmin())
    for event in events:
        start, end = event["latch_frame"], event["release_frame"]
        end = len(state) if end is None else end
        candidates = np.flatnonzero(near[start:end]) + start
        grab = int(candidates[0]) if len(candidates) else None
        event.update(grasp_proxy_frame=grab,
                     grasp_proxy_z_mm=frames[grab]["z_mm"] if grab is not None else None,
                     latch_minus_grasp_z_mm=event["latch_z_mm"] - frames[grab]["z_mm"] if grab is not None else None,
                     released=event["release_frame"] is not None,
                     violations=violations([row["grasp_deficit_mm"] for row in frames[start:end]]))
        event["alignment_pass"] = grab is not None and abs(event["latch_minus_grasp_z_mm"]) <= alignment_tolerance_mm
    global_stats = violations([row["global_deficit_mm"] for row in frames])
    grasp_stats = violations([row["grasp_deficit_mm"] for row in frames])
    effective_stats = violations([row["effective_deficit_mm"] for row in frames])
    bad = [row for row in frames if row["effective_deficit_mm"] > 0]
    worst = max(bad, key=lambda row: row["effective_deficit_mm"]) if bad else None
    return {"episode": episode.path.name, "condition": episode.condition, "frames": len(state),
            "duration_s": float(t[-1] - t[0]), "lowdim_sha256": episode.source_hashes["lowdim.npz"],
            "meta_missing": episode.meta_missing, "minimum_opening_m": minimum_opening,
            "grasp_proxy_frame": first_near, "grasp_proxy_z_mm": frames[first_near]["z_mm"],
            "exact_min_opening_frame": exact_min, "exact_min_opening_z_mm": frames[exact_min]["z_mm"],
            "global_floor_mm": guard.global_floor_mm, "global": global_stats, "grasp": grasp_stats,
            "grasp_floor_enabled": guard.grasp_floor_enabled,
            "effective": effective_stats, "latches": events,
            "first_violation_frame": bad[0]["frame"] if bad else None,
            "last_violation_frame": bad[-1]["frame"] if bad else None, "worst_violation": worst,
            "alignment_pass": bool(events) and all(event["alignment_pass"] for event in events),
            "zero_trigger_pass": effective_stats["trigger_frames"] == 0}, frames


def aggregate(rows):
    return {"episodes": len(rows), "frames": sum(r["frames"] for r in rows),
            "episodes_with_triggers": sum(not r["zero_trigger_pass"] for r in rows),
            "episodes_failing_alignment": sum(not r["alignment_pass"] for r in rows),
            "latch_events": sum(len(r["latches"]) for r in rows),
            "release_events": sum(sum(e["released"] for e in r["latches"]) for r in rows),
            **{kind: {"trigger_frames": sum(r[kind]["trigger_frames"] for r in rows),
                      "trigger_runs": sum(r[kind]["trigger_runs"] for r in rows),
                      "max_deficit_mm": max((r[kind]["max_deficit_mm"] for r in rows), default=0.0)}
               for kind in ("global", "grasp", "effective")}}


def write_report(out, result):
    write_json(out / "report.json", result)
    fields = ["episode", "condition", "frames", "latch_frames", "latch_z_mm", "grasp_proxy_frame", "grasp_proxy_z_mm",
              "latch_minus_grasp_z_mm", "global_floor_mm", "global_trigger_frames", "global_max_deficit_mm",
              "grasp_floor_enabled", "grasp_trigger_frames", "grasp_max_deficit_mm",
              "effective_trigger_frames", "effective_max_deficit_mm", "release_frames", "alignment_pass", "zero_trigger_pass"]
    with (out / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in result["episodes"]:
            events = row["latches"]
            writer.writerow({**{k: row[k] for k in fields if k in row},
                             "latch_frames": str([e["latch_frame"] for e in events]),
                             "latch_z_mm": str([e["latch_z_mm"] for e in events]),
                             "latch_minus_grasp_z_mm": str([e["latch_minus_grasp_z_mm"] for e in events]),
                             "release_frames": str([e["release_frame"] for e in events]),
                             **{f"{kind}_{key}": row[kind][key] for kind in ("global", "grasp", "effective")
                                for key in ("trigger_frames", "max_deficit_mm")}})
    lines = ["# 36-episode flange-floor audit" if len(result["episodes"]) == 36 else "# Flange-floor audit",
             "", "**" + ("PASS for the applied bounds" if result["pass"] else "FAIL — do not treat the current rule as validated") + "**", "",
             f"Grasp bound enforcement: **{result['grasp_floor_enabled']}**. Grasp columns always report the original "
             "latch diagnostically, even when disabled; only the effective bound determines command violations. "
             "Disabling this bound does not validate the original latch rule.", "",
             "Uses deployment `ZFloorGuard.observe`, `grasp_floor_mm`, and `floor_mm` directly. Original raw follower states; "
             "no interpolation, trimming or corrected-state feedback. Indices are zero-based.", "",
             f"Global minimum: {result['minimum_mm']:.6f} mm; margin: {result['margin_mm']:.3f} mm. "
             f"Calibration source: {result['minimum_source']}. No robot was connected.", "",
             f"Grasp proxy: first opening within {result['grasp_near_min_mm']:.3f} mm of episode minimum; "
             f"latch alignment tolerance: {result['alignment_tolerance_mm']:.3f} mm. This is a kinematic proxy, not measured contact.", "",
             "| Condition | Episodes | Applied triggers (episodes / frames) | Global frames / max mm | Grasp diagnostic frames / max mm | Latch / release | Bad diagnostic alignment |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for condition, row in result["by_condition"].items():
        lines.append(f"| {condition} | {row['episodes']} | {row['episodes_with_triggers']} / {row['effective']['trigger_frames']} | "
                     f"{row['global']['trigger_frames']} / {row['global']['max_deficit_mm']:.3f} | "
                     f"{row['grasp']['trigger_frames']} / {row['grasp']['max_deficit_mm']:.3f} | "
                     f"{row['latch_events']} / {row['release_events']} | {row['episodes_failing_alignment']} |")
    lines += ["", "| Episode | Latch frame @ z mm | Grasp frame @ z mm | Latch − grasp mm | Global frames / max mm | Grasp diagnostic frames / max mm | Release frame |",
              "|---|---|---|---|---:|---:|---|"]
    for row in result["episodes"]:
        events = row["latches"]
        latch = "; ".join(f"{e['latch_frame']} @ {e['latch_z_mm']:.3f}" for e in events)
        delta = "; ".join("unknown" if e["latch_minus_grasp_z_mm"] is None else f"{e['latch_minus_grasp_z_mm']:+.3f}" for e in events)
        releases = "; ".join(str(e["release_frame"]) if e["released"] else "not released" for e in events)
        lines.append(f"| {row['episode']} | {latch} | {row['grasp_proxy_frame']} @ {row['grasp_proxy_z_mm']:.3f} | {delta} | "
                     f"{row['global']['trigger_frames']} / {row['global']['max_deficit_mm']:.3f} | "
                     f"{row['grasp']['trigger_frames']} / {row['grasp']['max_deficit_mm']:.3f} | {releases} |")
    lines += ["", "`report.json` includes all latch cycles, exact minimum-opening frames, worst violations and hashes. "
              "`episodes.csv` is the per-episode export; `frames/*.csv` contains every observation and bound.", "",
              "When the global minimum is recomputed from these same trajectories, zero global violations are expected by definition. "
              "This checks internal consistency, not table calibration or deployment generalization. "
              "The supplied folder may lack training QC metadata/checkpoint binding; see selection provenance in report.json."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="optional exact deployment calibration; otherwise recompute from selected raw demos")
    parser.add_argument("--expected-episodes", type=int, default=36)
    parser.add_argument("--floor-margin-mm", type=nonnegative_floor_margin, default=5.0)
    parser.add_argument("--grasp-near-min-mm", type=nonnegative_floor_margin, default=1.0)
    parser.add_argument("--alignment-tolerance-mm", type=nonnegative_floor_margin, default=5.0)
    parser.add_argument("--grasp-z-floor", action=argparse.BooleanOptionalAction, default=False,
                        help="audit original grasp enforcement; deployment now defaults to diagnostics only")
    args = parser.parse_args()
    episodes, excluded = load_raw_episodes(args.data_root, args.expected_episodes)
    fk = load_piper_fk()
    calibration = calibrate_training_floor(episodes, fk)  # actual training minimum computation
    checkpoint = None
    minimum = calibration["min_flange_z_mm"]
    source = "recomputed from selected raw episodes using production calibrate_training_floor; no checkpoint supplied"
    if args.checkpoint:
        import torch
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        preflight = ZFloorGuard.from_checkpoint(checkpoint, fk, args.floor_margin_mm,
                                               grasp_floor_enabled=args.grasp_z_floor)
        minimum = preflight.minimum_mm
        source = f"checkpoint {args.checkpoint}; sha256={file_sha256(args.checkpoint)}"
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "frames").mkdir()
    # Archive the exact tested source for reproducibility, never import the copy.
    source_path = Path(z_floor.__file__)
    (args.out / "tested_z_floor.py").write_bytes(source_path.read_bytes())
    rows = []
    for episode in episodes:
        guard = (ZFloorGuard.from_checkpoint(checkpoint, fk, args.floor_margin_mm,
                                            grasp_floor_enabled=args.grasp_z_floor) if checkpoint is not None
                 else ZFloorGuard(minimum, fk, args.floor_margin_mm, grasp_floor_enabled=args.grasp_z_floor))
        row, frames = audit_episode(episode, guard, args.grasp_near_min_mm, args.alignment_tolerance_mm)
        with (args.out / "frames" / f"{episode.path.name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(frames[0]))
            writer.writeheader()
            writer.writerows(frames)
        rows.append(row)
    total = aggregate(rows)
    result = {"pass": total["episodes_with_triggers"] == 0 and (not args.grasp_z_floor or total["episodes_failing_alignment"] == 0),
              "grasp_floor_enabled": args.grasp_z_floor,
              "diagnostic_latch_alignment_pass": total["episodes_failing_alignment"] == 0,
              "data_root": str(args.data_root.resolve()), "minimum_mm": minimum, "minimum_source": source,
              "margin_mm": args.floor_margin_mm, "grasp_near_min_mm": args.grasp_near_min_mm,
              "alignment_tolerance_mm": args.alignment_tolerance_mm, "frame_index_origin": 0,
              "selection": "top-level ep_* directories, excluding *_DISCARDED or meta.keep=false; no training QC rerun",
              "condition_counts": dict(Counter(ep.condition for ep in episodes)), "excluded": excluded,
              "calibration_recomputed": calibration, "total": total, "episodes": rows,
              "by_condition": {condition: aggregate([row for row in rows if row["condition"] == condition])
                               for condition in ("none", "low", "high")},
              "source_sha256": {"z_floor.py": file_sha256(source_path),
                                "audit_z_floor.py": file_sha256(__file__),
                                "deploy_bc.py": file_sha256(Path(__file__).with_name("deploy_bc.py"))}}
    write_report(args.out, result)
    print(f"{'PASS' if result['pass'] else 'FAIL'}: {len(rows)} episodes, "
          f"{total['episodes_with_triggers']} with triggers; {total['effective']['trigger_frames']} frames, "
          f"max deficit {total['effective']['max_deficit_mm']:.6f} mm. Report: {args.out / 'REPORT.md'}")
    raise SystemExit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
