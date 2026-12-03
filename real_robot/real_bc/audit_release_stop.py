"""Calibrate a placement zone and replay the actual deployment release-stop rule.

Absent independent release-frame annotations, report kinematic diagnostics only
and produce a disabled candidate. Never label a gripper threshold as contact truth.
"""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from .audit_z_floor import load_raw_episodes
from .io_utils import file_sha256, read_json, write_json
from .release_stop import (DEFAULT_RELEASE_MARGIN_MM, RELEASE_STOP_RULE, ReleaseStopDetector,
                           implementation_hashes, trajectory_sha256)
from .z_floor import GRIP_CHANGE_M, load_piper_fk, nonnegative_floor_margin


def load_annotations(path, episodes):
    if path is None:
        return {}
    source = read_json(path)
    if source.get("frame_index_origin") != 0 or source.get("reference") != "human_observed_object_release":
        raise ValueError("Annotations must identify zero-based human-observed object release frames")
    rows = source.get("episodes", {})
    known = {ep.path.name: ep for ep in episodes}
    if set(rows) - set(known):
        raise ValueError("Annotation episode not present in selected data")
    for name, row in rows.items():
        frame = row.get("release_frame")
        if type(frame) is not int or not 0 <= frame < len(known[name].state):
            raise ValueError(f"Invalid annotated release frame: {name}")
        if row.get("trajectory_sha256") != trajectory_sha256(known[name].state, known[name].timestamps):
            raise ValueError(f"Annotation state/time hash mismatch: {name}")
    return rows


def replay(episode, lower, upper, fk):
    detector = ReleaseStopDetector(lower, upper, fk)
    # Do NOT stop replay at the first event; count all cycles across the recording.
    return [detector.observe(state) for state in episode.state]


def audit(episodes, fk, annotations=None, margin_mm=DEFAULT_RELEASE_MARGIN_MM,
          training_episodes=None, training_data_verified=False):
    annotations = annotations or {}
    margin_mm = nonnegative_floor_margin(margin_mm)
    preliminary, references, zone_positions = {}, {}, []
    for ep in episodes:
        events = replay(ep, [-1e6] * 3, [1e6] * 3, fk)
        preliminary[ep.path.name] = events
        releases = [row["frame"] for row in events if row["release_edge"]]
        label = annotations.get(ep.path.name)
        frame = label["release_frame"] if label else (releases[0] if len(releases) == 1 else None)
        references[ep.path.name] = (frame, "human_observed_object_release" if label else "gripper_threshold_proxy")
        if frame is not None:
            zone_positions.append(events[frame]["flange_base_xyz_mm"])
    if not zone_positions:
        raise ValueError("No release reference positions; cannot calibrate a placement zone")
    points = np.asarray(zone_positions)
    lower, upper = points.min(0) - margin_mm, points.max(0) + margin_mm
    rows, all_frames = [], {}
    for ep in episodes:
        events = replay(ep, lower, upper, fk)
        all_frames[ep.path.name] = events
        triggers = [row["frame"] for row in events if row["triggered"]]
        releases = [row["frame"] for row in events if row["release_edge"]]
        reference, kind = references[ep.path.name]
        actual = reference if kind == "human_observed_object_release" else None
        delta = [frame - actual for frame in triggers] if actual is not None else None
        rows.append({"episode": ep.path.name, "condition": ep.condition, "frames": len(events),
                     "trajectory_sha256": trajectory_sha256(ep.state, ep.timestamps),
                     "lowdim_sha256": ep.source_hashes["lowdim.npz"],
                     "release_threshold_frames": releases,
                     "actual_release_frame": actual, "reference_kind": kind, "zone_reference_frame": reference,
                     "release_reference_base_xyz_mm": events[reference]["flange_base_xyz_mm"] if reference is not None else None,
                     "trigger_frames": triggers, "trigger_count": len(triggers),
                     "exactly_once": len(triggers) == 1,
                     "trigger_minus_actual_frames": delta,
                     "trigger_minus_actual_s": [float(ep.timestamps[f] - ep.timestamps[actual]) for f in triggers]
                                                if actual is not None else None,
                     "early_trigger": any(d < 0 for d in delta) if delta is not None else None,
                     "trigger_minus_threshold_frames": [f - releases[0] for f in triggers] if len(releases) == 1 else None})

    def aggregate(items):
        return {"episodes": len(items), "exactly_one_trigger": sum(r["exactly_once"] for r in items),
                "no_trigger": sum(r["trigger_count"] == 0 for r in items),
                "multiple_triggers": sum(r["trigger_count"] > 1 for r in items),
                "annotated_release_frames": sum(r["actual_release_frame"] is not None for r in items),
                "early_triggers": sum(r["early_trigger"] is True for r in items),
                "early_trigger_unknown": sum(r["early_trigger"] is None for r in items)}

    totals = aggregate(rows)
    eligible = (len(rows) == 36 and totals["exactly_one_trigger"] == 36
                and totals["annotated_release_frames"] == 36 and totals["early_triggers"] == 0
                and training_data_verified)
    calibration = {"schema_version": 1, "rule": RELEASE_STOP_RULE, "grip_change_m": GRIP_CHANGE_M,
                   "zone": {"frame": "robot_base", "units": "mm", "shape": "axis_aligned_box",
                            "margin_mm": margin_mm, "reference_positions": len(points),
                            "lower_mm": lower.tolist(), "upper_mm": upper.tolist()},
                   "fk": fk.metadata, "implementation_sha256": implementation_hashes(),
                   "training_episodes": training_episodes or [],
                   "validation": {**totals, "training_data_verified": training_data_verified,
                                  "enable_eligible": eligible},
                   "warning": "Proxy timing is not independent release truth. Zone coverage of its own calibration points is by construction.",
                   "default_enabled": False}
    return {"calibration": calibration, "episodes": rows,
            "by_condition": {name: aggregate([row for row in rows if row["condition"] == name])
                             for name in sorted({row["condition"] for row in rows})}}, all_frames


def write_report(output, report, frames):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "release_stop_calibration.json", report["calibration"])
    write_json(output / "report.json", report)
    columns = ["episode", "condition", "trigger_count", "exactly_once", "trigger_frames",
               "release_threshold_frames", "actual_release_frame", "trigger_minus_actual_frames",
               "trigger_minus_actual_s", "early_trigger", "trigger_minus_threshold_frames", "reference_kind"]
    with (output / "episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in report["episodes"]:
            writer.writerow({key: row[key] for key in columns})
    (output / "frames").mkdir()
    for name, observations in frames.items():
        with (output / "frames" / f"{name}.jsonl").open("w") as stream:
            import json
            for observation in observations:
                stream.write(json.dumps(observation, allow_nan=False) + "\n")
    annotation_template = {"frame_index_origin": 0, "reference": "human_observed_object_release",
                           "episodes": {r["episode"]: {"trajectory_sha256": r["trajectory_sha256"],
                                                      "release_frame": None} for r in report["episodes"]}}
    write_json(output / "release_annotations_template.json", annotation_template)
    v = report["calibration"]["validation"]
    lines = ["# Release-stop offline replay", "", f"Enable eligible: **{v['enable_eligible']}**; default: **OFF**.", "",
             "Uses actual deployment `ReleaseStopDetector.observe` and `ZFloorGuard.observe`, raw follower feedback, "
             "untrimmed frames, zero-based indices. Replays the complete recording; does not hide subsequent cycles.", "",
             "Actual release means independently annotated object release. Missing values remain UNKNOWN. "
             "A zero difference against the same gripper threshold is a consistency check, not evidence of no early object release.", "",
             "Zone (robot base, mm): `" + str(report["calibration"]["zone"]) + "`", "",
             "| Episode | Trigger count | Trigger frames | Gripper release threshold | Actual release | Difference to actual | Early? |",
             "|---|---:|---|---|---|---|---|"]
    for r in report["episodes"]:
        lines.append(f"| {r['episode']} | {r['trigger_count']} | {r['trigger_frames']} | {r['release_threshold_frames']} | "
                     f"{r['actual_release_frame'] if r['actual_release_frame'] is not None else 'UNKNOWN'} | "
                     f"{r['trigger_minus_actual_frames'] if r['trigger_minus_actual_frames'] is not None else 'UNKNOWN'} | "
                     f"{r['early_trigger'] if r['early_trigger'] is not None else 'UNKNOWN'} |")
    lines += ["", "Triggering stops prediction/commands and enters normal shutdown and operator outcome entry. "
              "It never assigns success or obstacle-crossing labels. No robot was connected by this audit."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="bind to exact accepted training episodes and file hashes")
    parser.add_argument("--release-annotations", type=Path, help="independent zero-based object release frames")
    parser.add_argument("--zone-margin-mm", type=nonnegative_floor_margin, default=DEFAULT_RELEASE_MARGIN_MM)
    parser.add_argument("--expected-episodes", type=int, default=36)
    args = parser.parse_args()
    episodes, excluded = load_raw_episodes(args.data_root, args.expected_episodes)
    training_rows = []
    if args.checkpoint:
        import torch
        from .config import TrainConfig
        from .dataset import load_episodes
        from .canonicalize_targets import episode_identities
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        vertices = checkpoint.get("obstacle_vertices_m")
        vertices = None if vertices is None else np.asarray(vertices)
        _, dataset = load_episodes(args.data_root, vertices, TrainConfig(**checkpoint["config"]))
        if episode_identities(dataset["used"]) != episode_identities(checkpoint["episodes"]):
            raise ValueError("Release-stop calibration data do not match checkpoint training files")
        by_name = {ep.path.name: ep for ep in episodes}
        episodes = [by_name[Path(r["path"]).name] for r in dataset["used"]]
        training_rows = dataset["used"]
    labels = load_annotations(args.release_annotations, episodes)
    report, frames = audit(episodes, load_piper_fk(), labels, args.zone_margin_mm,
                           training_rows, training_data_verified=args.checkpoint is not None)
    report.update(data_root=str(args.data_root.resolve()), excluded=excluded,
                  annotations_sha256=file_sha256(args.release_annotations) if args.release_annotations else None)
    write_report(args.out, report, frames)
    print(report["calibration"]["validation"])
    print("Wrote", args.out, "-- default remains --no-release-stop")


if __name__ == "__main__":
    main()
