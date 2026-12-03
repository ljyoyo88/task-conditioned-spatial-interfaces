"""Create a new D2 feature dataset from hash-verified v2 follower demonstrations.

No FoundationPose rerun, action conversion or state interpolation is performed.
Only perception.json changes; raw registrations remain available for audit.
"""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
import torch

from .config import TrainConfig
from .dataset import load_episodes
from .io_utils import file_sha256, read_json, write_json
from .target_symmetry import D2_CAMERA, canonicalize_perception, rotation_branch


def episode_identities(rows):
    return Counter((Path(row["path"]).name, row["condition"], tuple(sorted(row["sha256"].items())))
                   for row in rows)


def summarize_rotations(rows):
    """Audit initial poses using the SAME transformation consumed by Policy."""
    details = []
    for row in rows:
        perception = row["perception"]
        canonical = canonicalize_perception(perception, D2_CAMERA)
        details.append({"episode": row["episode"], "condition": row["condition"],
                        "before": rotation_branch(canonical["T_target_raw"]),
                        "after": rotation_branch(canonical["T_target"]),
                        "T_target_raw": canonical["T_target_raw"], "T_target": canonical["T_target"],
                        **canonical["target_symmetry"]})

    def aggregate(items):
        return {"episodes": len(items), "before": dict(Counter(x["before"] for x in items)),
                "after": dict(Counter(x["after"] for x in items)),
                "applied_group": dict(Counter(x["group_element"] for x in items))}

    return {"mode": D2_CAMERA, "all": aggregate(details),
            "by_condition": {condition: aggregate([x for x in details if x["condition"] == condition])
                             for condition in sorted({x["condition"] for x in details})},
            "episodes": details}


def prepare_dataset(data_root, output, checkpoints, expected_episodes=36):
    data_root, output = Path(data_root).expanduser().resolve(), Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError("Choose a new D2 data directory; existing data are never overwritten")
    if output == data_root or data_root in output.parents:
        raise ValueError("The D2 output must be outside the original data tree")
    if not checkpoints:
        raise ValueError("At least one source training checkpoint is required for hash verification")
    saved = [torch.load(path, map_location="cpu", weights_only=True) for path in checkpoints]
    config = TrainConfig(**saved[0]["config"])
    if config.target_symmetry != "none":
        raise ValueError("Source must be the legacy, uncanonicalized v2 follower dataset")
    vertices = saved[0]["obstacle_vertices_m"]
    vertices = None if vertices is None else np.asarray(vertices, dtype=np.float64)
    episodes, report = load_episodes(data_root, vertices, config)
    if report["configuration_errors"] or len(episodes) != expected_episodes:
        raise ValueError(f"Expected {expected_episodes} accepted demonstrations, got {len(episodes)}")
    for checkpoint in saved:
        if episode_identities(report["used"]) != episode_identities(checkpoint["episodes"]):
            raise ValueError("Source data differ from checkpoint training episodes/hashes; use demos_follower for v2")
        if TrainConfig(**checkpoint["config"]).data_options() != config.data_options():
            raise ValueError("Source checkpoints have different data preprocessing")
        if checkpoint["obstacle_vertices_m"] != saved[0]["obstacle_vertices_m"]:
            raise ValueError("Source checkpoints have different obstacle meshes")
    if len({ep.path.name for ep in episodes}) != len(episodes):
        raise ValueError("Episode basenames must be unique")
    rows = []
    for ep in episodes:
        meta = read_json(ep.path / "meta.json")
        description = str(meta.get("action", ""))
        if "follower" not in description or "t+1" not in description or "interpolat" not in description:
            raise ValueError(f"{ep.path.name}: expected v2 interpolated follower t+1 target provenance")
        rows.append({"episode": ep.path.name, "condition": ep.condition,
                     "perception": read_json(ep.path / "perception.json")})
    statistics = summarize_rotations(rows)
    # This experiment expects all 36 poses away from the chart boundaries and
    # in one diagonal-sign branch. Refuse to silently continue with other data.
    if set(statistics["all"]["after"]) != {"-/+/-"}:
        raise ValueError("Dataset is outside the audited camera chart; inspect geometry before training")
    output.mkdir(parents=True, exist_ok=False)
    for ep, row in zip(episodes, rows):
        destination = output / ep.path.name
        destination.mkdir()
        for name in ("meta.json", "lowdim.npz"):
            shutil.copy2(ep.path / name, destination / name)
            if file_sha256(destination / name) != ep.source_hashes[name]:
                raise ValueError(f"{ep.path.name}/{name} changed during copying")
        if file_sha256(ep.path / "perception.json") != ep.source_hashes["perception.json"]:
            raise ValueError("Source perception changed during preparation")
        shutil.copy2(ep.path / "perception.json", destination / "perception_raw.json")
        write_json(destination / "perception.json", canonicalize_perception(row["perception"], D2_CAMERA))
        # Images and FP intermediate assets are review-only; never re-register
        # or mutate their targets through these links.
        for asset in sorted(ep.path.iterdir()):
            if asset.name not in ("meta.json", "lowdim.npz", "perception.json", "perception_raw.json"):
                (destination / asset.name).symlink_to(asset.resolve(), target_is_directory=asset.is_dir())
    new_config = replace(config, target_symmetry=D2_CAMERA)
    new_episodes, new_report = load_episodes(output, vertices, new_config)
    if len(new_episodes) != expected_episodes or new_report["excluded"]:
        raise ValueError("Derived data failed training loader QC; output is incomplete, do not train")
    by_name = {ep.path.name: ep for ep in new_episodes}
    for source in episodes:
        derived = by_name[source.path.name]
        if not (np.array_equal(source.state, derived.state) and np.array_equal(source.action, derived.action)
                and np.array_equal(source.timestamps, derived.timestamps) and source.trimming == derived.trimming):
            raise ValueError("Derived data changed states, targets, timestamps or trimming")
    result = {"status": "complete", "source_root": str(data_root), "output_root": str(output),
              "source_checkpoints": [{"path": str(Path(path).resolve()), "sha256": file_sha256(path),
                                      "config": checkpoint["config"]}
                                     for path, checkpoint in zip(checkpoints, saved)],
              "source_training_hashes_verified": True,
              "lowdim_and_meta_byte_identical": True, "states_actions_timestamps_trimming_identical": True,
              "source_episodes": report["used"], "source_excluded": report["excluded"],
              "derived_episodes": new_report["used"], "statistics": statistics,
              "note": "Pose canonicalization audit, not evidence of completed retraining or robot success"}
    write_json(output / "canonicalization_report.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, default=36)
    args = parser.parse_args()
    result = prepare_dataset(args.data_root, args.out, args.checkpoints, args.expected_episodes)
    import json
    print(json.dumps({"status": result["status"], "output_root": result["output_root"],
                      "all": result["statistics"]["all"],
                      "by_condition": result["statistics"]["by_condition"]}, indent=2))


if __name__ == "__main__":
    main()
