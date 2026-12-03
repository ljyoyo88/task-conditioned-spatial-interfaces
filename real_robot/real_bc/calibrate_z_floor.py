"""Add height calibration to a COPY of an existing checkpoint, without retraining."""
import argparse
from collections import Counter
from pathlib import Path

import torch

from .config import TrainConfig
from .dataset import load_episodes
from .io_utils import file_sha256, write_json
from .train import save_checkpoint
from .z_floor import calibrate_training_floor, load_piper_fk


def calibrate_checkpoint(checkpoint_path, data_root, output, *, fk=None):
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError("Choose a new output checkpoint; the original is never overwritten")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = TrainConfig(**checkpoint["config"])
    vertices = checkpoint.get("obstacle_vertices_m")
    if vertices is not None:
        import numpy as np
        vertices = np.asarray(vertices, dtype=np.float64)
    episodes, report = load_episodes(data_root, vertices, config)
    # Allow moving the dataset to the lab, but require the same accepted episodes
    # and byte-identical recorded states, metadata, and perception used to train.
    def identities(rows):
        return Counter((Path(row["path"]).name, row["condition"],
                        tuple(sorted(row["sha256"].items()))) for row in rows)
    if report["configuration_errors"] or identities(report["used"]) != identities(checkpoint["episodes"]):
        raise ValueError("Calibration data differ from the checkpoint's accepted training episodes/hashes")
    calibration = calibrate_training_floor(episodes, fk if fk is not None else load_piper_fk())
    checkpoint.update(min_flange_z_mm=calibration["min_flange_z_mm"], z_floor_calibration=calibration,
                      z_floor_parent_checkpoint_sha256=file_sha256(checkpoint_path))
    output.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(output, checkpoint)
    write_json(output.with_suffix(".z_floor.json"), calibration)
    return calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = calibrate_checkpoint(args.checkpoint, args.data_root, args.out)
    print(f"Training flange minimum: {result['min_flange_z_mm']:.6f} mm "
          f"from {result['frames']} follower states; wrote {args.out}")


if __name__ == "__main__":
    main()
