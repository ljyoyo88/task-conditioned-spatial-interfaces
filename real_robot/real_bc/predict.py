"""Predict recorded-episode chunks offline; never import or connect to hardware."""
import argparse
from pathlib import Path
import numpy as np

from .dataset import qc_reasons, validate_units
from .io_utils import read_json
from .policy import Policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    policy = Policy(args.checkpoint, args.device)
    meta = read_json(args.episode / "meta.json")
    validate_units(meta.get("units"))
    perception = read_json(args.episode / "perception.json")
    if qc_reasons(perception, obstacle_bump_threshold_m=policy.config.obstacle_bump_threshold_m,
                  vertices=policy.vertices):
        parser.error("Episode perception failed QC")
    policy.begin_episode(perception, meta["condition"])
    with np.load(args.episode / "lowdim.npz", allow_pickle=False) as source:
        state = source["state"].copy()
    anchors = np.arange(0, len(state), policy.config.n_action_steps)
    chunks = np.stack([policy.predict_chunk(state[t]) for t in anchors])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as output:
        np.savez_compressed(output, anchors=anchors, actions_rad_m=chunks, fps=policy.config.fps)
    print(f"Saved {len(chunks)} chunks of shape {chunks.shape[1:]} to {args.out}")


if __name__ == "__main__":
    main()
