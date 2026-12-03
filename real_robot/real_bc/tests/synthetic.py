"""Generate deterministic fake recorder files, never real-robot demonstrations."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np

from real_bc.io_utils import write_json


class ConstantFK:
    """Explicit fake for unrelated pipeline tests; never a production fallback."""
    metadata = {"class": "test_constant_fk", "z_mm": 250.0}

    def z(self, q):
        return 250.0


def mock_floor_fields():
    return {"min_flange_z_mm": 200.0,
            "z_floor_calibration": {"schema_version": 1, "min_flange_z_mm": 200.0, "fk": ConstantFK.metadata}}


def box_vertices():
    return np.asarray(list(product((-0.135, 0.135), (-0.0275, 0.0275), (-0.1025, 0.1025))))


def generate(root, frames=46):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "obstacle_vertices_m.npy", box_vertices())
    for i, condition in enumerate(("none", "low", "high")):
        folder = root / f"ep_{i:04d}_{condition}"
        folder.mkdir(exist_ok=False)
        phase = np.linspace(0, 2 * np.pi, frames)
        state = np.stack([0.15 * np.sin(phase + j / 5) for j in range(6)]
                         + [0.025 + 0.015 * np.cos(phase)], axis=1).astype(np.float32)
        action = state.copy()
        action[:, :6] += 0.03 * np.cos(phase)[:, None] + 0.01 * i
        action[:, 6] = 0.025 + 0.014 * np.cos(phase + 0.1)
        np.savez_compressed(folder / "lowdim.npz", t=1000 + np.arange(frames) / 30,
                            cam_timestamp_ms=np.arange(frames) * 1000 / 30,
                            cam_frame_number=np.arange(frames), state=state, action=action,
                            joint_names=np.array(["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]))
        target = np.eye(4)
        target[:3, 3] = [0.1, 0.05, 0.7]
        obstacle = np.eye(4)
        obstacle[:3, 3] = [0.2, 0.1, 0.8]
        if condition == "low":
            obstacle[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        perception = {"T_target": target.tolist(),
                      "qc": {"perception_failed": False, "obstacle_bumped": False},
                      "synthetic": True}
        if condition != "none":
            perception.update(T_obs_first=obstacle.tolist(), T_obs_last=obstacle.tolist())
        write_json(folder / "perception.json", perception)
        write_json(folder / "meta.json", {"condition": condition, "placement": "SYNTHETIC",
                                         "keep": True, "n_frames": frames,
                                         "duration_s": frames / 30, "image_stride": 30,
                                         "dropped_camera_frames": 0,
                                         "units": {"joints": "rad", "gripper": "m"},
                                         "synthetic": True})
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.out)
    print(f"Synthetic lowdim/perception fixtures written to {args.out}")
