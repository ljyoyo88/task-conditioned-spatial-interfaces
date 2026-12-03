"""Compare resident FP against the supplied one-shot CLI on identical real inputs.

Runs registration only, never camera/robot code. Execute from the CPU main
Python; register_argv/fp_env_script select the separate FoundationPose env.
"""
import argparse
from pathlib import Path

import numpy as np

from .io_utils import read_json, write_json
from .lab_interfaces import CommandBackend


def check_manifest(manifest_path, output):
    manifest_path = Path(manifest_path).expanduser().resolve()
    manifest = read_json(manifest_path)
    config_path = Path(manifest["interfaces"]).expanduser()
    if not config_path.is_absolute():
        config_path = manifest_path.parent / config_path
    config = read_json(config_path)
    cases = manifest["cases"]
    required = ("rgb_path", "depth_path", "mask_path", "camera_info_path", "mesh_path")
    cases = [{key: str((manifest_path.parent / Path(row[key]).expanduser()).resolve()) for key in required}
             for row in cases]
    if len({case["mesh_path"] for case in cases}) != 2:
        raise ValueError("Provide cases for exactly two meshes (carton and obstacle)")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Use a new dedicated worker so load/cache counts are attributable to this test.
    worker_config = {**config, "fp_mode": "worker", "fp_worker_dir": None, "fp_worker_fallback": False}
    original_config = {**config, "fp_mode": "subprocess"}
    rows = []
    with CommandBackend(worker_config) as worker, CommandBackend(original_config) as original:
        # Repeat all inputs after interleaving meshes to check cached state too.
        for index, case in enumerate(cases + cases):
            values = {**case, "crop": 320}
            resident_path, original_path = output / f"worker_{index}.npy", output / f"original_{index}.npy"
            diagnostic = worker.register(**values, pose_path=resident_path, log_path=output / f"worker_{index}.log")
            original.register(**values, pose_path=original_path, log_path=output / f"original_{index}.log")
            current, reference = np.load(resident_path), np.load(original_path)
            translation_m = float(np.linalg.norm(current[:3, 3] - reference[:3, 3]))
            cosine = (np.trace(current[:3, :3].T @ reference[:3, :3]) - 1) / 2
            rotation_deg = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
            rows.append({"case": index % len(cases), "repeat": index // len(cases),
                         "translation_error_m": translation_m, "rotation_error_deg": rotation_deg,
                         "passed": translation_m < .001 and rotation_deg < 1.0,
                         "worker": diagnostic})
            # Preserve partial measurements even if a later registration fails.
            write_json(output / "progress.json", rows)
    cache = rows[-1]["worker"]["registration_worker"]["cache"]
    cache_ok = (cache["scorer_loads"] == cache["refiner_loads"] == cache["contexts"] == 1
                and cache["estimators"] == cache["estimator_builds"] == 2)
    report = {"passed": cache_ok and all(row["passed"] for row in rows), "cache_passed": cache_ok,
              "translation_tolerance_m_exclusive": .001, "rotation_tolerance_deg_exclusive": 1.0,
              "max_translation_error_m": max(row["translation_error_m"] for row in rows),
              "max_rotation_error_deg": max(row["rotation_error_deg"] for row in rows), "comparisons": rows}
    write_json(output / "equivalence.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    result = check_manifest(args.manifest, args.out)
    print(f"FP equivalence: {'PASS' if result['passed'] else 'FAIL'}; "
          f"translation {result['max_translation_error_m'] * 1000:.6g} mm, "
          f"rotation {result['max_rotation_error_deg']:.6g} deg; {args.out / 'equivalence.json'}")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
