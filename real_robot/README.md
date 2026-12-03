# real_bc: behaviour cloning on a real Piper arm (thesis code)

Code for the real-robot experiments in the thesis: a small Transformer behaviour-cloning policy
trained on 36 teleoperated demonstrations, in two variants (Base/`S` and Aug/`SG`, where SG adds
FoundationPose obstacle geometry). The repository also covers the deployment and evaluation
stack, plus the nearest-neighbour retrieval baseline (Batch R).

No data, checkpoints or trial logs are included; see [What is not included](#what-is-not-included).

## Layout

```text
real_bc/                 Python package (run as `python -m real_bc.<module>`)
  tests/                 synthetic-only unit tests (no camera, CAN bus or robot)
data_processing/         README: recording -> follower targets -> SAM/FoundationPose -> D2
training/                README: training, height-floor calibration, offline prediction
evaluation/              README: deployment, trial scoring, summaries, retrieval baseline
  launchers/             archived batch launchers used for Batch A / B / R
```

The package is kept flat, with the same module names and layout as the code used in the
experiments. The stage folders document which modules belong to each stage:

| Stage | Modules in `real_bc/` |
| --- | --- |
| Shared core | `config`, `features`, `model`, `policy`, `target_symmetry`, `runtime`, `io_utils`, `z_floor`, `lab_interfaces` |
| Data processing | `dataset`, `perception_prep`, `canonicalize_targets`, `fp_worker`, `fp_client`, `fp_equivalence`, `placement_boxes`, `calibrate_placement_boxes` |
| Training | `train`, `calibrate_z_floor`, `audit_z_floor`, `predict` |
| Evaluation | `deploy_bc`, `temporal_ensemble`, `fresh_head`, `exit_safety`, `capture_frame`, `perception_gate`, `pose_quality`, `perception_gate_audit`, `release_stop`, `release_shadow`, `audit_release_stop`, `trial_metrics`, `eval_summary`, `h1_eval`, `perception_eval_summary`, `nearest_demo`, `nearest_demo_replay`, `nearest_replay_adapter`, `retrieval_preflight`, `retrieval_replay` |

## Differences from the code used in the thesis

The algorithms, recipes and control logic are unchanged. For this release:

- Usernames, home directories, lab account paths and the camera serial were replaced with
  placeholders or configuration variables (see [Configuration](#configuration)). This affects
  `lab_interfaces.py`, `lab_interfaces.example.json`, `fp_equivalence.example.json`,
  `budget_audit.json` and `evaluation/launchers/run_v3_eval.py`.
- The lab-provided scripts were removed, and the tests that exercise them are skipped (see
  [What is not included](#what-is-not-included)).
- A few tests were adapted to the new layout.

**As a result, file SHA-256 hashes differ from the frozen-release manifests cited in the
thesis.** In particular, `train.py` records the hash of `budget_audit.json` in each checkpoint, so
checkpoints trained with this release carry a different `audit_sha256` than the thesis models.

## Environment

The experiments used Python 3.10 + PyTorch 2.2.1 (CUDA 12.1, RTX 2080 Ti). The tests also pass on
Python 3.13 + PyTorch 2.9.1 (CPU).

```bash
pip install -r real_bc/requirements-dev.txt          # numpy<2 for torch 2.2.1
# exact versions used for the compatibility run:
pip install -r real_bc/requirements.txt -c real_bc/constraints-torch221.txt
```

`piper_sdk` (forward kinematics for the height floor) is only needed for training calibration
and deployment; tests use a fake FK. SAM 2, FoundationPose and LeRobot are external
dependencies, called as subprocesses through `lab_interfaces.json`.

## Configuration

Machine-specific settings are read from environment variables; the defaults are placeholders.

| Variable | Meaning | Placeholder default |
| --- | --- | --- |
| `REAL_BC_LAB_DIR` | Folder with the lab scripts, `fp_env.sh` and `foundationpose_workspace/` | `/path/to/lab` |
| `REAL_BC_ROBOT_PYTHON` | Python of the robot / LeRobot environment | `/path/to/envs/robot/bin/python` |
| `REAL_BC_SAM_PYTHON` | Python of the SAM 2 environment | `/path/to/envs/sam2/bin/python` |
| `REAL_BC_CAMERA_SERIAL` | Allowed RealSense D435 serial | `<D435_SERIAL>` |

The camera serial works as an allow-list: capture refuses any camera whose reported serial does
not match, so capture stays disabled until the variable is set. Generate a configuration file
with:

```bash
python -m real_bc.lab_interfaces --write-config lab_interfaces.json --scripts-dir /path/to/lab
```

`real_bc/boxes.json` holds the pixel prompt boxes for the original camera placement; re-draw them
for a new setup.

## Tests

```bash
python -m pytest real_bc/tests        # 223 passed, 68 skipped (no hardware required)
```

65 of the skips are tests that run the lab-provided scripts against mocks; their skip reason says
so. If you have those scripts, put them in `real_bc/reference_lab/` and the tests run again. The
other three skips need `piper_sdk`, a CUDA GPU, or a real FoundationPose setup.

## What is not included

- **Lab-provided data-collection and annotation scripts.** These are not part of this release:
  teleoperation recording (`record_demo.py`), SAM 2 mask annotation (`sam2_mask.py`),
  FoundationPose registration (`register_one.py`), leader-to-follower label conversion
  (`make_follower_targets.py`), and the arm safety and replay helpers (`piper_safety.py`,
  `replay_demo.py`). `real_bc` calls them through the paths in `lab_interfaces.json`, and
  [data_processing/README.md](data_processing/README.md) describes what each one does.
- Demonstrations, trial recordings and images.
- Trained checkpoints.
- Per-trial verification outputs and post hoc diagnostic analyses, apart from one practice-trial
  statistics file (`real_bc/verification/`) that a symmetry test reads as a fixture.
- Internal runbooks and the deviation log.

## License

[MIT](LICENSE).
