# Evaluation

## Single trial (`real_bc/deploy_bc.py`)

By default a trial is a dry run against a mock robot. `--go` enables the real adapters, and motion
still waits for the operator to confirm the perception overlay. Live runs also need the lab's
`piper_safety.py` (and `replay_demo.py` for Batch R), set in `lab_interfaces.json`. These scripts
are not included in this release.

```bash
python -m real_bc.deploy_bc --checkpoint runs/real_v3_d2/SG_seed17/final_z_floor.pt \
  --interfaces lab_interfaces.json --boxes real_bc/boxes.json \
  --target-mesh /path/to/ice_tea_carton.obj --obstacle-mesh /path/to/obstacle_wall.obj \
  --condition low --placement p03 --out eval/trial_001
```

The control path is built from these modules:

- **Action chunking:** `temporal_ensemble.py` combines overlapping chunks; `fresh_head.py` is the
  Batch B head-0 variant.
- **Command limits:** per-step limits and the FK height guard (`z_floor.py`). Any joint discrepancy
  above 0.25 rad aborts the trial.
- **Perception acceptance:** the pose gate (`perception_gate.py`, `pose_quality.py`), calibrated
  on the training demonstrations.
- **Release detection:** `release_shadow.py` logs candidate releases only. `release_stop.py`
  exists but was never enabled.
- **Shutdown:** `exit_safety.py` opens the gripper and returns the arm on exit.

## Scoring and summaries

| Module | Purpose |
| --- | --- |
| `trial_metrics.py` | Operator annotation of obstacle crossing and failure stage |
| `eval_summary.py` | Frozen paired placement plan (`--make-plan`), Wilson intervals, failure accounting |
| `h1_eval.py` | H1 crossing scoring (`annotate`, `summary`) |
| `perception_eval_summary.py` | First-attempt end-to-end versus perception-qualified results |
| `perception_gate_audit.py` | Builds the training-bound gate reference and audits completed trials |
| `audit_release_stop.py` | Offline replay of the release rule against demonstrations |

## Retrieval baseline (Batch R)

`nearest_demo.py` runs a fixed 1-NN search over the same S/SG geometry inputs.
`retrieval_replay.py`, `nearest_replay_adapter.py` and `retrieval_preflight.py` replay the
selected demonstration's follower trajectory unchanged, with no alignment or retargeting.

## `launchers/`

These are archived batch launchers, kept as a record of how each batch was run. Only the lab
paths in `run_v3_eval.py` were replaced with configuration variables:

| File | Batch |
| --- | --- |
| `run_v3_eval.py` | Batch A: practices and the 30-trial paired order |
| `run_batch_b.py` | Batch B practice, head-0 controller |
| `run_batch_r.py` | Batch R retrieval replay |
| `run_retrieval_extension.py` | Exploratory R extension (5 S/low + 5 SG/none) |

They expected to run from inside a frozen release directory on the lab machine, with hash
manifests and bound checkpoints, so they do not run standalone. In `run_v3_eval.py`, the lab
root and the interpreter come from `REAL_BC_LAB_DIR` and `REAL_BC_ROBOT_PYTHON`. The unit
tests import them to check plan ordering and binding logic.
