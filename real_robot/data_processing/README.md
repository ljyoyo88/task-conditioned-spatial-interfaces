# Data processing

Pipeline from teleoperated recordings to the training-ready v3 dataset. Run commands from the
repository root.

Steps 1 and 2, and the SAM 2 / FoundationPose calls in step 3, use lab-provided scripts that are
**not included in this release**. They are described here so the data format and processing can
be reproduced.

## 1. Recording format (lab recorder, not included)

The teleoperation recorder writes each episode as:

```text
recordings/camera_info.json
recordings/ep_0007_low/
  meta.json            {"condition": "low", "placement": "p03", "keep": true, ...}
  lowdim.npz           t[T] (s), state[T,7], action[T,7]: six joints (rad) + gripper (m)
  init_target_rgb.png / init_target_depth.png
  rgb/ depth/
```

`real_bc/dataset.py` loads, validates and filters episodes. It excludes `_DISCARDED` directories,
`keep=false`, failed QC, non-finite values, bad units or shapes, and non-increasing timestamps,
then fits normalisation statistics.

## 2. Follower-space action labels (data v2; lab script, not included)

The recorded `action` is the leader-arm reading. For v2, it is replaced by the follower's own next
state:

- `action'[t] = state[t+1]`, with the last frame repeated at the end.
- Each channel is processed independently. A run of at most 6 repeated values is treated as a
  stale reading, but only when it has valid endpoints on both sides; it is then interpolated
  using the actual timestamps.
- Longer holds, and a repeated run at the end with no right endpoint, are kept unchanged.
- The input `state` is unchanged. The original leader action is kept as `master_action`.

## 3. Perception: SAM 2 masks and FoundationPose poses

```bash
python -m real_bc.perception_prep \
  --data-root demos_follower/ \
  --boxes real_bc/boxes.json \
  --interfaces lab_interfaces.json \
  --target-mesh /path/to/ice_tea_carton.obj \
  --obstacle-mesh /path/to/obstacle_wall.obj \
  --stage all --out perception_review/
```

`lab_interfaces.json` gives the command lines for the box-prompted SAM 2 mask script and the
single-frame FoundationPose registration script. The output is `perception.json` per episode with
`T_target`, `T_obs_first` and QC flags, plus `summary.json`/`summary.csv` and review contact
sheets. FoundationPose runs either in a persistent worker (`fp_worker.py` / `fp_client.py`) or as
a subprocess. `fp_equivalence.py` checks that the two modes give the same result.

## 4. D2 canonicalisation (data v3)

This step maps each initial target rotation to a fixed branch of the carton's D2 symmetry group
(rule `d2_camera_v1`). Before writing anything, it checks the input files against the hashes
stored in the v2 checkpoints:

```bash
python -m real_bc.canonicalize_targets \
  --data-root demos_follower/ --out demos_follower_d2_v3/ \
  --checkpoints runs/real_v2_S/S_seed17/final_z_floor.pt runs/real_v2_SG/SG_seed17/final_z_floor.pt \
  --expected-episodes 36
```

## Placement boxes (deployment perception)

`calibrate_placement_boxes.py` (`capture`, `picker`, `declare`) produces the frozen tight target
boxes used as the one predeclared perception fallback at deployment.
