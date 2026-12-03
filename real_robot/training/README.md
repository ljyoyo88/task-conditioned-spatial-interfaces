# Training

The model is shared by both variants: a slot-based Transformer with 801,641 parameters
(`real_bc/model.py`, `real_bc/policy.py`). It predicts 15-step action chunks from two geometry
slots (target, obstacle) and the measured joint state. Base (`S`) keeps the obstacle slot but
zeros it after normalisation, so both variants have identical shapes and the same seeded
initialisation.

## Recipe used for the thesis models (v3)

The data has 36 accepted demonstrations. Training runs 120,000 updates at seed 17, with warmup
and cosine decay up to update 12,000 and a constant 1e-5 afterwards. There is no validation split
and no early stopping; the final checkpoint is used.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8        # set automatically if unset
python -m real_bc.train \
  --data-root demos_follower_d2_v3/ --out runs/real_v3_d2/ \
  --obstacle-mesh /path/to/obstacle_wall.obj \
  --arms S SG --seeds 17 --updates 120000 --device cuda:0 --threads 4 \
  --target-symmetry d2_camera_v1 \
  --trim-stationary --trim-velocity-threshold 0.02 \
  --trim-gripper-velocity-threshold 0.002 --trim-min-frames 5 \
  --obstacle-bump-threshold-mm 10
```

`--check-data` validates the dataset and exits without training. `--resume` continues from a
saved state and refuses changed data.

## Height-floor calibration

This step writes a copy of the checkpoint that also stores the minimum flange height seen in the
demonstrations, computed with Piper SDK FK. The deployment height guard enforces that floor minus
a 5 mm margin.

```bash
python -m real_bc.calibrate_z_floor --checkpoint runs/real_v3_d2/S_seed17/final.pt \
  --data-root demos_follower_d2_v3/ --out runs/real_v3_d2/S_seed17/final_z_floor.pt
```

`audit_z_floor.py` replays the recorded follower feedback through the deployment guard to check
for spurious triggers.

## Offline prediction

```bash
python -m real_bc.predict --checkpoint runs/real_v3_d2/SG_seed17/final_z_floor.pt \
  --episode demos_follower_d2_v3/ep_0007_low --out pred.npz
```
