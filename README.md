# What Information Is Sufficient? Task-Conditioned Spatial Interfaces for Low-Data Robot Manipulation

[![tests](https://github.com/ljyoyo88/task-conditioned-spatial-interfaces/actions/workflows/tests.yml/badge.svg)](https://github.com/ljyoyo88/task-conditioned-spatial-interfaces/actions/workflows/tests.yml)

When robot demonstrations are scarce, what scene information does a manipulation policy need, and how much does the choice of policy matter once it has that information?

**Author:** Jiayu Liang

Based on my Master of Computer Science thesis, University of Sydney, 2026 (available on request).

## TL;DR

- **Question.** With about a dozen demonstrations, I give policies a structured input that separates the task (what to move, where to put it), the surrounding scene geometry and the robot's own state. I then supply, withhold or corrupt the scene geometry while everything else stays fixed. The study covers three simulated tasks (LIBERO / robosuite / MuJoCo) and one task on a real arm.
- **Simulation findings.** Scene geometry helps only when it matches the actual scene. On the main task (T1), a small policy succeeds in 36/36 episodes with matching geometry, but only 18/36 with no geometry or with geometry from a different scene. Removing one expected barrier from the input is worse than never providing geometry at all (0–2% vs 27%). Given the same structured input and 12 demonstrations, a 1.3M-parameter behaviour-cloning (BC) policy stays within a 10-point margin, fixed before testing, of a SmolVLA-based vision-language-action (VLA) policy with 100M trainable parameters. The difference is −1.7 points, with a one-sided 95% upper bound of +0.95. Doubling the training budget for one seed moves the gap to +5.5 points in the VLA's favour.
- **Real robot.** On an AgileX Piper arm, the learned policies failed all 30 qualified runs. With the same inputs, nearest-neighbour retrieval picked a demonstration with the correct obstacle condition in 30/30 cases, and replaying the retrieved demonstrations succeeded in 15/19 runs. Diagnostics show that the policies fit their demonstrations offline but drift from them early in closed loop, in most cases before any grasp.
- **What I built.** Custom simulated scenes with a scripted demonstration teacher, train/validation/test layout splits and up to 1,507 demonstrations; a strict success scorer; the structured slot interface; a small Transformer BC policy and a SmolVLA adaptation that replaces image and language tokens with the same slots; and closed-loop evaluation with paired-family bootstrap analysis. For the real robot: 36 teleoperated demonstrations, perception with SAM 2 and FoundationPose, rebuilt supervision labels, admission checks and deployment safety guards.

## Key results

**T1: obstacle-dependent pick-and-place, original 12 demonstrations, 12,000 updates** (Thesis Table 5.3)

| Policy / input | Seen configurations | Designed perturbations (±20 mm) |
| --- | --- | --- |
| VLA, Base (no scene geometry) | 18/36 (50.0%) | 6/16 (37.5%)* |
| VLA, Aug (matching geometry) | **34/36 (94.4%)** | **14/16 (87.5%)*** |
| VLA, Aug-mismatched (geometry from another scene) | 20/36 (55.6%) | — |
| VLA, Raw (RGB + language) | 23/36 (63.9%) | — |
| BC, Base | 18/36 (50.0%) | 15/48 (31.3%) |
| BC, Aug | **36/36 (100.0%)** | **45/48 (93.8%)** |
| BC, Aug-mismatched | 18/36 (50.0%) | 16/48 (33.3%) |

Successes / episodes. Seen configurations: 3 training seeds × 12 configurations. *VLA perturbations use seed 17 only. "—" means not evaluated.

With matching scene geometry, both policies rise from about 50% to 94–100% on seen configurations. Geometry from the wrong scene performs about as poorly as no geometry.

![Simulated tasks](docs/figures/tasks_sim.jpg)

*The three simulated tasks. In T1 (a–c), the obstacle's opening decides the path to the basket. In T2 (d), the occupied regions decide where the object must go. In T3 (e), two routes are both valid.*

![T1 results by obstacle condition](docs/figures/t1_by_condition.png)

*Results by obstacle condition. With no obstacle, all inputs usually succeed. When an opening constrains the path, only matching geometry keeps succeeding (12/12 for both policies), while the other inputs drop to 1–5 of 12.*

![VLA minus BC difference](docs/figures/vla_minus_bc.png)

*Success-rate difference, VLA minus BC, with identical inputs and demonstrations. On the held-out test, the VLA's advantage is bounded below 1 point, well inside the pre-set 10-point margin. Training one seed for twice as long moves the gap to +5.5 points for the VLA.*

![Real-robot task conditions](docs/figures/tasks_real.jpg)

*The real-robot task. An AgileX Piper arm moves a tea carton to a taped destination with no obstacle, a low obstacle (5.5 cm) or a high one (27 cm). The learned policies failed all 30 qualified runs, while replaying retrieved demonstrations succeeded in 15 of 19.*

## Repository structure

```text
.
├── sim/            Simulation study (T1–T3)            → sim/README.md
├── real_robot/     Real-robot study (T4)                → real_robot/README.md
├── docs/figures/   Figures used in this README
├── .github/        CI: runs both test suites on CPU
└── LICENSE
```

### [sim/](sim/README.md)

- `rank1_controlled/`: the Python package. It covers scene construction and the scripted teacher (`scene/`), success scoring (`scoring/`), layout-pool generation and demonstration collection (`dataset/`), the Base / Aug / Aug-mismatched inputs (`interfaces/`) and the BC policy with training and closed-loop rollout (`bc/`). The SmolVLA arms are in `smolvla/`, as executed.
- `scripts/`: data generation, BC training, evaluation and figure scripts.
- `tests/`: unit, regression and end-to-end tests.
- `configs/`: scene, teacher, collection, scoring and T1 BC settings.
- `data/t1/`: training arrays for the original 12 T1 demonstrations (about 170 KB).
- `results/`: saved outcomes. `t1_episodes.csv` has per-episode T1 results, `h2_forest.csv` has the VLA-minus-BC differences, and `scaling.csv` has the BC data-scaling results.

### [real_robot/](real_robot/README.md)

- `real_bc/`: the Python package. It covers the BC policy for the Piper arm (Base and Aug inputs) and perception preparation with SAM 2 and FoundationPose. It also covers label rebuilding, training, deployment with its safety checks, and the retrieval-and-replay baseline.
- `real_bc/tests/`: tests that use synthetic inputs only, with no camera, CAN bus or robot.
- `data_processing/`, `training/`, `evaluation/`: a README for each stage, plus the archived batch launchers.

## How to run

The fastest check needs no GPU, simulator or extra packages. It rebuilds the T1 table, per seed, from the saved per-episode results:

```bash
cd sim
python3 scripts/evaluate.py table
```

This prints every cell of the table above except the two seed-17 VLA perturbation entries, which are not in the saved results.

`sim/` and `real_robot/` have separate environments. Use a fresh virtual environment for each.

**Simulation** (Python 3.13). To run the tests and train a BC policy on CPU (about 2 minutes), install the pinned packages first:

```bash
cd sim
pip install -r requirements.txt
python -m unittest discover -s tests -t tests
python scripts/train.py --arm SG --seed 17
```

Closed-loop evaluation also needs a LIBERO asset configuration. See [sim/README.md](sim/README.md).

**Real robot.** The tests use synthetic inputs, so no robot, camera or GPU is needed. The experiments ran on Python 3.10, and the tests also pass on 3.13:

```bash
cd real_robot
pip install -r real_bc/requirements-dev.txt
python -m pytest real_bc/tests
```

Deployment needs the Piper arm, a RealSense camera and the lab configuration described in [real_robot/README.md](real_robot/README.md).

## Scope

### Re-checked for this release

These checks ran on CPU, and CI reruns both test suites on every push. [sim/README.md](sim/README.md) has the full table.

- **Automated tests** (`sim/tests/`) cover:
  - scoring and barrier geometry;
  - the three input types;
  - BC model size and loss;
  - first-update training losses, which match the thesis logs bit for bit;
  - an end-to-end simulator run;
  - the T1 table rebuilt from `sim/results/`;
  - figure rendering.
- **One-off checks:**
  - A full 12,000-update BC training run reproduced the thesis checkpoint bit for bit.
  - Replaying the nine thesis BC checkpoints in simulation matched all 108 saved seen-configuration episodes exactly.
- **Real-robot tests** (`real_robot/real_bc/tests/`) run on synthetic inputs and cover features, training, deployment guards, perception gates and retrieval. Tests that need the lab-provided scripts or the Piper SDK are skipped.

### Reported as executed, not re-run here

- **SmolVLA code** (`sim/rank1_controlled/smolvla/`) is included as executed. The only changes are rewired import paths and removed seal/hash checks. It was not re-run, because it needs a CUDA GPU and LeRobot. The SmolVLA rows come from the saved results.
- **Other simulation studies** come from the thesis; their code is not included. These are the held-out VLA-vs-BC test, the 24k-update continuation, BC scaling, the observation-error studies, the retrieval studies, T3 and the Raw input.
- **All real-robot results.** The real-robot code is as executed, with only placeholders substituted for lab paths and the camera serial, so file hashes differ from those cited in the thesis. The thesis documents protocol changes made after results were seen. The real-robot study is exploratory, and the cause of the learned-policy failures remains unresolved.

### Not included

- Lab-specific scripts: robot drivers, CAN-bus and camera setup, and launch scripts.
- Demonstration datasets, apart from the small T1 training arrays above; raw recordings, rollouts and videos.
- Model checkpoints, the SmolVLA weights, and the LIBERO, SAM 2 and FoundationPose assets. Get these from their upstream projects.

## Licence

MIT. See [LICENSE](LICENSE). © 2026 Jiayu Liang.
