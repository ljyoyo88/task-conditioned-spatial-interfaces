# Scene geometry as policy input for obstacle-aware pick-and-place

Simulation code from my master's thesis. A Franka Panda in a custom LIBERO / robosuite / MuJoCo scene must pick a requested object (alphabet soup or cream cheese) and place it in a basket. Two barrier pieces between the table and the basket leave either no obstacle (`clear`) or a gap on the left or right (`left_opening`, `right_opening`), so the route depends on scene geometry that the instruction does not mention.

The question is how much an explicit, numeric description of the scene helps, and whether a large pretrained vision-language-action model (SmolVLA) gains anything over a small policy trained from scratch when both receive the same information.

**Input arms.** Every policy sees the same proprioception plus 10 × 13 numeric *slots* (box centre, rotation, extent, validity). The first two slots hold the requested object and the destination region; the other eight hold the remaining objects and barrier pieces.

| Thesis name | Code name | Scene slots |
|---|---|---|
| Base | `S` | zeroed: task geometry only |
| Aug | `SG` | the scene's true geometry |
| Aug-mismatched | `SGshuffle` | geometry of a different scene with the same requested object (a donor) |
| Raw | — | camera images instead of slots (SmolVLA only; code not included) |

**Policies.**
- **BC:** a randomly initialised 1.3M-parameter slot Transformer that predicts the next 10 actions ([`bc/model.py`](rank1_controlled/bc/model.py)).
- **SmolVLA:** the pretrained `lerobot/smolvla_libero` model. Its slots enter through a small learned prefix encoder ([`smolvla/prefix.py`](rank1_controlled/smolvla/prefix.py), [`structured_flow.py`](rank1_controlled/smolvla/sg_probe/structured_flow.py)).

Both policies use the same demonstrations and the same success criterion ([`scoring/events.py`](rank1_controlled/scoring/events.py)). An episode counts as a clean success only if the requested object is the first one lifted, ends up stably released in the basket, and the run triggers no task violation.

## Main results

**T1 — seen configurations.** Each policy was trained on 12 scripted demonstrations of one scene family for 12,000 updates, with three training seeds. It was then evaluated on the same 12 configurations (2 targets × 3 barrier conditions × 2 object assignments). BC was additionally evaluated on 16 physical perturbations per seed: ±20 mm shifts of the object position or of the barrier opening. The table shows clean successes per seed.

| Model | Suite | Input arm | Seed 17 | Seed 18 | Seed 19 | Pooled | Clean success |
|---|---|---|---|---|---|---|---|
| SmolVLA | seen | Base | 5/12 | 6/12 | 7/12 | 18/36 | 50.0% |
| SmolVLA | seen | Aug | 11/12 | 12/12 | 11/12 | 34/36 | 94.4% |
| SmolVLA | seen | Aug-mismatched | 7/12 | 7/12 | 6/12 | 20/36 | 55.6% |
| SmolVLA | seen | Raw (code not included) | 6/12 | 8/12 | 9/12 | 23/36 | 63.9% |
| BC | seen | Base | 6/12 | 6/12 | 6/12 | 18/36 | 50.0% |
| BC | seen | Aug | 12/12 | 12/12 | 12/12 | 36/36 | 100.0% |
| BC | seen | Aug-mismatched | 5/12 | 7/12 | 6/12 | 18/36 | 50.0% |
| BC | perturbation | Base | 7/16 | 4/16 | 4/16 | 15/48 | 31.2% |
| BC | perturbation | Aug | 16/16 | 14/16 | 15/16 | 45/48 | 93.8% |
| BC | perturbation | Aug-mismatched | 3/16 | 7/16 | 6/16 | 16/48 | 33.3% |

This is a descriptive comparison on seen configurations with three trained seeds; no intervals are reported for it. Without the scene slots (Base) or with another scene's slots (Aug-mismatched), both policies succeed mostly in the `clear` condition and rarely when they have to pass a barrier opening; with the true slots (Aug), they succeed in all three conditions (`fig_h1`).

**Figures** (run `python scripts/make_figures.py`):
- **`fig_h1`:** T1 broken down by barrier condition.
- **`fig_h2_forest`:** the paired SmolVLA − BC difference with Aug inputs on held-out families. On the one-time test set (64 families, 12k updates), the difference was −1.7 pp, with a two-sided 95% interval of −4.8 to 1.4 pp and a one-sided upper bound of 0.95 pp. That is below the 10 pp margin, which was fixed after validation and before the test. The 24k-update row is a single-seed, validation-only, post-hoc exploratory extension.
- **`fig_scaling`:** BC success on validation families against the number of training families (60k updates). Aug rises from 59% to 80–82%; Base stays at 24–29%.

The intervals in the H2 and scaling figures are the saved family-bootstrap intervals from the thesis analysis. They are not recomputed here.

## Layout

```
configs/            scene, barrier geometry, teacher, scoring, collection contract, normalization, BC run config
data/t1/            the 12 T1 training demonstrations as policy arrays + the 6 seen start states (170 KB)
results/            saved episode outcomes (T1) and summary statistics (H2 forest, scaling)
scripts/            generate_data.py · train.py · evaluate.py · make_figures.py
tests/              unit, regression and end-to-end tests (see "What was re-verified")
rank1_controlled/
  scene/            scene definition, LIBERO/MuJoCo runtime, barrier fixtures, scripted PortalTeacher
  scoring/          release-placement scorer (base) and the clean-success scorer
  dataset/          pool proposals/selection, state materialization, teacher collection, training arrays
  interfaces/       SG slot extraction/normalization (slots.py) and the S / SG / SGshuffle arms (arms.py)
  bc/               slot Transformer, training, closed-loop rollout
  smolvla/          SmolVLA arms as executed: sg_positive (Aug), s_only (Base), sgshuffle (Aug-mismatched)
```

| Role | Entry point | Main modules |
|---|---|---|
| Scene and dataset generation | `scripts/generate_data.py pool / collect / arrays` | `scene/`, `dataset/` |
| Training | `scripts/train.py --config configs/t1_bc.json` | `bc/train.py`, `interfaces/arms.py` |
| Evaluation (T1) | `scripts/evaluate.py table` / `rollout` | `bc/rollout.py`, `scoring/` |
| Figures | `scripts/make_figures.py` | `results/` |

## Quickstart

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t tests      # run from the repository root

python scripts/evaluate.py table                    # T1 from the saved episode outcomes
python scripts/make_figures.py                      # figures/fig_h1, fig_h2_forest, fig_scaling (.pdf/.png)

python scripts/train.py --arm SG --seed 17          # ~2 min on CPU -> runs/bc/SG_seed17/final.pt
python scripts/evaluate.py rollout --arm SG --seed 17 \
    --checkpoint runs/bc/SG_seed17/final.pt --out runs/eval/bc_SG_seed17.csv
python scripts/evaluate.py table --episodes runs/eval/*.csv
```

Simulation needs a LIBERO configuration that points at the LIBERO assets (`lerobot/libero-assets` on the Hugging Face Hub). Set `LIBERO_CONFIG_PATH` to a directory containing `config.yaml`, or use `~/.libero/config.yaml`. Without it, the simulator test is skipped.

**Data generation.** `generate_data.py pool` proposes layouts batch by batch and settles each family's six start states in MuJoCo. It admits a family only if every state is physically valid, merges near-duplicate layouts, and fills stratified quotas: 128 train, 32 validation and 64 test families, plus 8 + 8 donor families. `collect` runs the scripted teacher on the training and donor cells; `arrays` turns the clean demonstrations into training arrays. The thesis pool was built from 512 proposals. Its main collection yielded 1,504 clean training demonstrations for 1,536 training cells; a separate correction pass, not included here, raised that to 1,507.

The 12 T1 demonstrations come from the development family `layout_000000`, which an earlier version of the same generator produced. That family is excluded from the pool via `configs/development_families.json`. Its arrays ship in `data/t1/` so that BC training and the seen-cell rollouts run without regenerating it.

## What was re-verified for this release

All BC and simulator checks below ran on CPU on macOS (arm64) with the versions in `requirements.txt`.

| Component | Check | Status |
|---|---|---|
| Scoring and barrier geometry | the 29 original unit tests, ported (`tests/test_scoring_*.py`, `test_scene_geometry.py`) | pass |
| Interface arms, BC model | arm invariants; the SGshuffle evaluation donors re-derived from `data/t1` equal the thesis donors (`tests/test_bc.py`) | pass |
| BC training | first-update losses of all three arms bit-identical to the thesis training logs (test). Updates 1 and 300 were also checked against the thesis logs once (all arms, seed 17), and a full 12,000-update `scripts/train.py --arm SG --seed 17` run reproduced the thesis checkpoint bit for bit (one-off check) | pass |
| Training arrays | `dataset/training_arrays.py` regenerates the thesis T1 arrays bit for bit (one-off check against the original files; the result ships as `data/t1/`) | pass |
| BC evaluation | the 9 thesis BC checkpoints (3 arms × 3 seeds) replayed with `scripts/evaluate.py rollout` on the 12 seen cells: all 108 episodes match the saved T1 outcomes and step counts exactly, so the BC seen rows of T1 are reproduced in simulation (one-off check; checkpoints not shipped) | pass |
| Pool selection | all 512 proposals, seed namespaces, split assignment and 2,880 instruction episodes identical to the thesis pool (one-off check) | pass |
| Pool states, teacher collection | bit-identical to the original code when both run in the same environment (3 families, 2 teacher attempts). Compared with the September 2026 thesis run: same admission outcomes and the same teacher outcomes (2 attempts checked), but last-bit state differences (≤1e-23) and step counts off by ≤1, because the asset path and OS changed | pass, with drift noted |
| End-to-end | build a family → teacher demonstration → training arrays → BC updates → rollout (`tests/test_simulation.py`) | pass |
| T1 table, figures | every T1 count regenerated from `results/` (`tests/test_results.py`); the three figures render | pass |

**Not re-verified:**
- **SmolVLA packages (`rank1_controlled/smolvla/`):** as executed, not refactored or re-run in this release. They need LeRobot (commit `b6ec006`), Python 3.12 and a CUDA GPU, and they consume prepared run bundles whose packing scripts are not included. Here they are only checked statically: every internal import resolves (`tests/test_smolvla.py`), and they import when LeRobot is installed. The SmolVLA rows of T1 come from the saved episode outcomes.
- **The Raw arm:** its code is not included; its T1 row comes from saved outcomes.
- **Full-scale runs:** the BC perturbation suite (its scenes are not shipped), a full pool build and collection (hours of CPU), and the bootstrap intervals behind the H2 and scaling figures were not re-run.

**Edits to the as-executed SmolVLA code.**
- **Import rewiring:** module paths changed to match the new layout (`interfaces/`, `scene/`, `scoring/`, `dataset/`, `smolvla/...`).
- **Seal, hash and preflight checks removed:**
  - `core.verify()` no longer checks the sealed-bundle hashes or the pairing with the SG run.
  - Training no longer compares bindings or initialisation hashes against the preflight result.
  - The control-arm preflights no longer compare against the SG initialisation.
  - The installed LeRobot source hashes are no longer checked.
  - The GPU-model, pinned-simulator-version and graphics checks were removed.
- **Kept:** the preflight phase, because training reads its measured per-update and checkpoint timings to plan the time budget; the resume ledger; and the within-run checks (checkpoint-reload exactness, frozen weights unchanged). The runtime version pins in `runtime-lock.json` also stay, since they record the exact environment and the model loading reads the backbone revision from them.

## Other experiments in the thesis (code not included)

- **Local perturbations and framewise audits (SIM02–03):** SmolVLA under ±20 mm position changes; route/grasp/actuation audits of saved rollouts.
- **Noise boundaries (SIM05–07):**
  - per-replan pose noise;
  - obstacle-geometry errors and missing detections;
  - wrong slot binding;
  - a perception-robustness screen at 120k updates.
- **BC data and budget scaling (SIM08A–D, SIM09):**
  - 1–128 training families at 12k / 60k / 120k updates (`fig_scaling`);
  - matched Base/Aug at 120k.
- **H2 (SIM10, SIM10B, SIM11):** paired SmolVLA vs BC on 32 validation and 64 test families with a frozen 10 pp margin; a Raw-SmolVLA validation reference.
- **Training-budget sensitivity (SIM10C):** single-seed 12k → 24k continuation of Aug-SmolVLA, Raw-SmolVLA and Aug-BC.
- **Mac latency (SIM12):** model-pipeline latency decomposition.
- **Action heads (SIM13):** deterministic MSE vs conditional-flow action heads for two-route transport.
- **State refresh (SIM14):** task/scene slots frozen at the first frame, with retraining.
- **Retrieval baselines (SIM15–16):** nearest-neighbour replay from initial geometry; empty-region placement (selection vs execution).
