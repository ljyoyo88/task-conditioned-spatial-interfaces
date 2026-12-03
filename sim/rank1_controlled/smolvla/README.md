# SmolVLA arms (as executed)

These packages trained and evaluated the three SmolVLA input arms in the T1 comparison:

| Package | Thesis arm |
| --- | --- |
| `sg_positive/` | Aug (true scene geometry) |
| `s_only/` | Base (scene slots zeroed) |
| `sgshuffle/` | Aug-mismatched (scene slots from a donor scene) |
| `sg_probe/` | Shared runtime, structured-slot flow model and version pins (`runtime-lock.json`) |
| `prefix.py` | Slot prefix encoder used by all three arms |

**These packages were not re-run for this release.** They need LeRobot at commit `b6ec0060779550c0a157ae34feb89e0cf86012a8`, Python 3.12 and a CUDA GPU. They also read prepared run bundles, and the scripts that pack those bundles are not included. The SmolVLA rows of the T1 table come from the saved episode outcomes in `results/t1_episodes.csv`. In this release they are checked only statically: `tests/test_smolvla.py` confirms that every internal import resolves.

The code is as executed, apart from three changes:

- **Import paths** were rewired to the new package layout.
- **Seal, hash and preflight comparisons** were removed.
- **The free-text `run_note` field** in each arm's `config.json` was reworded and renamed.

The preflight phase itself, the resume ledger and the checks made during each run were kept. See "What was re-verified for this release" in the [sim README](../../README.md) for the full list.
