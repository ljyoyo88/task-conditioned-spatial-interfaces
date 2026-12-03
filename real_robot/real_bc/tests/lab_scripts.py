"""Skip marker for tests that exercise the lab-provided scripts.

The public release does not include the lab's data-collection, annotation and
robot-safety scripts (record_demo.py, sam2_mask.py, register_one.py,
piper_safety.py, replay_demo.py, make_follower_targets.py). Tests that run
those scripts against mocks are skipped unless the scripts are placed in
real_bc/reference_lab/.
"""
from pathlib import Path

import pytest

LAB_SCRIPTS = Path(__file__).resolve().parents[1] / "reference_lab"
LAB_SCRIPTS_REASON = ("requires lab-provided scripts in real_bc/reference_lab/, "
                      "which are not included in the public release")
requires_lab_scripts = pytest.mark.skipif(not LAB_SCRIPTS.is_dir(), reason=LAB_SCRIPTS_REASON)
