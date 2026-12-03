"""Deployment-only release-in-placement-zone stop. Never decides success."""
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from .features import finite_array
from .io_utils import file_sha256, json_sha256
from .z_floor import GRIP_CHANGE_M, ZFloorGuard

RELEASE_STOP_RULE = "grip_latch_release_edge_base_aabb_v1"
DEFAULT_RELEASE_MARGIN_MM = 10.0  # Fixed before replay; shared by S and SG.


def trajectory_sha256(state, timestamps):
    """State/time identity survives v2 action conversion and D2 preprocessing."""
    digest = hashlib.sha256()
    for value in (state, timestamps):
        array = np.asarray(value, dtype="<f8", order="C")
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def implementation_hashes():
    # Intentionally excludes train.py/model.py: this is a deployment rule.
    return {name: file_sha256(Path(__file__).with_name(name))
            for name in ("release_stop.py", "z_floor.py", "audit_release_stop.py")}


class ReleaseStopDetector:
    """Observe feedback once per control step; emit an event on each release edge.

Uses the ACTUAL deployment ZFloorGuard.observe latch, not a second copy. This
observer's height bound is unused. Reset at policy-loop start, after ramping.
No sticky 'released sometime before': the flange must be in-zone at release.
Keep observing all frames in offline audits so a second cycle is not hidden
by a one-shot flag. A live run breaks on its first eligible event.
"""
    def __init__(self, lower_mm, upper_mm, fk):
        self.lower = finite_array(lower_mm, (3,), "release zone lower")
        self.upper = finite_array(upper_mm, (3,), "release zone upper")
        if np.any(self.lower > self.upper):
            raise ValueError("release zone lower must not exceed upper")
        self.fk = fk
        self.latch = ZFloorGuard(0.0, fk, grasp_floor_enabled=False)
        self.latch_frame = None
        self.frame = -1

    def observe(self, state):
        state = finite_array(state, (7,), "release-stop measured state")
        self.frame += 1
        was_latched = self.latch.z_grasp_mm is not None
        previous_minimum = self.latch.min_closed_m
        self.latch.observe(state)  # Same callable used by deploy_bc height protection.
        is_latched = self.latch.z_grasp_mm is not None
        if not was_latched and is_latched:
            self.latch_frame = self.frame
        released = was_latched and not is_latched
        xyz = finite_array(self.fk.position(state[:6]), (3,), "base-frame flange xyz mm")
        inside = bool(np.all(xyz >= self.lower) and np.all(xyz <= self.upper))
        event = {"rule": RELEASE_STOP_RULE, "frame": self.frame,
                 "grasp_latched": is_latched, "latch_frame": self.latch_frame,
                 "release_edge": released, "opening_m": float(state[6]),
                 "closed_minimum_m": previous_minimum if released else self.latch.min_closed_m,
                 "flange_base_xyz_mm": xyz.tolist(), "inside_placement_zone": inside,
                 "triggered": released and inside,
                 "reason": "gripper_reopened_in_placement_zone" if released and inside else None}
        if released:
            event["reopened_by_m"] = float(state[6] - previous_minimum)
            self.latch_frame = None
        return event


def verified_detector(calibration, checkpoint, fk):
    """Fail closed before robot construction if offline validation is incomplete."""
    if calibration.get("rule") != RELEASE_STOP_RULE or calibration.get("schema_version") != 1:
        raise ValueError("Unsupported release-stop calibration")
    validation = calibration.get("validation", {})
    if not (validation.get("enable_eligible") is True
            and validation.get("annotated_release_frames") == 36
            and validation.get("episodes") == 36
            and validation.get("exactly_one_trigger") == 36
            and validation.get("early_triggers") == 0
            and validation.get("training_data_verified") is True):
        raise ValueError("Release-stop offline validation incomplete/failed; keep --no-release-stop and stop manually")
    if json_sha256(calibration.get("fk")) != json_sha256(fk.metadata):
        raise ValueError("Release-stop FK differs; repeat offline calibration with the deployment SDK")
    if calibration.get("implementation_sha256") != implementation_hashes():
        raise ValueError("Release-stop implementation changed since replay; repeat offline validation")
    if calibration.get("grip_change_m") != GRIP_CHANGE_M:
        raise ValueError("Release-stop gripper threshold differs")
    def identities(rows):
        return Counter((Path(row["path"]).name, row["condition"], row["sha256"]["lowdim.npz"]) for row in rows)
    # D2 changes perception hashes but not lowdim. Bind this rule to the actual
    # follower trajectories, independently of S/SG or target feature version.
    if identities(calibration["training_episodes"]) != identities(checkpoint.get("episodes", [])):
        raise ValueError("Release-stop trajectories differ from checkpoint training data")
    return ReleaseStopDetector(calibration["zone"]["lower_mm"], calibration["zone"]["upper_mm"], fk)
