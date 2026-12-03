from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

from real_bc import deploy_bc
from real_bc.audit_release_stop import audit, load_annotations, write_report
from real_bc.io_utils import read_json, write_json
from real_bc.release_stop import ReleaseStopDetector, trajectory_sha256, verified_detector
from real_bc.tests.test_real_pipeline import (FakeClock, FakePolicy, MockRobot, TrackingSafety,
                                              checkpoint_fixture)
from real_bc.z_floor import ZFloorGuard


class LinearFK:
    metadata = {"class": "test_release_xyz", "units": "mm"}

    def position(self, q):
        return np.asarray(q[:3]) * 1000 + [0, 0, 250]

    def z(self, q):
        return float(self.position(q)[2])


def state(opening, x=0):
    return np.array([x, 0, 0, 0, 0, 0, opening], dtype=np.float64)


def make_audit(*, labels=True, release_frame=2, repeated=False):
    states = np.array([state(.07), state(.03), state(.045), state(.06)])
    if repeated:
        states = np.concatenate([states, [state(.03), state(.06)]])
    episodes, annotations, training = [], {}, []
    for i in range(36):
        name = f"ep_{i:04d}_{('none', 'low', 'high')[i % 3]}"
        ep = SimpleNamespace(path=Path(name), condition=name.rsplit('_', 1)[-1], state=states.copy(),
                             timestamps=np.arange(len(states)) / 30,
                             source_hashes={"lowdim.npz": f"synthetic_{i}"})
        episodes.append(ep)
        training.append({"path": name, "condition": ep.condition, "sha256": ep.source_hashes})
        if labels:
            annotations[name] = {"release_frame": release_frame,
                                 "trajectory_sha256": trajectory_sha256(ep.state, ep.timestamps)}
    report, frames = audit(episodes, LinearFK(), annotations, training_episodes=training,
                           training_data_verified=True)
    return report, frames, episodes, annotations


def test_reuses_actual_latch_edges_thresholds_and_spatial_gate(monkeypatch):
    calls = []
    actual = ZFloorGuard.observe

    def spy(self, q):
        calls.append(q.copy())
        return actual(self, q)

    monkeypatch.setattr(ZFloorGuard, "observe", spy)
    detector = ReleaseStopDetector([-10, -10, 240], [10, 10, 260], LinearFK())
    states = [state(.07), state(.06), state(.059), state(.03), state(.04), state(.041)]
    events = [detector.observe(q) for q in states]
    assert len(calls) == len(states)
    assert not events[1]["grasp_latched"] and events[2]["grasp_latched"]
    assert not events[4]["release_edge"] and events[5]["triggered"]
    assert not detector.observe(state(.041))["triggered"]  # repeated feedback
    assert not detector.observe(state(.07))["triggered"]  # still open
    detector.observe(state(.03))
    outside = detector.observe(state(.05, x=.1))
    assert outside["release_edge"] and not outside["triggered"]
    assert not detector.observe(state(.05))["triggered"]  # entering zone later is not a release


def test_full_replay_counts_all_cycles_and_keeps_missing_truth_unknown(tmp_path):
    report, frames, _, _ = make_audit(labels=False)
    validation = report["calibration"]["validation"]
    assert validation["exactly_one_trigger"] == 36
    assert validation["early_trigger_unknown"] == 36 and not validation["enable_eligible"]
    assert all(row["trigger_minus_actual_frames"] is None for row in report["episodes"])
    write_report(tmp_path / "audit", report, frames)
    assert "UNKNOWN" in (tmp_path / "audit/REPORT.md").read_text()
    repeated, _, _, _ = make_audit(repeated=True)
    assert repeated["calibration"]["validation"]["multiple_triggers"] == 36
    assert not repeated["calibration"]["validation"]["enable_eligible"]
    early, _, _, _ = make_audit(release_frame=3)
    assert early["calibration"]["validation"]["early_triggers"] == 36
    assert early["episodes"][0]["trigger_minus_actual_frames"] == [-1]
    assert not early["calibration"]["validation"]["enable_eligible"]


def test_annotation_and_calibration_bind_trajectories_fk_and_implementation(tmp_path):
    report, _, episodes, labels = make_audit()
    path = tmp_path / "annotations.json"
    annotations = {"frame_index_origin": 0, "reference": "human_observed_object_release", "episodes": labels}
    write_json(path, annotations)
    assert load_annotations(path, episodes) == labels
    annotations["episodes"][episodes[0].path.name]["trajectory_sha256"] = "wrong"
    write_json(path, annotations)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_annotations(path, episodes)
    calibration = report["calibration"]
    checkpoint = {"episodes": calibration["training_episodes"]}
    verified_detector(calibration, checkpoint, LinearFK())
    for field, message in (("implementation_sha256", "implementation"), ("fk", "FK")):
        changed = {**calibration, field: {}}
        with pytest.raises(ValueError, match=message):
            verified_detector(changed, checkpoint, LinearFK())
    wrong = deepcopy(checkpoint)
    wrong["episodes"][0]["sha256"]["lowdim.npz"] = "changed"
    with pytest.raises(ValueError, match="trajectories differ"):
        verified_detector(calibration, wrong, LinearFK())


@pytest.mark.parametrize("arm", ["S", "SG"])
@pytest.mark.parametrize("enabled", [False, True])
def test_control_stops_before_next_prediction_then_shuts_down_and_asks_outcome(tmp_path, arm, enabled):
    report, _, episodes, _ = make_audit()
    calibration = report["calibration"]
    policy, robot, safety, clock = FakePolicy(), MockRobot(state(.07)), TrackingSafety(), FakeClock()
    policy.config.arm = arm
    policy.checkpoint.update(episodes=calibration["training_episodes"], common_start_state=state(.07).tolist(),
                             min_flange_z_mm=200, z_floor_calibration={"min_flange_z_mm": 200, "fk": LinearFK.metadata})
    feedback = [state(.07)] * 5 + list(episodes[0].state) + [state(.06)] * 5
    safety.read_state = lambda _: feedback.pop(0).copy()
    predictions = []

    def predict(q):
        predictions.append(q.copy())
        return np.repeat(q[None], policy.config.horizon, axis=0)

    policy.predict_chunk = predict
    outcome_calls = []

    def outcome():
        assert safety.shutdowns == 1 and not robot.connected
        outcome_calls.append(True)
        return "wrong_place"  # automatic stopping must not mark success

    row = deploy_bc.run_trial(policy, robot, safety,
        {"qc": {"perception_failed": False, "obstacle_bumped": False}}, tmp_path,
        {"condition": "low"}, go=True, steps=6, clock=clock, sleep=clock.sleep,
        outcome=outcome, release_stop=enabled, release_stop_calibration=calibration, fk=LinearFK())
    assert row["outcome"] == "wrong_place" and len(outcome_calls) == 1
    assert row["temporal_ensemble"] and row["ensemble_m"] == .1 and row["z_floor"]
    assert not row["grasp_z_floor"] and row["abort_rad"] == .25
    assert row["commands"] == len(predictions) == (2 if enabled else 6)
    assert row["release_stop_triggered"] is enabled
    assert len(robot.sent) == row["commands"] + 1  # start ramp then policy commands
    if enabled:
        assert row["stop_reason"] == "gripper_reopened_in_placement_zone"
        assert row["release_stop_event"]["step"] == 2
        assert row["release_stop_event"]["elapsed_s"] == pytest.approx(.1)
        logs = [json.loads(line) for line in (tmp_path / "control.jsonl").read_text().splitlines()]
        assert [r["step"] for r in logs if r["phase"] == "release_stop" and r["triggered"]] == [2]


def test_failed_audit_rejected_before_camera_and_robot(tmp_path, monkeypatch):
    _, checkpoint = checkpoint_fixture(tmp_path)
    report, _, _, _ = make_audit(labels=False)
    calibration = tmp_path / "candidate.json"
    write_json(calibration, report["calibration"])

    def forbidden(*args, **kwargs):
        raise AssertionError("Hardware must not be initialized")

    monkeypatch.setattr(deploy_bc, "initialize_scene", forbidden)
    monkeypatch.setattr(deploy_bc, "load_live_robot", forbidden)
    out = tmp_path / "failed_trial"
    with pytest.raises(ValueError, match="incomplete/failed"):
        deploy_bc.main(["--checkpoint", str(checkpoint), "--out", str(out), "--go", "--condition", "low",
                        "--placement", "1", "--interfaces", "unused", "--boxes", "unused",
                        "--target-mesh", "unused", "--obstacle-mesh", "unused",
                        "--release-stop", "--release-stop-calibration", str(calibration)])
    row = read_json(out / "trial.json")
    assert row["outcome"] == "initialization_failed" and not row["release_stop_triggered"]
