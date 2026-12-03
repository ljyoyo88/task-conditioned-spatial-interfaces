import json

import numpy as np
import pytest

from real_bc import deploy_bc
from real_bc.io_utils import read_json
from real_bc.release_shadow import ReleaseShadow
from real_bc.release_stop import ReleaseStopDetector
from real_bc.tests.test_real_pipeline import FakeClock, FakePolicy, MockRobot, TrackingSafety, checkpoint_fixture
from real_bc.tests.test_release_stop import LinearFK, make_audit, state


def run_shadow(path, arm, enabled, calibration):
    policy, robot, safety, clock = FakePolicy(), MockRobot(state(.07)), TrackingSafety(), FakeClock()
    policy.config.arm = arm
    policy.checkpoint.update(common_start_state=state(.07).tolist(), min_flange_z_mm=200,
                             z_floor_calibration={"min_flange_z_mm": 200, "fk": LinearFK.metadata})
    feedback = [state(.07)] * 5 + [state(g, x=.002 * i) for i, g in enumerate((.07, .03, .045, .06, .03, .05))]
    safety.read_state = lambda _: feedback.pop(0).copy()
    reads = []

    def predict(q):
        reads.append(q.copy())
        chunk = np.repeat(q[None], policy.config.horizon, axis=0)
        chunk[:, 0] += np.linspace(.02, .04, policy.config.horizon)
        return chunk

    policy.predict_chunk = predict
    row = deploy_bc.run_trial(policy, robot, safety,
        {"qc": {"perception_failed": False, "obstacle_bumped": False}}, path,
        {"condition": "low"}, go=True, steps=20, clock=clock, sleep=clock.sleep,
        abort=lambda: len(robot.sent) >= 7,  # operator ends after 6 commands + ramp
        release_stop=False, release_shadow=enabled, release_stop_calibration=calibration, fk=LinearFK())
    logs = [json.loads(line) for line in (path / "control.jsonl").read_text().splitlines()]
    return row, np.asarray(robot.sent), np.asarray(reads), logs, safety


@pytest.mark.parametrize("arm", ["S", "SG"])
def test_shadow_commands_and_operator_termination_identical_first_event_only(tmp_path, arm):
    report, _, _, _ = make_audit(labels=False)
    calibration = report["calibration"]
    assert calibration["validation"]["enable_eligible"] is False
    off = run_shadow(tmp_path / "off", arm, False, calibration)
    on = run_shadow(tmp_path / "on", arm, True, calibration)
    np.testing.assert_array_equal(on[1], off[1])  # includes every actual send_action and ramp
    np.testing.assert_array_equal(on[2], off[2])
    for key in ("commands", "stop_reason", "outcome", "z_floor_triggers", "control_elapsed_s"):
        assert on[0][key] == off[0][key]
    assert on[0]["commands"] == 6 and on[0]["stop_reason"] == "operator_abort"
    assert on[0]["outcome"] == "aborted" and not on[0]["release_stop_triggered"]
    assert on[0]["release_shadow_checks"] == 6
    event = on[0]["release_shadow_first_event"]
    assert event["step"] == event["frame"] == 2 and event["elapsed_s"] == pytest.approx(.1)
    assert event["flange_base_xyz_mm"] == pytest.approx([4, 0, 250])
    assert event["reason"] == "gripper_reopened_in_placement_zone"
    triggers = [r for r in on[3] if r["phase"] == "release_shadow" and r.get("triggered")]
    assert [r["step"] for r in triggers] == [2, 5]  # later event does not replace first
    controls = [r for r in on[3] if r["phase"] == "control"]
    for r in triggers:
        assert on[3].index(r) > on[3].index(controls[r["step"]])  # diagnostics after sending
    assert on[4].shutdowns == off[4].shutdowns == 1


def test_shadow_exception_and_mutating_observer_cannot_change_control(tmp_path, monkeypatch):
    report, _, _, _ = make_audit(labels=False)
    off = run_shadow(tmp_path / "off", "SG", False, report["calibration"])

    def broken(self, q):
        q[:] = 999  # only the shadow's private snapshot may be mutated
        raise RuntimeError("diagnostic failure")

    monkeypatch.setattr(ReleaseStopDetector, "observe", broken)
    on = run_shadow(tmp_path / "on", "SG", True, report["calibration"])
    np.testing.assert_array_equal(on[1], off[1])
    np.testing.assert_array_equal(on[2], off[2])
    assert on[0]["stop_reason"] == "operator_abort" and on[0]["commands"] == 6
    assert on[0]["release_shadow_error"] == "RuntimeError: diagnostic failure"
    assert not on[0]["release_shadow_active"] and on[0]["release_shadow_first_event"] is None
    assert sum(r["phase"] == "release_shadow" for r in on[3]) == 1


def test_shadow_bad_calibration_disables_only_diagnostic(tmp_path):
    report, _, _, _ = make_audit(labels=False)
    calibration = {**report["calibration"], "fk": {"wrong": True}}
    off = run_shadow(tmp_path / "off", "S", False, calibration)
    on = run_shadow(tmp_path / "on", "S", True, calibration)
    np.testing.assert_array_equal(on[1], off[1])
    assert not on[0]["release_shadow_active"] and "FK differs" in on[0]["release_shadow_error"]
    assert on[0]["commands"] == 6 and on[0]["stop_reason"] == "operator_abort"


def test_cli_shadow_missing_file_does_not_abort_mock_policy(tmp_path):
    root, checkpoint = checkpoint_fixture(tmp_path)
    out = tmp_path / "trial"
    deploy_bc.main(["--checkpoint", str(checkpoint), "--out", str(out), "--condition", "none",
                    "--placement", "1", "--perception", str(root / "ep_0000_none/perception.json"),
                    "--steps", "2", "--release-shadow", "--no-release-stop",
                    "--release-stop-calibration", str(tmp_path / "absent.json")])
    row = read_json(out / "trial.json")
    assert row["commands"] == 2 and "FileNotFoundError" in row["release_shadow_error"]
    assert row["stop_reason"] == "demo_duration_completed" and not row["release_stop_triggered"]


def test_cli_rejects_combining_stop_and_shadow_before_loading_checkpoint(tmp_path):
    with pytest.raises(SystemExit) as error:
        deploy_bc.main(["--checkpoint", "unused", "--out", str(tmp_path), "--condition", "none",
                        "--placement", "1", "--release-stop", "--release-shadow"])
    assert error.value.code == 2
