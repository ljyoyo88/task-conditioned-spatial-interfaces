"""Height projection, latch, calibration and metrics; no physical robot access."""
import importlib.util
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from real_bc import deploy_bc, train
from real_bc.calibrate_z_floor import calibrate_checkpoint
from real_bc.config import TrainConfig
from real_bc.dataset import load_episodes
from real_bc.eval_summary import load_trial_record, summarize
from real_bc.io_utils import file_sha256, read_json, write_json
from real_bc.tests.synthetic import ConstantFK, box_vertices, generate
from real_bc.tests.test_compat_preprocessing import held_trajectory, replace_lowdim
from real_bc.tests.test_real_pipeline import FakeClock, FakePolicy, MockRobot, TrackingSafety, checkpoint_fixture
from real_bc.z_floor import PiperFK, ZFloorGuard, ZFloorViolation, calibrate_training_floor


class LinearFK:
    metadata = {"class": "test_linear_fk", "z": "100+1000*q2+500*q3"}

    def position(self, q):
        return np.array([1000*q[0], 1000*q[1], 100 + 1000*q[2] + 500*q[3]])

    def z(self, q):
        return float(self.position(q)[2])


def floor_checkpoint(minimum, fk):
    return {"min_flange_z_mm": minimum,
            "z_floor_calibration": {"schema_version": 1, "min_flange_z_mm": minimum, "fk": fk.metadata}}


def test_projection_reaches_floor_preserves_horizontal_motion_and_gripper():
    fk = LinearFK()
    guard = ZFloorGuard(100, fk)  # floor is 95 mm
    previous = np.zeros(7)
    previous[6] = .04
    requested = np.array([.03, -.02, -.02, -.02, 0, 0, .042])
    corrected, diagnostic = guard.project(requested, previous)
    assert fk.z(corrected[:6]) >= 95
    assert fk.z(corrected[:6].astype(np.float32)) >= 95
    np.testing.assert_allclose(fk.position(corrected[:6])[:2], fk.position(requested[:6])[:2], atol=1e-10)
    assert corrected[6] == requested[6]
    expected_delta = np.array([0, 0, 1000, 500, 0, 0]) * 25 / (1000**2 + 500**2)
    np.testing.assert_allclose(corrected[:6] - requested[:6], expected_delta, atol=2e-9)
    assert diagnostic["triggered"] and diagnostic["valid"] and diagnostic["iterations"] <= 3
    assert diagnostic["z_before_mm"] == pytest.approx(70)
    assert np.max(np.abs(corrected[:6] - previous[:6])) <= .05


def test_nonlinear_mock_fk_keeps_horizontal_change_small():
    class NonlinearFK(LinearFK):
        def position(self, q):
            return np.array([1000*q[0] + .1*np.cos(q[2]), 1000*q[1], 100+1000*np.sin(q[2])])

    fk = NonlinearFK()
    guard = ZFloorGuard(105, fk)
    previous = np.zeros(7)
    requested = np.array([.02, .01, -.02, 0, 0, 0, .004])
    corrected, diagnostic = guard.project(requested, previous)
    assert fk.z(corrected[:6]) >= guard.floor_mm
    assert np.linalg.norm(fk.position(corrected[:6])[:2] - fk.position(requested[:6])[:2]) < .001
    assert diagnostic["iterations"] <= 3 and corrected[6] == requested[6]


def test_command_above_floor_is_unchanged_and_new_trial_has_no_latch():
    guard = ZFloorGuard(100, LinearFK())
    previous = np.zeros(7)
    command = np.array([.02, -.01, .01, 0, 0, 0, .004])
    corrected, diagnostic = guard.project(command, previous)
    np.testing.assert_array_equal(corrected, command)
    assert not diagnostic["triggered"] and diagnostic["iterations"] == 0
    assert diagnostic["correction_rad"] == [0.] * 6
    guard.observe([0, 0, .04, 0, 0, 0, .08])
    guard.observe([0, 0, .04, 0, 0, 0, .02])
    assert guard.z_grasp_mm == 140
    fresh = ZFloorGuard.from_checkpoint(floor_checkpoint(100, LinearFK()), LinearFK())
    assert fresh.z_grasp_mm is None and fresh.floor_mm == 95


def test_latch_uses_measured_relative_closing_and_reopening_with_hysteresis():
    guard = ZFloorGuard(100, LinearFK(), grasp_floor_enabled=True)
    def observe(opening, z):
        state = np.zeros(7)
        state[2], state[6] = (z - 100) / 1000, opening
        guard.observe(state)
    observe(.08, 140)
    observe(.07, 140)  # exactly 1 cm is not beyond threshold
    assert guard.z_grasp_mm is None
    observe(.069, 140)
    assert guard.z_grasp_mm == 140 and guard.floor_mm == 135
    observe(.02, 120)
    assert guard.z_grasp_mm == 140 and guard.floor_mm == 135  # no downward drift of the latch
    observe(.03, 130)
    assert guard.z_grasp_mm == 140
    observe(.031, 130)
    assert guard.z_grasp_mm is None and guard.floor_mm == 95
    observe(.02, 90)
    assert guard.z_grasp_mm == 90 and guard.floor_mm == 95  # global floor still dominates


def test_step_limit_conflict_zero_gradient_and_iteration_cap_abort():
    guard = ZFloorGuard(165, LinearFK())  # floor 160, reachable with both q2/q3 corrections < .05
    command, _ = guard.project(np.zeros(7), np.zeros(7))
    assert np.abs(command[:6]).max() <= .05
    guard = ZFloorGuard(205, LinearFK())  # floor 200, outside both bounded q2 and q3 motion
    with pytest.raises(ZFloorViolation, match="not_reached") as error:
        guard.project(np.zeros(7), np.zeros(7))
    assert error.value.diagnostics["step_limit_reapplied"] and not error.value.diagnostics["valid"]
    with pytest.raises(ZFloorViolation, match="gradient") as error:
        ZFloorGuard(260, ConstantFK()).project(np.zeros(7), np.zeros(7))
    assert error.value.diagnostics["iterations"] == 0

    class SlowNewton(LinearFK):
        def z(self, q):
            return 100 + 1 - np.exp(-q[2])
    requested = np.zeros(7)
    requested[2] = .01
    with pytest.raises(ZFloorViolation) as error:
        ZFloorGuard(105.5, SlowNewton()).project(requested, requested)
    assert error.value.diagnostics["iterations"] == 3


def test_model_mismatch_and_missing_calibration_are_not_silently_ignored():
    with pytest.raises(ValueError, match="lacks z-floor"):
        ZFloorGuard.from_checkpoint({}, LinearFK())
    with pytest.raises(ValueError, match="differs"):
        ZFloorGuard.from_checkpoint(floor_checkpoint(100, LinearFK()), ConstantFK())


def test_training_minimum_uses_all_raw_follower_frames_and_only_accepted_demos(tmp_path, monkeypatch):
    root = generate(tmp_path / "data")
    state, action, timestamps = held_trajectory()
    state[:, 2:4] = 0
    state[:, 2] = -.05
    state[:7, 2] -= np.linspace(.000006, 0, 7)
    action[:, 2] = state[:, 2] + 1  # deliberately very different action targets
    replace_lowdim(root / "ep_0000_none", state, action, timestamps)
    for name in ("ep_0001_low", "ep_0002_high"):
        ep = root / name
        with np.load(ep / "lowdim.npz") as f:
            arrays = dict(f)
        arrays["state"][:, 2:4] = [(.1 if name.endswith('high') else -1), 0]
        np.savez(ep / "lowdim.npz", **arrays)
    meta_path = root / "ep_0001_low/meta.json"
    meta = read_json(meta_path)
    meta["keep"] = False
    write_json(meta_path, meta)
    config = TrainConfig(updates=1, threads=2)
    episodes, report = load_episodes(root, box_vertices(), config)
    assert len(episodes) == 2 and episodes[0].trimming["start_index"] == 6
    fk = LinearFK()
    calibration = calibrate_training_floor(episodes, fk)
    assert calibration["min_flange_z_mm"] == pytest.approx(fk.z(state[0, :6]))
    assert calibration["min_flange_z_mm"] < fk.z(episodes[0].state[0, :6])
    assert calibration["argmin"]["frame_index"] == 0 and calibration["frames"] == 66
    monkeypatch.setattr(train, "load_piper_fk", LinearFK)
    train.train_one(episodes, report, tmp_path / "runs", config)
    for name in ("final.pt", "checkpoint_latest.pt"):
        saved = torch.load(tmp_path / "runs/SG_seed17" / name, map_location="cpu", weights_only=True)
        assert saved["min_flange_z_mm"] == calibration["min_flange_z_mm"]
        assert saved["z_floor_calibration"] == calibration


def test_backfill_preserves_original_model_and_checks_training_hashes(tmp_path):
    root = generate(tmp_path / "data")
    config = TrainConfig(updates=1, threads=2)
    episodes, report = load_episodes(root, box_vertices(), config)
    train.train_one(episodes, report, tmp_path / "runs", config)
    source = tmp_path / "runs/SG_seed17/final.pt"
    saved = torch.load(source, map_location="cpu", weights_only=True)
    saved.pop("min_flange_z_mm")
    saved.pop("z_floor_calibration")
    torch.save(saved, source)
    original_hash = file_sha256(source)
    moved = tmp_path / "moved"
    shutil.copytree(root, moved)
    output = tmp_path / "calibrated.pt"
    calibration = calibrate_checkpoint(source, moved, output, fk=LinearFK())
    updated = torch.load(output, map_location="cpu", weights_only=True)
    assert updated["min_flange_z_mm"] == calibration["min_flange_z_mm"]
    assert file_sha256(source) == original_hash
    for name in saved["model"]:
        assert torch.equal(saved["model"][name], updated["model"][name])
    with pytest.raises(FileExistsError):
        calibrate_checkpoint(source, moved, output, fk=LinearFK())
    meta_path = moved / "ep_0000_none/meta.json"
    meta = read_json(meta_path)
    meta["placement"] = "changed"
    write_json(meta_path, meta)
    with pytest.raises(ValueError, match="differ"):
        calibrate_checkpoint(source, moved, tmp_path / "bad.pt", fk=LinearFK())


def test_deploy_projects_after_ensemble_and_clamp_logs_and_counts(tmp_path):
    fk = LinearFK()
    policy = FakePolicy(command=np.array([.03, -.02, -.02, -.02, 0, 0, .003]))
    policy.checkpoint.update(floor_checkpoint(100, fk))
    robot, safety, clock = MockRobot(np.zeros(7)), TrackingSafety(), FakeClock()
    row = deploy_bc.run_trial(policy, robot, safety, {"qc": {"perception_failed": False, "obstacle_bumped": False}},
                              tmp_path, {"condition": "none"}, go=True, steps=1, outcome="success",
                              clock=clock, sleep=clock.sleep, fk=fk)
    assert row["z_floor"] and row["floor_margin_mm"] == 5 and row["z_floor_triggers"] == 1
    assert row["z_floor_checks"] == 1 and row["z_floor_failures"] == 0 and row["commands"] == 1
    assert fk.z(robot.sent[-1][:6]) >= 95
    assert safety.shutdowns == 1
    records = [json.loads(line) for line in (tmp_path / "control.jsonl").read_text().splitlines()]
    check = next(r for r in records if r["phase"] == "z_floor")
    control = next(r for r in records if r["phase"] == "control")
    assert check["triggered"] and check["floor_mm"] == 95 and check["z_mm"] >= 95
    assert control["ensemble_command"] != control["command"]
    assert control["z_floor"]["correction_rad"] == check["correction_rad"]
    assert control["command"][6] == control["ensemble_command"][6]


def test_unreachable_floor_aborts_before_send_and_is_counted(tmp_path):
    fk = ConstantFK()
    policy = FakePolicy(command=np.zeros(7))
    policy.checkpoint.update(floor_checkpoint(260, fk))
    robot, safety, clock = MockRobot(np.zeros(7)), TrackingSafety(), FakeClock()
    result = deploy_bc.run_trial(policy, robot, safety, {"qc": {"perception_failed": False, "obstacle_bumped": False}},
                                 tmp_path, {"condition": "none"}, go=True, steps=1,
                                 clock=clock, sleep=clock.sleep, fk=fk)
    assert result["outcome"] == "aborted" and result["commands"] == 0
    assert len(robot.sent) == 1 and safety.shutdowns == 1  # startup ramp only
    assert result["z_floor_triggers"] == result["z_floor_failures"] == 1


def test_eval_reports_by_arm_condition_and_recovers_incomplete_counts(tmp_path):
    base = {"run_id": "r", "dry_run": False, "seed": 17, "placement": "p", "outcome": "success"}
    records = []
    for index, (arm, condition, count) in enumerate([("S", "none", 2), ("SG", "none", 3), ("S", "low", 4)]):
        records.append({**base, "trial_id": str(index), "arm": arm, "condition": condition,
                        "z_floor_checks": 5, "z_floor_triggers": count, "z_floor_failures": 0})
    records.append({**base, "trial_id": "legacy", "arm": "SG", "condition": "high"})
    summary = summarize(records)
    assert summary["tables"]["none"]["S"]["z_floor_triggers"] == 2
    assert summary["tables"]["pooled"]["S"]["z_floor_triggers"] == 6
    assert summary["tables"]["none"]["SG"]["z_floor_triggers"] == 3
    assert summary["tables"]["high"]["SG"]["z_floor_missing_trials"] == 1
    trial_path = tmp_path / "trial.json"
    write_json(trial_path, {**records[0], "outcome": None, "z_floor_triggers": 0})
    (tmp_path / "control.jsonl").write_text('\n'.join(json.dumps(x) for x in [
        {"phase": "z_floor", "triggered": True, "valid": True},
        {"phase": "control", "z_floor": {"triggered": True}},
        {"phase": "z_floor", "triggered": True, "valid": False}]) + '\n{"partial"')
    recovered = load_trial_record(trial_path)
    assert recovered["z_floor_triggers"] == recovered["z_floor_checks"] == 2
    assert recovered["z_floor_failures"] == 1 and recovered["control_log_truncated"]

    for row in records[1:]:
        folder = tmp_path / row["trial_id"]
        folder.mkdir()
        write_json(folder / "trial.json", row)
    output = tmp_path / "summary"
    result = subprocess.run([sys.executable, "-m", "real_bc.eval_summary", "--root", str(tmp_path),
                             "--out", str(output)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    with (output / "summary.csv").open() as stream:
        tables = {(r["condition"], r["arm"]): r for r in csv.DictReader(stream)}
    assert tables["pooled", "S"]["z_floor_triggers"] == "6"
    assert tables["none", "S"]["z_floor_failures"] == "1"
    assert tables["none", "SG"]["z_floor_triggers"] == "3"
    assert tables["high", "SG"]["z_floor_missing_trials"] == "1"


@pytest.mark.parametrize("margin", ["-1", "nan", "inf"])
def test_invalid_margin_rejected_before_policy_or_robot(tmp_path, monkeypatch, margin):
    def forbidden(*args):
        pytest.fail("Must reject bad parameters before loading a policy")
    monkeypatch.setattr(deploy_bc, "Policy", forbidden)
    with pytest.raises(SystemExit):
        deploy_bc.main(["--checkpoint", "unused", "--out", str(tmp_path), "--condition", "none",
                        "--placement", "new", "--perception", "unused", "--floor-margin-mm", margin])


def test_missing_floor_fails_before_live_robot_and_records_configuration(tmp_path, monkeypatch):
    policy = FakePolicy()
    policy.checkpoint.pop("min_flange_z_mm")
    monkeypatch.setattr(deploy_bc, "Policy", lambda _: policy)
    out = tmp_path / "trial"
    with pytest.raises(ValueError, match="lacks z-floor"):
        deploy_bc.main(["--checkpoint", "unused", "--out", str(out), "--condition", "none",
                        "--placement", "new", "--go", "--interfaces", "unused", "--boxes", "unused",
                        "--target-mesh", "unused", "--obstacle-mesh", "unused", "--floor-margin-mm", "7"])
    row = read_json(out / "trial.json")
    assert row["outcome"] == "initialization_failed" and row["z_floor"] and row["floor_margin_mm"] == 7


def test_no_floor_cli_accepts_legacy_checkpoint_without_sdk(tmp_path):
    root, checkpoint = checkpoint_fixture(tmp_path)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    saved.pop("min_flange_z_mm")
    saved.pop("z_floor_calibration")
    torch.save(saved, checkpoint)
    code = '''
import builtins, sys
original = builtins.__import__
def guarded(name, *args, **kw):
    if name.split('.')[0] in {'piper_sdk', 'lerobot', 'pyrealsense2'}:
        raise AssertionError('SDK must not load with --no-z-floor')
    return original(name, *args, **kw)
builtins.__import__ = guarded
from real_bc.deploy_bc import main
main(sys.argv[1:])
'''
    result = subprocess.run([sys.executable, "-c", code, "--checkpoint", str(checkpoint),
                             "--out", str(tmp_path / "trial"), "--condition", "none", "--placement", "new",
                             "--perception", str(root / "ep_0000_none/perception.json"), "--steps", "1", "--no-z-floor"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    row = read_json(tmp_path / "trial/trial.json")
    assert not row["z_floor"] and row["commands"] == 1 and row["z_floor_checks"] == 0


def test_actual_sdk_fk_math_without_constructing_robot_or_can(monkeypatch):
    if importlib.util.find_spec("piper_sdk") is None:
        pytest.skip("piper_sdk unavailable in this Python; installed in the Python 3.10 test venv")
    import piper_sdk
    def forbidden(*args, **kwargs):
        pytest.fail("FK must never construct robot/CAN interfaces")
    for name in ("C_PiperInterface", "C_PiperInterface_V2", "C_STD_CAN"):
        monkeypatch.setattr(piper_sdk, name, forbidden)
    fk = PiperFK()
    assert fk.metadata["dh_is_offset"] == 1 and fk.metadata["output_units"] == "mm"
    assert fk.z(np.zeros(6)) == pytest.approx(213.266, abs=.01)
    direct = piper_sdk.C_PiperForwardKinematics()
    q = np.array([.1, .2, -.3, .05, -.1, .2])
    np.testing.assert_array_equal(fk.position(q), direct.CalFK(q.tolist())[-1][:3])

    # Exercise boundary rounding on actual SDK math, still without hardware.
    rng = np.random.default_rng(13)
    for _ in range(200):
        previous = rng.uniform(-.5, .5, 7)
        previous[6] = .04
        requested = previous.copy()
        requested[:6] += rng.uniform(-.02, .02, 6)
        floor = fk.z(requested[:6]) + 1  # a small, reachable 1 mm lift
        corrected, diagnostic = ZFloorGuard(floor + 5, fk).project(requested, previous)
        assert diagnostic["valid"] and diagnostic["iterations"] <= 3
        assert fk.z(corrected[:6]) >= floor
        assert fk.z(corrected[:6].astype(np.float32)) >= floor
        assert corrected[6] == requested[6]
        assert np.abs(corrected[:6] - previous[:6]).max() <= .05 + 1e-12
