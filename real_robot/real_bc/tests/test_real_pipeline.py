from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from real_bc import INTERFACE_VERSION
from real_bc.config import TrainConfig
from real_bc.dataset import load_episodes
from real_bc.deploy_bc import MockRobot, MockSafety, initialize_scene, limit_command, run_trial
from real_bc.eval_summary import make_plan, summarize, wilson
from real_bc.features import Normalizer
from real_bc.io_utils import read_json, write_json
from real_bc.lab_interfaces import CAMERA_SERIAL, CommandBackend
from real_bc.model import SlotTransformer
from real_bc.perception_prep import PerceptionProcessor, inspect_mask, prepare_episode, write_review
from real_bc.policy import Policy
from real_bc.tests.synthetic import box_vertices, generate, mock_floor_fields
from real_bc.train import train_one


class FakePerception:
    def __init__(self, bump=False):
        self.calls, self.bump = [], bump

    def mask(self, **kwargs):
        self.calls.append(("mask", kwargs))
        mask = np.zeros((40, 60), np.uint8)
        mask[10:22, 15:30] = 255
        Image.fromarray(mask).save(kwargs["mask_path"])

    def register(self, **kwargs):
        self.calls.append(("register", kwargs))
        assert kwargs["crop"] == 320
        pose = np.eye(4)
        pose[:3, 3] = [0.1, 0.2, 0.7]
        if self.bump and "obs_last" in str(kwargs["mask_path"]):
            pose[0, 3] += 0.02
        np.save(kwargs["pose_path"], pose)

    def capture(self, rgb_path, depth_path, camera_info_path):
        self.calls.append(("capture", str(rgb_path)))
        write_frame(rgb_path, depth_path)
        write_json(camera_info_path, camera_info())


def camera_info():
    return {"serial": CAMERA_SERIAL, "K": [[50, 0, 30], [0, 50, 20], [0, 0, 1]],
            "width": 60, "height": 40, "depth_scale_m_per_unit": 0.001}


def write_frame(rgb, depth):
    Path(rgb).parent.mkdir(parents=True, exist_ok=True)
    Path(depth).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((40, 60, 3), 100, np.uint8)).save(rgb)
    Image.fromarray(np.full((40, 60), 700, np.uint16)).save(depth)


@pytest.fixture
def images(tmp_path):
    root = generate(tmp_path / "data")
    write_json(root / "camera_info.json", camera_info())
    for ep in root.glob("ep_*"):
        write_frame(ep / "init_target_rgb.png", ep / "init_target_depth.png")
        for name in ("000000", "last"):
            write_frame(ep / "rgb" / f"{name}.png", ep / "depth" / f"{name}.png")
    boxes = {name: [5, 5, 50, 35] for name in ("target", "obstacle_low", "obstacle_high")}
    return root, boxes, root / "obstacle_vertices_m.npy"


def test_two_stage_perception_and_contact_sheets(images, tmp_path):
    root, boxes, mesh = images
    backend = FakePerception()
    processor = PerceptionProcessor(backend)
    ep = root / "ep_0001_low"
    stage_a = prepare_episode(ep, root, boxes, mesh, mesh, processor, "masks")
    assert stage_a["qc"]["perception_failed"]
    assert [name for name, _ in backend.calls] == ["mask"] * 3
    stage_b = prepare_episode(ep, root, boxes, mesh, mesh, processor, "poses")
    assert stage_b["qc"] == {"perception_failed": False, "obstacle_bumped": False}
    assert stage_b["frames"]["target"]["qc"]["mask_pixels"] == 180
    assert stage_b["frames"]["target"]["qc"]["median_depth_m"] == pytest.approx(0.7)
    assert stage_b["frames"]["target"]["mesh_extents_m"] == pytest.approx([0.27, 0.055, 0.205])
    none = prepare_episode(root / "ep_0000_none", root, boxes, mesh, mesh, processor)
    assert set(none["frames"]) == {"target"}
    write_review([stage_b, none], tmp_path / "review")
    assert all((tmp_path / "review" / f"contact_{name}.png").is_file() for name in ("none", "low", "high"))
    assert (tmp_path / "review" / "summary.csv").is_file()
    episodes, report = load_episodes(root, box_vertices())
    assert len(episodes) == 3 and not report["excluded"]


def test_bumped_and_changed_frames_are_rejected(images):
    root, boxes, mesh = images
    ep = root / "ep_0001_low"
    bumped = prepare_episode(ep, root, boxes, mesh, mesh, PerceptionProcessor(FakePerception(bump=True)))
    assert bumped["qc"]["obstacle_bumped"]
    processor = PerceptionProcessor(FakePerception())
    prepare_episode(ep, root, boxes, mesh, mesh, processor, "masks")
    Image.fromarray(np.zeros((40, 60, 3), np.uint8)).save(ep / "init_target_rgb.png")
    changed = prepare_episode(ep, root, boxes, mesh, mesh, processor, "poses")
    assert changed["qc"]["perception_failed"]
    assert "Stage A input changed" in changed["frames"]["target"]["qc"]["failures"][0]


@pytest.mark.parametrize("case,expected", [("empty", "empty_mask"), ("large", "mask_over_90_percent_of_box"),
                                           ("depth", "fewer_than_50_valid_depth_pixels")])
def test_mask_qc(images, tmp_path, case, expected):
    root, _, _ = images
    ep = root / "ep_0000_none"
    mask = np.zeros((40, 60), np.uint8)
    if case == "large":
        mask[5:35, 5:50] = 255
    elif case == "depth":
        mask[10:22, 15:30] = 255
        Image.fromarray(np.zeros((40, 60), np.uint16)).save(ep / "init_target_depth.png")
    Image.fromarray(mask).save(tmp_path / "mask.png")
    report = inspect_mask(ep / "init_target_rgb.png", ep / "init_target_depth.png", tmp_path / "mask.png",
                          [5, 5, 50, 35], camera_info(), tmp_path / "overlay.png")
    assert expected in report["failures"]
    assert (tmp_path / "overlay.png").is_file()


def test_command_backend_uses_actual_argv_without_shell_interpolation(tmp_path):
    calls = []

    def runner(argv, **kwargs):
        calls.append((argv, kwargs))

    backend = CommandBackend({"register_argv": ["python", "register_one.py", "--crop", "{crop}", "{rgb_path}"],
                              "fp_env_script": str(tmp_path / "env with spaces.sh")}, runner=runner)
    backend.register(crop=320, rgb_path="literal$(do_not_run).png", log_path=tmp_path / "log")
    argv, kwargs = calls[0]
    assert argv[-1] == "literal$(do_not_run).png"
    assert argv[4] == str(tmp_path / "env with spaces.sh")
    assert kwargs["check"] is True
    with pytest.raises(ValueError, match="Configure sam_argv"):
        backend.mask(log_path=tmp_path / "bad.log")


def test_perception_cli_with_external_mock_workers(images, tmp_path):
    root, boxes, mesh = images
    worker = tmp_path / "mock_perception_worker.py"
    worker.write_text('''
import sys
import numpy as np
from PIL import Image
if sys.argv[1] == 'mask':
    mask = np.zeros((40, 60), np.uint8)
    mask[10:22, 15:30] = 255
    Image.fromarray(mask).save(sys.argv[2])
else:
    assert sys.argv[3:] == ['--crop', '320']
    pose = np.eye(4)
    pose[:3, 3] = [0.1, 0.2, 0.7]
    np.save(sys.argv[2], pose)
''')
    interfaces = tmp_path / "interfaces.json"
    write_json(interfaces, {"sam_argv": [sys.executable, str(worker), "mask", "{mask_path}"],
                            "register_argv": [sys.executable, str(worker), "pose", "{pose_path}", "--crop", "{crop}"]})
    write_json(tmp_path / "boxes.json", boxes)
    result = subprocess.run([sys.executable, "-m", "real_bc.perception_prep", "--data-root", str(root),
                             "--boxes", str(tmp_path / "boxes.json"), "--interfaces", str(interfaces),
                             "--target-mesh", str(mesh), "--obstacle-mesh", str(mesh),
                             "--out", str(tmp_path / "review")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    rows = read_json(tmp_path / "review/summary.json")
    assert len(rows) == 3 and all(not any(row["qc"].values()) for row in rows)


def test_live_initialization_reuses_perception_and_capture_closes_before_inference(images, tmp_path):
    _, boxes, mesh = images
    backend = FakePerception()
    policy = SimpleNamespace(vertices=box_vertices())
    prompts = []
    result = initialize_scene(policy, backend, PerceptionProcessor(backend), boxes, mesh, mesh,
                              tmp_path / "scene", "low", prompt=prompts.append)
    assert [name for name, _ in backend.calls] == ["capture", "mask", "register"] * 2
    assert len(prompts) == 2 and not result["qc"]["perception_failed"]
    assert "T_obs_last" not in result


def test_rate_is_warned_retained_saved_and_changes_chunk_duration(tmp_path):
    root = generate(tmp_path / "rate_data")
    for ep in root.glob("ep_*"):
        with np.load(ep / "lowdim.npz") as archive:
            arrays = dict(archive)
        arrays["t"] = 1000 + np.arange(len(arrays["t"])) / 20
        np.savez(ep / "lowdim.npz", **arrays)
    with pytest.warns(UserWarning, match="measured mean=20"):
        episodes, report = load_episodes(root, box_vertices())
    assert len(episodes) == 3 and not report["excluded"]
    assert report["sampling_rate"]["control_hz"] == pytest.approx(20)
    train_one(episodes, report, tmp_path / "runs", TrainConfig(updates=2, threads=2))
    policy = Policy(tmp_path / "runs/SG_seed17/final.pt")
    assert policy.control_hz == pytest.approx(20)
    assert policy.config.horizon == policy.config.n_action_steps == 10
    assert policy.checkpoint["contract"]["anchor_stride"] == 1
    assert all(row["sampling_rate"]["mean_hz"] == pytest.approx(20) for row in policy.checkpoint["episodes"])


def test_gaps_warn_without_dropping_episode(tmp_path):
    root = generate(tmp_path / "gap_data")
    ep = root / "ep_0000_none"
    with np.load(ep / "lowdim.npz") as archive:
        arrays = dict(archive)
    arrays["t"][20:] += 0.15
    np.savez(ep / "lowdim.npz", **arrays)
    with pytest.warns(UserWarning, match="gap exceeds"):
        episodes, report = load_episodes(root, box_vertices())
    assert len(episodes) == 3 and not report["excluded"]


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        assert seconds >= 0
        self.now += seconds


class FakePolicy:
    def __init__(self, command=None, hz=20):
        self.control_hz = hz
        self.config = SimpleNamespace(arm="SG", seed=17, n_action_steps=10, horizon=10)
        self.checkpoint = {"common_start_state": [0] * 7, "time_limit_s": 1.5, "longest_demo_s": 1.0,
                           **mock_floor_fields()}
        self.command = command

    def begin_episode(self, perception, condition):
        self.scene = (perception, condition)

    def act(self, state):
        return state + np.array([0.08] * 6 + [0.02]) if self.command is None else self.command

    def predict_chunk(self, state):
        return np.repeat(np.asarray(self.act(state))[None], self.config.horizon, axis=0)


class TrackingSafety(MockSafety):
    def __init__(self):
        self.ramps, self.shutdowns, self.reads = 0, 0, 0

    def read_state(self, robot):
        self.reads += 1
        return super().read_state(robot)

    def ramp_follower_to(self, robot, state, *, fps=30):
        self.ramps += 1
        return super().ramp_follower_to(robot, state, fps=fps)

    def shutdown(self, robot):
        self.shutdowns += 1
        super().shutdown(robot)


def execute_mock(tmp_path, *, go=False, policy=None, steps=4, abort=None, abort_rad=.25):
    robot, safety, clock = MockRobot([0] * 7), TrackingSafety(), FakeClock()
    perception = {"T_target": np.eye(4).tolist(), "qc": {"perception_failed": False, "obstacle_bumped": False}}
    result = run_trial(policy or FakePolicy(), robot, safety, perception, tmp_path,
                       {"condition": "none", "placement": "test1", "run_id": "run", "trial_id": "trial_001"},
                       go=go, steps=steps, outcome="success", abort=abort, clock=clock, sleep=clock.sleep,
                       emit=lambda _: None, abort_rad=abort_rad)
    return result, robot, safety


def test_deploy_mock_dry_run_never_sends_ramps_or_parks_and_uses_measured_rate(tmp_path):
    result, robot, safety = execute_mock(tmp_path)
    assert result["dry_run"] and result["commands"] == 4 and not robot.sent
    assert not safety.ramps and not safety.shutdowns and not robot.connected
    assert safety.reads == 9  # five consecutive sane samples plus four control reads
    rows = [json.loads(line) for line in (tmp_path / "control.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row["phase"] == "control"]
    np.testing.assert_allclose(np.diff([row["monotonic_s"] for row in rows]), 1 / 20)
    assert all(row["sent"] is False for row in rows)


def test_go_branch_on_mock_clamps_and_always_shuts_down(tmp_path):
    result, robot, safety = execute_mock(tmp_path, go=True)
    assert result["abort_rad"] == .25 == read_json(tmp_path / "trial.json")["abort_rad"]
    assert result["outcome"] == "success" and safety.shutdowns == safety.ramps == 1
    commands = np.stack(robot.sent)
    assert np.abs(np.diff(commands, axis=0)[:, :6]).max() <= 0.05000001
    assert np.abs(np.diff(commands, axis=0)[:, 6]).max() <= 0.00500001
    assert not robot.connected


@pytest.mark.parametrize("threshold", [.25, .18, .30])
def test_configurable_abort_boundary_preserves_per_step_clamps(tmp_path, threshold):
    previous = np.zeros(7)
    raw = np.array([threshold, -threshold, 0, 0, 0, 0, .03])
    np.testing.assert_allclose(limit_command(raw, previous, threshold), [.05, -.05, 0, 0, 0, 0, .005])
    raw[0] += 1e-6
    with pytest.raises(ValueError, match="pre_clamp_joint_jump_over"):
        limit_command(raw, previous, threshold)
    result, robot, safety = execute_mock(tmp_path, go=True, policy=FakePolicy(raw), abort_rad=threshold)
    assert result["commands"] == 0 and result["outcome"] == "aborted"
    assert result["abort_rad"] == read_json(tmp_path / "trial.json")["abort_rad"] == threshold
    assert safety.shutdowns == 1 and len(robot.sent) == 1


@pytest.mark.parametrize("threshold", [0, -.1, float("inf"), float("nan")])
def test_invalid_abort_threshold_rejected(threshold):
    with pytest.raises(ValueError, match="finite and positive"):
        limit_command(np.zeros(7), np.zeros(7), threshold)


@pytest.mark.parametrize("command", [[0.26] * 6 + [0], [float("nan")] * 7])
def test_unsafe_prediction_aborts_before_command_and_shuts_down(tmp_path, command):
    result, robot, safety = execute_mock(tmp_path, go=True, policy=FakePolicy(command))
    assert result["outcome"] == "aborted" and result["commands"] == 0
    assert len(robot.sent) == 1  # common-start ramp only
    assert safety.shutdowns == 1 and not robot.connected


def test_hard_timeout_and_enter_abort(tmp_path):
    policy = FakePolicy()
    policy.checkpoint["time_limit_s"] = 0.075
    timed, _, safety = execute_mock(tmp_path / "time", go=True, policy=policy, steps=10)
    assert timed["outcome"] == "timeout" and safety.shutdowns == 1
    stopped, robot, safety = execute_mock(tmp_path / "enter", go=True, abort=lambda: True)
    assert stopped["outcome"] == "aborted" and not robot.sent and safety.shutdowns == 1


def test_control_frequency_includes_prediction_time_and_never_sends_after_limit(tmp_path):
    clock, robot, safety = FakeClock(), MockRobot([0] * 7), TrackingSafety()
    policy = FakePolicy()

    def slow_prediction(state):
        clock.sleep(0.01)
        return state.copy()

    policy.act = slow_prediction
    perception = {"qc": {"perception_failed": False, "obstacle_bumped": False}}
    args = (policy, robot, safety, perception, tmp_path / "normal", {"condition": "none"})
    run_trial(*args, go=True, steps=4, outcome="success", clock=clock, sleep=clock.sleep)
    rows = [json.loads(line) for line in (tmp_path / "normal/control.jsonl").read_text().splitlines()]
    sent_at = [row["monotonic_s"] for row in rows if row["phase"] == "control"]
    np.testing.assert_allclose(np.diff(sent_at), 0.05)  # not 0.05 + inference latency
    policy.checkpoint["time_limit_s"] = 0.005
    result = run_trial(policy, robot, safety, perception, tmp_path / "late", {"condition": "none"},
                       go=True, steps=1, outcome="success", clock=clock, sleep=clock.sleep)
    assert result["commands"] == 0 and result["outcome"] == "timeout"
    assert result["stop_reason"] == "hard_time_limit_after_prediction"


def test_connection_failure_still_calls_shutdown(tmp_path):
    robot, safety, clock = MockRobot([0] * 7), TrackingSafety(), FakeClock()

    def fail():
        raise OSError("mock connection failed")

    robot.connect = fail
    result = run_trial(FakePolicy(), robot, safety,
                       {"qc": {"perception_failed": False, "obstacle_bumped": False}},
                       tmp_path, {"condition": "none"}, go=True, clock=clock, sleep=clock.sleep)
    assert result["outcome"] == "aborted" and safety.shutdowns == 1
    assert not robot.sent


def checkpoint_fixture(tmp_path):
    root = generate(tmp_path / "data")
    episodes, _ = load_episodes(root, box_vertices())
    config = TrainConfig(updates=1)
    model = SlotTransformer()
    for parameter in model.parameters():
        parameter.data.zero_()
    checkpoint = tmp_path / "test.pt"
    torch.save({"interface_version": INTERFACE_VERSION, "model": model.state_dict(), "config": config.to_dict(),
                "normalization": Normalizer.fit(episodes).stats, "obstacle_vertices_m": box_vertices().tolist(),
                "common_start_state": episodes[0].state[0].tolist(), "longest_demo_s": 1.0,
                "time_limit_s": 1.5, "control_hz": 30.0, **mock_floor_fields()}, checkpoint)
    return root, checkpoint


@pytest.mark.parametrize("ensemble_args,enabled,m", [([], True, .1), (["--no-temporal-ensemble"], False, .1),
                                                       (["--temporal-ensemble", "--ensemble-m", ".2"], True, .2)])
def test_deploy_cli_mock_without_robot_packages(tmp_path, ensemble_args, enabled, m):
    root, checkpoint = checkpoint_fixture(tmp_path)
    code = '''
import builtins, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'lerobot', 'piper_sdk', 'pyrealsense2', 'piper_safety'}:
        raise AssertionError('Unexpected hardware import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from real_bc import z_floor
from real_bc.tests.synthetic import ConstantFK
z_floor.load_piper_fk = ConstantFK
from real_bc.deploy_bc import main
main(sys.argv[1:])
'''
    output = tmp_path / "eval" / "trial_001"
    result = subprocess.run([sys.executable, "-c", code, "--checkpoint", str(checkpoint), "--out", str(output),
                             "--perception", str(root / "ep_0000_none/perception.json"), "--condition", "none",
                             "--placement", "new1", "--steps", "2", "--abort-rad", ".28", *ensemble_args],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    trial = read_json(output / "trial.json")
    assert trial["dry_run"] and trial["commands"] == 2
    assert trial["abort_rad"] == .28
    assert trial["temporal_ensemble"] is enabled and trial["ensemble_m"] == m
    records = [json.loads(line) for line in (output / "control.jsonl").read_text().splitlines()]
    predictions = [record for record in records if record["phase"] == "prediction"]
    assert len(predictions) == 2
    for prediction in predictions:
        assert len(prediction["ensemble_command"]) == 7
        if enabled:
            assert np.asarray(prediction["raw_chunk"]).shape == (15, 7)
        else:
            assert prediction["raw_chunk"] is None and prediction["ensemble_command"] == prediction["raw_command"]


@pytest.mark.parametrize("ensemble_args,enabled,m", [([], True, .1), (["--no-temporal-ensemble", "--ensemble-m", ".3"], False, .3)])
def test_abort_threshold_saved_on_initialization_failure(tmp_path, monkeypatch, ensemble_args, enabled, m):
    from real_bc import deploy_bc
    monkeypatch.setattr(deploy_bc, "Policy", lambda _: FakePolicy())
    output = tmp_path / "failed_trial"
    with pytest.raises(FileNotFoundError):
        deploy_bc.main(["--checkpoint", "unused.pt", "--out", str(output), "--condition", "none",
                        "--placement", "new", "--perception", str(tmp_path / "missing.json"), "--abort-rad", ".29", *ensemble_args])
    trial = read_json(output / "trial.json")
    assert trial["outcome"] == "initialization_failed" and trial["abort_rad"] == .29
    assert trial["temporal_ensemble"] is enabled and trial["ensemble_m"] == m


def test_eval_plan_wilson_and_failures_are_kept():
    placements = {condition: [f"new{i}" for i in range(5)] for condition in ("none", "low", "high")}
    plan = make_plan(placements, [{"condition": "none", "placement": "old1"}])
    assert len(plan["trials"]) == 30 and plan["seed"] == 17
    assert [row["arm"] for row in plan["trials"][:4]] == ["S", "SG", "SG", "S"]
    with pytest.raises(ValueError, match="overlaps"):
        make_plan(placements, [{"condition": "low", "placement": "new0"}])
    assert wilson(0, 5)[1] == pytest.approx(0.4344824648)
    assert wilson(5, 5)[0] == pytest.approx(0.5655175352)
    assert wilson(0, 0) == [None, None]
    records = [{**row, "run_id": "run", "dry_run": False, "outcome": "success" if row["arm"] == "SG"
                else "initialization_failed"} for row in plan["trials"]]
    records.append({"dry_run": True})
    summary = summarize(records, plan)
    assert summary["tables"]["pooled"]["S"]["attempts"] == 15
    assert summary["tables"]["pooled"]["S"]["outcomes"]["initialization_failed"] == 15
    assert len(summary["paired"]["SG_only_success"]) == 15
    assert summary["dry_runs_excluded"] == 1 and not summary["plan_check"]["missing"]


def test_eval_missing_repeated_attempts_and_seeds_not_silently_paired():
    base = {"run_id": "run", "placement": "p", "condition": "low", "pair_id": "p", "dry_run": False}
    records = [{**base, "trial_id": "1", "arm": "S", "seed": 17, "outcome": None},
               {**base, "trial_id": "2", "arm": "SG", "seed": 18, "outcome": "success"},
               {**base, "trial_id": "3", "arm": "S", "seed": 17, "outcome": "timeout"}]
    result = summarize(records)
    assert result["attempts"] == 3 and len(result["paired"]["unpaired"]) == 2
    assert set(result["by_seed"]) == {"17", "18"}
    assert result["tables"]["low"]["S"]["outcomes"]["incomplete"] == 1
