"""Execute the supplied lab code with simulated SDKs; never access hardware/GPU."""
import builtins
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

from real_bc.capture_frame import capture_once, main as capture_main
from real_bc.dataset import load_episodes
from real_bc.deploy_bc import run_trial
from real_bc.features import scene_from_perception
from real_bc.io_utils import read_json, write_json
from real_bc import lab_interfaces
from real_bc.lab_interfaces import CAMERA_SERIAL, CommandBackend, default_config, load_live_robot, load_script
from real_bc.perception_prep import PerceptionProcessor, assemble_perception, inspect_mask, review_overlays, write_review
from real_bc.tests.synthetic import box_vertices, generate
from real_bc.tests.test_real_pipeline import FakeClock, FakePolicy
from real_bc.tests.lab_scripts import requires_lab_scripts

SCRIPTS = Path(__file__).resolve().parents[1] / "reference_lab"


@pytest.fixture(autouse=True)
def forbid_real_sdks(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"lerobot", "piper_sdk", "pyrealsense2", "sam2", "nvdiffrast", "estimater"}:
            if name not in sys.modules:
                raise AssertionError("Unmocked hardware/GPU import: " + name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)


def test_example_config_matches_placeholder_defaults(monkeypatch):
    for name in ("LAB_DIR", "ROBOT_PYTHON", "SAM_PYTHON"):
        monkeypatch.setattr(lab_interfaces, name, getattr(lab_interfaces, "PLACEHOLDER_" + name))
    assert read_json(SCRIPTS.parent / "lab_interfaces.example.json") == default_config()
    assert "{serial}" in default_config()["capture_argv"]


class SimRealSense(ModuleType):
    def __init__(self, fail=None):
        super().__init__("pyrealsense2")
        self.fail, self.events, self.waits = fail, [], 0
        self.stream = SimpleNamespace(color="color", depth="depth")
        self.format = SimpleNamespace(bgr8="bgr8", z16="z16")

    def pipeline(self):
        self.events.append("allocate")
        return self

    def config(self):
        return SimpleNamespace(enable_device=lambda serial: self.events.append(("serial", serial)),
                               enable_stream=lambda *args: self.events.append(("stream", args)))

    def start(self, config):
        self.events.append("start")
        if self.fail == "start":
            raise RuntimeError("fake start failure")
        intr = SimpleNamespace(width=60, height=40, fx=50, fy=50, ppx=30, ppy=20, model="none", coeffs=[0]*5)
        return SimpleNamespace(
            get_device=lambda: SimpleNamespace(first_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: .001)),
            get_stream=lambda _: SimpleNamespace(as_video_stream_profile=lambda: SimpleNamespace(get_intrinsics=lambda: intr)))

    def align(self, stream):
        return SimpleNamespace(process=lambda frames: frames)

    def wait_for_frames(self):
        self.waits += 1
        if self.fail == "warmup" and self.waits == 5:
            raise RuntimeError("fake warmup failure")
        color = np.full((40, 60, 3), [11, 22, 33], np.uint8)
        depth = np.full((40, 60), 700, np.uint16)
        return SimpleNamespace(
            get_color_frame=lambda: SimpleNamespace(get_data=lambda: color),
            get_depth_frame=lambda: None if self.fail == "missing_depth" else SimpleNamespace(get_data=lambda: depth))

    def stop(self):
        self.events.append("stop")


@requires_lab_scripts
@pytest.mark.parametrize("failure", [None, "start", "warmup", "missing_depth", "write"])
def test_actual_recorder_snapshot_and_cleanup(tmp_path, monkeypatch, failure):
    rs = SimRealSense(failure)
    monkeypatch.setitem(sys.modules, "pyrealsense2", rs)
    write = cv2.imwrite

    def checked_write(path, data):
        assert rs.events[-1] == "stop", "must close camera before producing files for inference"
        return False if failure == "write" else write(path, data)

    monkeypatch.setattr(cv2, "imwrite", checked_write)
    paths = [tmp_path / name for name in ("rgb.png", "depth.png", "camera_info.json")]
    if failure:
        with pytest.raises((ValueError, RuntimeError, OSError)):
            capture_once(SCRIPTS / "record_demo.py", *paths, width=60, height=40)
        assert not paths[2].exists()
    else:
        capture_once(SCRIPTS / "record_demo.py", *paths, width=60, height=40)
        assert rs.waits == 31  # actual recorder's 30 warmup frames + one aligned snapshot
        assert ("serial", CAMERA_SERIAL) in rs.events
        assert read_json(paths[2])["depth_aligned_to"] == "color"
        np.testing.assert_array_equal(np.asarray(Image.open(paths[0]))[0, 0], [33, 22, 11])
        assert np.asarray(Image.open(paths[1]))[0, 0] == 700
    assert rs.events.count("stop") == 1


def test_snapshot_requires_explicit_flag_and_correct_serial_before_import(tmp_path):
    paths = [tmp_path / name for name in ("rgb.png", "depth.png", "info.json")]
    with pytest.raises(ValueError, match="Only D435"):
        capture_once("missing.py", *paths, serial="other")
    with pytest.raises(SystemExit) as exc:
        capture_main(["--record-demo", "missing.py", "--rgb", str(paths[0]), "--depth", str(paths[1]), "--intr", str(paths[2])])
    assert exc.value.code == 2 and not any(path.exists() for path in paths)


def module(monkeypatch, name, **attrs):
    value = ModuleType(name)
    value.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, value)
    return value


@requires_lab_scripts
@pytest.mark.parametrize("large_object", [False, True])
def test_actual_sam_and_fp_clis_through_adapter_and_shared_center(tmp_path, monkeypatch, large_object):
    calls = []
    height, width = (720, 1280) if large_object else (360, 500)
    box = [100, 60, 650, 330] if large_object else [200, 100, 350, 250]
    module(monkeypatch, "sam2", __path__=[])

    def build(cfg, checkpoint, device):
        calls.append(("sam_model", cfg, checkpoint, device))

    class Predictor:
        def __init__(self, model):
            pass

        def set_image(self, rgb):
            self.shape = rgb.shape[:2]

        def predict(self, *, box, multimask_output):
            assert not multimask_output
            mask = np.zeros(self.shape, bool)
            if large_object:
                mask[130:250, 180:580] = True
            else:
                mask[160:210, 250:300] = True
            return mask[None], [.99], None

    module(monkeypatch, "sam2.build_sam", build_sam2=build)
    module(monkeypatch, "sam2.sam2_image_predictor", SAM2ImagePredictor=Predictor)
    dr = module(monkeypatch, "nvdiffrast.torch", RasterizeCudaContext=lambda: "mock GPU")
    module(monkeypatch, "nvdiffrast", __path__=[], torch=dr)
    vertices = box_vertices() + [.04, -.02, .03]
    mesh_path = tmp_path / "offset.obj"
    mesh_path.write_text("".join("v " + " ".join(map(str, row)) + "\n" for row in vertices))
    mesh = SimpleNamespace(vertices=vertices, vertex_normals=np.zeros_like(vertices),
                           bounding_box_oriented=SimpleNamespace(extents=np.ptp(vertices, axis=0)))
    module(monkeypatch, "trimesh", load=lambda *a, **k: mesh,
           bounds=SimpleNamespace(oriented_bounds=lambda m: (np.eye(4), np.ptp(vertices, axis=0))))
    pose = np.eye(4)
    pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    pose[:3, 3] = [.1, .2, .7]

    class FP:
        def __init__(self, **kwargs):
            np.testing.assert_array_equal(kwargs["model_pts"], vertices)

        def register(self, **kwargs):
            calls.append(("register", kwargs))
            return pose

    module(monkeypatch, "estimater", FoundationPose=FP, PoseRefinePredictor=object, ScorePredictor=object)
    module(monkeypatch, "Utils", draw_posed_3d_box=lambda K, img, **kw: img,
           draw_xyz_axis=lambda vis, **kw: vis)

    def runner(argv, **kwargs):
        # Execute exactly the provided script and argparse, replacing only model/GPU dependencies.
        if "--mesh" in argv:
            assert Path(argv[argv.index("--mesh") + 1]).is_absolute()
        with monkeypatch.context() as context:
            context.setattr(sys, "argv", argv[1:])
            context.setattr(sys, "path", list(sys.path))
            load_script(argv[1], "test_lab_" + Path(argv[1]).stem).main()

    rgb, depth, intr = [tmp_path / p for p in ("rgb.png", "depth.png", "intr.json")]
    Image.fromarray(np.full((height, width, 3), 100, np.uint8)).save(rgb)
    Image.fromarray(np.full((height, width), 700, np.uint16)).save(depth)
    write_json(intr, {"K": [[300, 0, width/2], [0, 300, height/2], [0, 0, 1]], "width": width, "height": height,
                      "depth_scale_m_per_unit": .001})
    config = default_config(SCRIPTS)
    config["fp_mode"] = "subprocess"  # exercise the preserved single-registration CLI
    config["fp_env_script"] = None  # tested separately with a harmless shell worker
    processor = PerceptionProcessor(CommandBackend(config, runner=runner))
    with monkeypatch.context() as context:
        context.chdir(tmp_path)
        frame = processor.process_frame("target", rgb, depth, intr, box, Path("offset.obj"), tmp_path / "out")
    assert frame["qc"]["failures"] == []
    assert len(list(review_overlays(frame))) == 3
    np.testing.assert_array_equal(np.loadtxt(frame["registration_pose_txt"]), pose)
    assert frame["qc"]["median_depth_m"] == pytest.approx(.7)
    assert calls[0][0] == "sam_model" and calls[0][-1] == "cuda:0"
    registered = calls[1][1]
    expected_crop = 480 if large_object else 320
    assert registered["rgb"].shape[:2] == (expected_crop, expected_crop) and registered["iteration"] == 5
    assert registered["ob_mask"].sum() == frame["qc"]["mask_pixels"]
    assert registered["K"][0, 2] < width/2  # real crop adjusted the principal point
    assert registered["depth"].max() == pytest.approx(.7)
    perception = assemble_perception({"target": frame}, "none")
    np.testing.assert_allclose(perception["T_target"], pose)  # original object origin is preserved
    scene = scene_from_perception(perception, "none")
    np.testing.assert_allclose(scene.target[:3], [.12, .24, .73])
    root = generate(tmp_path / "data")
    write_json(root / "ep_0000_none/perception.json", perception)
    episodes, _ = load_episodes(root, box_vertices())
    np.testing.assert_array_equal(episodes[0].scene.target, scene.target)
    write_review([{"episode": "ep_0000", "condition": "none", **perception}], tmp_path / "review")
    assert (tmp_path / "review/contact_none.png").is_file()


def test_fp_env_and_physical_gpu_are_applied_with_literal_paths(tmp_path):
    env = tmp_path / "env with spaces.sh"
    env.write_text("export CUDA_VISIBLE_DEVICES=7\nexport FP_TEST_ACTIVE=yes\n")
    worker = tmp_path / "worker.py"
    worker.write_text("import os, sys\nprint(os.environ['FP_TEST_ACTIVE'], os.environ['CUDA_VISIBLE_DEVICES'], sys.argv[1:])\n")
    backend = CommandBackend({"fp_env_script": str(env), "register_argv": [sys.executable, str(worker), "--crop", "{crop}", "{rgb_path}"]})
    log = tmp_path / "fp.log"
    backend.register(crop=320, rgb_path="literal$(do_not_execute).png", log_path=log)
    assert "yes 1" in log.read_text() and "literal$(do_not_execute).png" in log.read_text()


@pytest.mark.parametrize("units", [50, 3100])
def test_qc_uses_actual_fp_valid_depth_range(tmp_path, units):
    rgb, depth, mask, overlay = [tmp_path / p for p in ("rgb.png", "depth.png", "mask.png", "overlay.png")]
    Image.fromarray(np.zeros((40, 60, 3), np.uint8)).save(rgb)
    Image.fromarray(np.full((40, 60), units, np.uint16)).save(depth)
    m = np.zeros((40, 60), np.uint8)
    m[10:22, 15:30] = 255
    Image.fromarray(m).save(mask)
    qc = inspect_mask(rgb, depth, mask, [5, 5, 50, 35],
                      {"K": np.eye(3).tolist(), "width": 60, "height": 40, "depth_scale_m_per_unit": .001}, overlay)
    assert "fewer_than_50_valid_depth_pixels" in qc["failures"]


class RawRobot:
    def __init__(self, safety, stuck=False):
        self.q = np.array([.1] * 6 + [.02])
        self.safety, self.stuck, self.sent, self.is_connected = safety, stuck, [], False
        self.disabled, self.shutdown_events = False, []
        self.follower_arm = SimpleNamespace(safe_disable_position=[0] * 6,
                                           safe_disconnect=lambda: self.shutdown_events.append("follower_safe_disconnect"),
                                           connect=self.disable)
        self.master_arm = SimpleNamespace(safe_disconnect_master=self.forbidden_master, connect=self.forbidden_master)

    @property
    def connected(self):
        return self.is_connected

    def forbidden_master(self, *args, **kwargs):
        pytest.fail("master must not receive commands or be disabled")

    def disable(self, *, enable):
        assert enable is False and not self.is_connected  # __del__ neutralized first
        self.disabled = True
        self.shutdown_events.append("follower_disabled")

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        pytest.fail("LeRobot disconnect must never be called")

    def capture_observation(self):
        return {"observation.state": self.q * np.array([self.safety.JOINT_FACTOR] * 6 + [self.safety.GRIP_FACTOR])}

    def send_action(self, command):
        self.sent.append(np.asarray(command).copy())
        if not self.stuck:
            self.q = self.sent[-1].copy()


@requires_lab_scripts
def test_actual_safety_raw_conversion_factory_and_full_mock_trial(tmp_path, monkeypatch):
    safety = load_script(SCRIPTS / "piper_safety.py", "test_supplied_safety")
    robot = RawRobot(safety)
    calls = []

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        return robot

    module(monkeypatch, "lerobot.common.robot_devices.robots.utils", make_robot=factory)
    loaded_robot, safety = load_live_robot(default_config(SCRIPTS))
    assert loaded_robot is robot
    assert calls == [(("piper",), {"inference_time": True, "cameras": {}})]
    np.testing.assert_allclose(safety.read_state(robot), robot.q)
    clock = FakeClock()
    monkeypatch.setattr(safety.lab, "time", SimpleNamespace(time=clock, sleep=clock.sleep))
    policy = FakePolicy(command=np.zeros(7), hz=20)
    trial = run_trial(policy, robot, safety, {"qc": {"perception_failed": False, "obstacle_bumped": False}},
                      tmp_path, {"condition": "none"}, go=True, steps=3, clock=clock, sleep=clock.sleep, outcome="success")
    assert trial["outcome"] == "success" and trial["commands"] == 3 and not robot.connected
    assert robot.disabled and robot.shutdown_events == ["follower_safe_disconnect", "follower_disabled"]
    np.testing.assert_allclose(safety.read_state(robot), [0] * 6 + [.07], atol=1e-8)
    assert trial['exit_shutdown']['open_confirmed']
    # Real ramp respects its own tighter per-command limit, in rad/m.
    initial = np.array([.1] * 6 + [.02])
    differences = np.diff(np.vstack([initial, robot.sent]), axis=0)
    assert np.abs(differences[:, :6]).max() <= .02000001
    rows = [json.loads(line) for line in (tmp_path / "control.jsonl").read_text().splitlines()]
    ramp = next(row for row in rows if row["phase"] == "start_ramp")
    assert ramp["fps"] == 20 and ramp["reached"]


@requires_lab_scripts
@pytest.mark.parametrize("confirmation", ["enter", "ctrl_c", "eof"])
def test_actual_ramp_timeout_aborts_before_policy_and_shutdown_still_runs(tmp_path, monkeypatch, capsys, confirmation):
    safety = load_script(SCRIPTS / "piper_safety.py", "test_supplied_safety_timeout")
    robot, clock = RawRobot(safety, stuck=True), FakeClock()
    monkeypatch.setattr(safety, "time", SimpleNamespace(time=clock, sleep=clock.sleep))
    policy = FakePolicy()

    def must_not_predict(state):
        pytest.fail("policy cannot run after ramp returned False")

    policy.act = must_not_predict
    prompts = []

    def confirm(message):
        prompts.append(message)
        if confirmation == "ctrl_c":
            raise KeyboardInterrupt
        if confirmation == "eof":
            raise EOFError
        return ""

    monkeypatch.setattr(builtins, "input", confirm)
    result = run_trial(policy, robot, safety, {"qc": {"perception_failed": False, "obstacle_bumped": False}},
                       tmp_path, {"condition": "none"}, go=True, clock=clock, sleep=clock.sleep)
    assert result["outcome"] == "aborted" and result["commands"] == 0 and not robot.connected
    assert "start_ramp_failed_or_timed_out" in result["stop_reason"]
    assert len(prompts) == 1 and "NOT confirmed" in prompts[0]
    assert robot.disabled is (confirmation == "enter")
    if confirmation == "ctrl_c":
        assert "left ENABLED" in capsys.readouterr().out
    if confirmation == "eof":
        assert result["shutdown_error"].startswith("EOFError")


@requires_lab_scripts
@pytest.mark.parametrize("go", [False, True])
def test_supplied_replay_with_mock_robot_only(tmp_path, monkeypatch, go):
    safety = load_script(SCRIPTS / "piper_safety.py", "piper_safety")
    robot, clock = RawRobot(safety), FakeClock()
    monkeypatch.setattr(safety, "time", SimpleNamespace(time=clock, sleep=clock.sleep))
    for name in ("lerobot", "lerobot.common", "lerobot.common.robot_devices", "lerobot.common.robot_devices.robots"):
        module(monkeypatch, name, __path__=[])
    calls = []

    def make_robot(*args, **kwargs):
        calls.append((args, kwargs))
        return robot

    module(monkeypatch, "lerobot.common.robot_devices.robots.utils", make_robot=make_robot)
    root = generate(tmp_path / "data")
    replay = load_script(SCRIPTS / "replay_demo.py", "test_supplied_replay")
    monkeypatch.setattr(replay, "time", SimpleNamespace(sleep=clock.sleep))
    monkeypatch.setattr(builtins, "input", lambda _: "")
    monkeypatch.setattr(sys, "argv", [str(SCRIPTS / "replay_demo.py"), str(root / "ep_0000_none"), *(["--go"] if go else [])])
    replay.main()
    assert calls == [(("piper",), {"inference_time": True, "cameras": {}})]
    assert not robot.is_connected and robot.disabled is go
    assert bool(robot.sent) is go


def test_recorded_joint_order_checked_without_rescaling(tmp_path):
    root = generate(tmp_path / "data")
    episodes, report = load_episodes(root, box_vertices())
    assert len(episodes) == 3 and not report["excluded"]
    ep = root / "ep_0000_none"
    with np.load(ep / "lowdim.npz") as data:
        arrays = dict(data)
    np.testing.assert_array_equal(episodes[0].state, arrays["state"])
    np.testing.assert_array_equal(episodes[0].action, arrays["action"])
    arrays["joint_names"] = arrays["joint_names"][::-1]
    np.savez(ep / "lowdim.npz", **arrays)
    episodes, report = load_episodes(root, box_vertices())
    assert len(episodes) == 2 and "joint_names" in report["excluded"][0]["reason"]
