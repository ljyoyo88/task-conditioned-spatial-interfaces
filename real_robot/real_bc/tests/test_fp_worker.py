"""Actual worker process + original register_one CLI, with simulated FP kernels.

The opt-in GPU test below uses real models/data and enforces the same tolerance.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from real_bc.fp_client import WorkerClient
from real_bc.fp_worker import atomic_json
from real_bc.io_utils import read_json, write_json
from real_bc.lab_interfaces import CommandBackend, default_config
from real_bc.tests.synthetic import box_vertices
from real_bc.tests.test_real_pipeline import images, FakeClock, FakePolicy, MockRobot, TrackingSafety
from real_bc.tests.lab_scripts import requires_lab_scripts

SCRIPTS = Path(__file__).resolve().parents[1] / "reference_lab"
WORKER = SCRIPTS.parent / "fp_worker.py"


@pytest.fixture
def fake_fp(tmp_path):
    """Importable fake kernels, shared by untouched standalone and worker paths."""
    folder = tmp_path / "FP with spaces $(literal)"
    folder.mkdir()
    (folder / "events.py").write_text('''
import json, os
from pathlib import Path
def event(name, **values):
    with Path(__file__).with_name('events.jsonl').open('a') as f:
        f.write(json.dumps(dict(name=name, pid=os.getpid(), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), **values)) + '\\n')
''')
    (folder / "estimater.py").write_text('''
import numpy as np
from events import event
class ScorePredictor:
    def __init__(self): event('scorer')
class PoseRefinePredictor:
    def __init__(self): event('refiner')
class FoundationPose:
    def __init__(self, **kw):
        self.points = kw['model_pts'].copy()
        self.debug_dir = kw['debug_dir']
        self.calls = 0
        event('estimator', points=self.points.tolist())
    def register(self, K, rgb, depth, ob_mask, iteration):
        self.calls += 1
        event('register', calls=self.calls, K=K.tolist(), shape=list(rgb.shape),
              color=rgb[0,0].tolist(), depth_sum=float(depth.sum()), mask=int(ob_mask.sum()), iteration=iteration)
        p = np.eye(4)
        angle = float(rgb[0,0,0] + K[0,2]) / 1000
        c,s = np.cos(angle),np.sin(angle)
        p[:3,:3] = [[c,-s,0],[s,c,0],[0,0,1]]
        p[:3,3] = [K[0,2]/1000, ob_mask.sum()/1e6, depth[ob_mask].mean()]
        p[:3,3] += self.points.mean(axis=0)
        return p
''')
    (folder / "nvdiffrast").mkdir()
    (folder / "nvdiffrast/__init__.py").write_text("")
    (folder / "nvdiffrast/torch.py").write_text("from events import event\nclass RasterizeCudaContext:\n    def __init__(self): event('context')\n")
    (folder / "trimesh.py").write_text('''
import numpy as np
from pathlib import Path
from types import SimpleNamespace
class Mesh:
    def __init__(self, v): self.vertices = v; self.vertex_normals = np.zeros_like(v)
    @property
    def bounding_box_oriented(self): return SimpleNamespace(extents=np.ptp(self.vertices,axis=0))
    def apply_scale(self, s): self.vertices *= s

def load(path, force):
    v = np.load(path) if str(path).endswith('.npy') else np.asarray([list(map(float,line.split()[1:4]))
        for line in Path(path).read_text().splitlines() if line.startswith('v ')])
    return Mesh(v)
bounds = SimpleNamespace(oriented_bounds=lambda mesh:(np.eye(4), np.ptp(mesh.vertices,axis=0)))
''')
    (folder / "Utils.py").write_text("def draw_posed_3d_box(K, img, **kw): return img\ndef draw_xyz_axis(vis, **kw): return vis\n")
    config = default_config(SCRIPTS)
    config.update(fp_env_script=None, fp_worker_fallback=False, timeout_s=15)
    config["register_argv"][0] = sys.executable
    config["register_argv"][config["register_argv"].index("--fp_dir") + 1] = str(folder)
    meshes = []
    for index in range(2):
        mesh = tmp_path / f"mesh{index}.obj"
        mesh.write_text("".join("v " + " ".join(map(str, point)) + "\n"
                                for point in box_vertices() + index * .01))
        meshes.append(mesh)
    return SimpleNamespace(folder=folder, config=config, meshes=meshes)


def events(fp):
    return [json.loads(line) for line in (fp.folder / "events.jsonl").read_text().splitlines()]


def request_values(tmp_path, mesh, *, large=False, name="frame"):
    h, w = (720, 1280) if large else (360, 500)
    rgb, depth, mask, intr = [tmp_path / (name + suffix) for suffix in ("_rgb.png", "_depth.png", "_mask.png", "_K.json")]
    Image.fromarray(np.full((h, w, 3), [11, 22, 33], np.uint8)).save(rgb)
    d = np.full((h, w), 700, np.uint16)
    d[160, 260:265] = [0, 50, 99, 3001, 9000]  # actual source's .1..3m filter
    Image.fromarray(d).save(depth)
    m = np.zeros((h, w), np.uint8)
    m[130:250, 180:580] = 255 if large else 0
    if not large:
        m[160:210, 250:300] = 255
    Image.fromarray(m).save(mask)
    write_json(intr, {"K": [[300, 0, w/2], [0, 300, h/2], [0, 0, 1]], "depth_scale_m_per_unit": .001})
    return dict(rgb_path=rgb, depth_path=depth, mask_path=mask, camera_info_path=intr,
                mesh_path=mesh, crop=320, pose_path=tmp_path / (name + "_pose.npy"), log_path=tmp_path / (name + ".log"))


def pose_error(first, second):
    translation_m = float(np.linalg.norm(first[:3, 3] - second[:3, 3]))
    cosine = (np.trace(first[:3, :3].T @ second[:3, :3]) - 1) / 2
    rotation_deg = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    return translation_m, rotation_deg


@requires_lab_scripts
@pytest.mark.parametrize("large", [False, True])
def test_worker_matches_original_cli_and_loads_two_meshes_once(tmp_path, fake_fp, large):
    first = request_values(tmp_path, fake_fp.meshes[0], large=large)
    second = request_values(tmp_path, fake_fp.meshes[1], large=not large, name="other")
    # Alternate meshes, changed images on a cached mesh, then repeat the original.
    sequence = [first, second, {**second, "mesh_path": fake_fp.meshes[0]}, first]
    original_config = {**fake_fp.config, "fp_mode": "subprocess"}
    with CommandBackend(fake_fp.config) as worker, CommandBackend(original_config) as original:
        for index, values in enumerate(sequence):
            diagnostic = worker.register(**values)
            current = np.load(values["pose_path"])
            original.register(**{**values, "pose_path": tmp_path / f"original{index}.npy",
                                 "log_path": tmp_path / f"original{index}.log"})
            reference = np.load(tmp_path / f"original{index}.npy")
            translation_m, rotation_deg = pose_error(current, reference)
            assert translation_m < .001 and rotation_deg < 1.0
            np.testing.assert_array_equal(current, reference)
            assert diagnostic["registration_worker"]["cache"]["requests"] == index + 1
        worker_pid = worker.worker.process.pid
        process = worker.worker.process
        cache = diagnostic["registration_worker"]["cache"]
        assert cache == dict(scorer_loads=1, refiner_loads=1, contexts=1, estimators=2, estimator_builds=2, requests=4)
    assert process.poll() is not None  # owned workers always exit with the batch
    trace = events(fake_fp)
    resident = [row for row in trace if row["pid"] == worker_pid]
    assert [row["name"] for row in resident].count("scorer") == 1
    assert [row["name"] for row in resident].count("refiner") == 1
    assert [row["name"] for row in resident].count("context") == 1
    assert [row["name"] for row in resident].count("estimator") == 2
    registered = [row for row in resident if row["name"] == "register"]
    assert [row["calls"] for row in registered] == [1, 1, 2, 3]
    assert registered[0]["shape"][:2] == ([480, 480] if large else [320, 320])
    # Compare preprocessing too; a constant fake pose would not detect drift.
    references = [row for row in trace if row["name"] == "register" and row["pid"] != worker_pid]
    for current, reference in zip(registered, references):
        for key in ("K", "shape", "color", "depth_sum", "mask", "iteration"):
            assert current[key] == reference[key]


@pytest.fixture
def external_worker(tmp_path, fake_fp):
    directory = tmp_path / "resident"
    log_path = tmp_path / "resident.log"
    with log_path.open("w") as log:
        process = subprocess.Popen([sys.executable, str(WORKER), "--fp-dir", str(fake_fp.folder),
                                    "--register-script", str(SCRIPTS / "register_one.py"),
                                    "--work-dir", str(directory)], stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 15
            while not (directory / "ready.json").is_file():
                assert process.poll() is None, log_path.read_text()
                assert time.monotonic() < deadline, log_path.read_text()
                time.sleep(.02)
            yield directory, process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


@requires_lab_scripts
def test_external_worker_survives_clients_and_request_errors(tmp_path, fake_fp, external_worker):
    directory, process = external_worker
    config = {**fake_fp.config, "fp_worker_dir": str(directory)}
    values = request_values(tmp_path, fake_fp.meshes[0])
    sessions = []
    for _ in range(2):
        with CommandBackend(config) as backend:
            sessions.append(backend.register(**values)["registration_worker_session"])
        assert process.poll() is None
    assert len(set(sessions)) == 1
    with CommandBackend(config) as backend:
        bad = tmp_path / "empty.png"
        Image.fromarray(np.zeros((360, 500), np.uint8)).save(bad)
        with pytest.raises(ValueError, match="FP registration failed"):
            backend.register(**{**values, "mask_path": bad})
        result = backend.register(**values)
        assert result["registration_backend"] == "worker"
    assert not list((directory / "requests").glob("*.json"))
    assert not list((directory / "responses").glob("*.json"))
    assert sum(row["name"] == "context" for row in events(fake_fp)) == 1


@requires_lab_scripts
def test_worker_startup_fallback_is_explicit_once_and_can_be_disabled(tmp_path, fake_fp):
    config = {**fake_fp.config, "fp_worker_dir": str(tmp_path / "missing"), "fp_worker_fallback": True}
    values = request_values(tmp_path, fake_fp.meshes[0])
    with CommandBackend(config) as backend, pytest.warns(RuntimeWarning, match="startup failed") as warnings:
        first = backend.register(**values)
        second = backend.register(**values)
    assert len(warnings) == 1
    assert first["registration_backend"] == second["registration_backend"] == "subprocess"
    assert "not ready" in first["registration_worker_start_error"]
    with CommandBackend({**config, "fp_worker_fallback": False}) as backend:
        with pytest.raises(RuntimeError, match="not ready"):
            backend.register(**values)


@requires_lab_scripts
def test_external_worker_rejects_second_server_and_different_source(tmp_path, fake_fp, external_worker):
    directory, process = external_worker
    duplicate = subprocess.run([sys.executable, str(WORKER), "--fp-dir", str(fake_fp.folder),
                                "--register-script", str(SCRIPTS / "register_one.py"),
                                "--work-dir", str(directory)], capture_output=True, text=True, timeout=15)
    assert duplicate.returncode != 0 and "already owns" in duplicate.stderr
    assert read_json(directory / "ready.json")["pid"] == process.pid
    script = tmp_path / "different.py"
    script.write_text((SCRIPTS / "register_one.py").read_text() + "\n# changed\n")
    config = {**fake_fp.config, "fp_worker_dir": str(directory), "register_argv": list(fake_fp.config["register_argv"])}
    config["register_argv"][1] = str(script)
    with CommandBackend(config) as backend:
        with pytest.raises(RuntimeError, match="hash"):
            backend.register(**request_values(tmp_path, fake_fp.meshes[0]))
    assert process.poll() is None


@requires_lab_scripts
def test_batch_perception_reuses_one_worker_for_all_episodes(images, tmp_path, fake_fp):
    root, boxes, _ = images
    sam = tmp_path / "sam.py"
    sam.write_text("import sys, numpy as np\nfrom PIL import Image\nm=np.zeros((40,60), np.uint8)\nm[10:22,15:30]=255\nImage.fromarray(m).save(sys.argv[1])\n")
    config = {**fake_fp.config, "sam_argv": [sys.executable, str(sam), "{mask_path}"]}
    write_json(tmp_path / "interfaces.json", config)
    write_json(tmp_path / "boxes.json", boxes)
    result = subprocess.run([sys.executable, "-m", "real_bc.perception_prep", "--data-root", str(root),
                             "--boxes", str(tmp_path / "boxes.json"), "--interfaces", str(tmp_path / "interfaces.json"),
                             "--target-mesh", str(fake_fp.meshes[0]), "--obstacle-mesh", str(fake_fp.meshes[1]),
                             "--out", str(tmp_path / "review")], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    rows = read_json(tmp_path / "review/summary.json")
    assert len(rows) == 3 and all(not any(row["qc"].values()) for row in rows)
    records = [frame for row in rows for frame in row["frames"].values()]
    assert len(records) == 7 and {row["registration_backend"] for row in records} == {"worker"}
    assert len({row["registration_worker_session"] for row in records}) == 1
    assert records[-1]["registration_worker"]["cache"]["estimator_builds"] == 2
    trace = events(fake_fp)
    assert sum(row["name"] == "context" for row in trace) == 1
    assert sum(row["name"] == "register" for row in trace) == 7


@requires_lab_scripts
def test_go_cli_two_trials_share_external_worker_on_mock_robot(tmp_path, fake_fp, external_worker, monkeypatch, assumed_gate_for_unrelated_test):
    from real_bc import deploy_bc
    from real_bc.tests.test_real_pipeline import camera_info, write_frame
    directory, process = external_worker
    sam = tmp_path / "sam.py"
    sam.write_text("import sys, numpy as np\nfrom PIL import Image\nm=np.zeros((40,60), np.uint8)\nm[10:22,15:30]=255\nImage.fromarray(m).save(sys.argv[1])\n")
    config = {**fake_fp.config, "sam_argv": [sys.executable, str(sam), "{mask_path}"]}
    interfaces, boxes_path = tmp_path / "interfaces.json", tmp_path / "boxes.json"
    write_json(interfaces, config)
    write_json(boxes_path, {name: [5, 5, 50, 35] for name in ("target", "obstacle_low", "obstacle_high")})

    def capture(self, rgb_path, depth_path, camera_info_path):
        write_frame(rgb_path, depth_path)
        write_json(camera_info_path, camera_info())

    monkeypatch.setattr(CommandBackend, "capture", capture)
    policy = FakePolicy()
    policy.vertices = box_vertices() + .01
    policy.config.obstacle_bump_threshold_m = .010
    monkeypatch.setattr(deploy_bc, "Policy", lambda path: policy)
    robots, safeties = [], []

    def live_robot(config):
        robot, safety = MockRobot([0] * 7), TrackingSafety()
        robots.append(robot)
        safeties.append(safety)
        return robot, safety

    monkeypatch.setattr(deploy_bc, "load_live_robot", live_robot)
    run_trial = deploy_bc.run_trial

    def run_with_clock(*args, **kwargs):
        clock = FakeClock()
        return run_trial(*args, **kwargs, clock=clock, sleep=clock.sleep, emit=lambda _: None)

    monkeypatch.setattr(deploy_bc, "run_trial", run_with_clock)
    sessions = []
    for index in range(2):
        answers = iter(["", "", "y", "success", "y", "mock robot"])
        monkeypatch.setattr("builtins.input", lambda _: next(answers))
        out = tmp_path / f"trial{index}"
        deploy_bc.main(["--perception-gate", str(assumed_gate_for_unrelated_test), "--checkpoint", str(tmp_path / "mock.pt"), "--out", str(out),
                        "--condition", "low", "--placement", "test", "--go", "--interfaces", str(interfaces),
                        "--boxes", str(boxes_path), "--target-mesh", str(fake_fp.meshes[0]),
                        "--obstacle-mesh", str(fake_fp.meshes[1]), "--fp-worker-dir", str(directory),
                        "--abort-rad", "0.27"])
        row = read_json(out / "trial.json")
        assert row["abort_rad"] == .27 and row["outcome"] == "success" and not row["dry_run"]
        assert row["obstacle_crossing_success"] is True and row["failure_stage"] == "none"
        perception = read_json(out / "perception.json")
        for frame in perception["frames"].values():
            sessions.append(frame["registration_worker_session"])
            assert frame["registration_backend"] == "worker"
        assert process.poll() is None
    assert len(set(sessions)) == 1
    trace = events(fake_fp)
    assert sum(row["name"] == "context" for row in trace) == 1
    assert sum(row["name"] == "estimator" for row in trace) == 2
    assert sum(row["name"] == "register" for row in trace) == 4
    assert all(safety.shutdowns == safety.ramps == 1 for safety in safeties)
    assert all(not robot.connected for robot in robots)


@requires_lab_scripts
def test_worker_timeout_does_not_fall_back_and_stale_requests_are_rejected(tmp_path, fake_fp, external_worker):
    directory, process = external_worker
    config = {**fake_fp.config, "fp_worker_dir": str(directory), "fp_worker_fallback": True, "timeout_s": .1}
    values = request_values(tmp_path, fake_fp.meshes[0])
    # Pause only our mock worker so a request cannot complete before timeout.
    import signal
    os.kill(process.pid, signal.SIGSTOP)
    try:
        with CommandBackend(config) as backend:
            with pytest.raises(TimeoutError):
                backend.register(**values)
        assert not values["pose_path"].exists()
        assert not list((directory / "requests").glob("*.json"))
    finally:
        os.kill(process.pid, signal.SIGCONT)
    assert not any(row["name"] == "register" for row in events(fake_fp))
    request_id = "0000-stale"
    atomic_json(directory / "requests" / (request_id + ".json"),
                dict(session="old-session", id=request_id, expires_at=time.time() + 5, argv=[]))
    response = directory / "responses" / (request_id + ".json")
    deadline = time.monotonic() + 5
    while not response.exists():
        assert time.monotonic() < deadline
        time.sleep(.02)
    assert not read_json(response)["ok"] and "Stale" in read_json(response)["error"]


def test_real_foundationpose_worker_equivalence(tmp_path):
    """Opt-in: actual FP environment + two real mesh/RGB-D/mask cases, no robot."""
    manifest = os.environ.get("REAL_BC_FP_EQUIVALENCE_MANIFEST")
    if not manifest:
        pytest.skip("Set REAL_BC_FP_EQUIVALENCE_MANIFEST for actual FP/CUDA pose comparison")
    from real_bc.fp_equivalence import check_manifest
    report = check_manifest(Path(manifest), tmp_path / "actual_fp")
    print(json.dumps(report, indent=2))
    assert report["passed"], report


@requires_lab_scripts
def test_equivalence_report_runs_both_paths_and_repeats_inputs(tmp_path, fake_fp):
    from real_bc.fp_equivalence import check_manifest
    config_path = tmp_path / "interfaces.json"
    write_json(config_path, fake_fp.config)
    cases = [request_values(tmp_path, mesh, name=f"case{index}", large=bool(index))
             for index, mesh in enumerate(fake_fp.meshes)]
    required = ("rgb_path", "depth_path", "mask_path", "camera_info_path", "mesh_path")
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"interfaces": str(config_path),
                          "cases": [{key: str(case[key]) for key in required} for case in cases]})
    report = check_manifest(manifest, tmp_path / "comparison")
    assert report["passed"] and report["cache_passed"]
    assert len(report["comparisons"]) == 4
    assert report["max_translation_error_m"] == 0 and report["max_rotation_error_deg"] < 1e-5
    assert read_json(tmp_path / "comparison/equivalence.json") == report


@requires_lab_scripts
def test_worker_sources_fp_environment_once_with_literal_paths(tmp_path, fake_fp):
    import shlex
    counter = tmp_path / 'env_count.txt'
    env = tmp_path / 'environment with spaces.sh'
    env.write_text('export CUDA_VISIBLE_DEVICES=7\nprintf "loaded\\n" >> ' + shlex.quote(str(counter)) + '\n')
    config = {**fake_fp.config, 'fp_env_script': str(env), 'fp_gpu': '1'}
    values = request_values(tmp_path, fake_fp.meshes[0], name='literal$(never_execute)')
    with CommandBackend(config) as backend:
        backend.register(**values)
        backend.register(**values)
    assert counter.read_text().splitlines() == ['loaded']
    assert values['pose_path'].is_file()
    assert all(row['gpu'] == '1' for row in events(fake_fp))
