"""Sequential FoundationPose file worker; run this script with the FP environment.

The supplied register_one.py remains the registration implementation. Only its
model/context/estimator factories are replaced, inside this isolated process.
No training, camera or robot packages are imported here.
"""
import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import uuid

PROTOCOL = 1


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(data, allow_nan=False) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text())


@contextmanager
def replaced_attributes(changes):
    originals = [(module, name, getattr(module, name)) for module, name, _ in changes]
    try:
        for module, name, value in changes:
            setattr(module, name, value)
        yield
    finally:
        for module, name, value in originals:
            setattr(module, name, value)


class Registrar:
    """One scorer/refiner/context, one estimator per unchanged mesh and scale.

    Calls register(), never track_one(). Request preprocessing, adaptive crop,
    pose saving and visualization run through the original script's main().
    This object is deliberately single-threaded (main uses sys.argv/sys.path).
    """
    def __init__(self, fp_dir, register_script):
        self.fp_dir = Path(fp_dir).expanduser().resolve()
        self.script = Path(register_script).expanduser().resolve()
        self.source_sha256 = hashlib.sha256(self.script.read_bytes()).hexdigest()
        spec = importlib.util.spec_from_file_location("real_bc_lab_register", self.script)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        sys.path.insert(0, str(self.fp_dir))
        import estimater
        import nvdiffrast.torch as dr
        self.estimater, self.dr = estimater, dr
        self.factory = estimater.FoundationPose
        self.scorer = estimater.ScorePredictor()
        self.refiner = estimater.PoseRefinePredictor()
        self.glctx = dr.RasterizeCudaContext()
        self.estimators = {}
        self.requests = 0
        self.estimator_builds = 0

    def register(self, argv):
        # main() still validates the entire CLI. These arguments identify the
        # cached object and constrain the worker to its startup FP installation.
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        for name in ("fp_dir", "mesh", "out"):
            parser.add_argument("--" + name, required=True)
        parser.add_argument("--mesh_scale", type=float, default=1.0)
        args, _ = parser.parse_known_args(argv)
        if Path(args.fp_dir).expanduser().resolve() != self.fp_dir:
            raise ValueError("Request fp_dir differs from worker installation")
        mesh_path = Path(args.mesh).expanduser().resolve()
        # Content identity also invalidates the cache when a mesh is replaced
        # at the same path; include the path for sidecar textures/materials.
        key = (str(mesh_path), hashlib.sha256(mesh_path.read_bytes()).hexdigest(), args.mesh_scale)

        def estimator(**kwargs):
            if key not in self.estimators:
                self.estimators[key] = self.factory(**kwargs)
                self.estimator_builds += 1
            cached = self.estimators[key]
            # Each request keeps its own diagnostics. Mesh and GPU buffers stay
            # resident; register() initializes the new frame independently.
            cached.debug_dir = kwargs["debug_dir"]
            return cached

        changes = [(self.estimater, "ScorePredictor", lambda: self.scorer),
                   (self.estimater, "PoseRefinePredictor", lambda: self.refiner),
                   (self.dr, "RasterizeCudaContext", lambda: self.glctx),
                   (self.estimater, "FoundationPose", estimator)]
        original_argv, original_path = sys.argv, list(sys.path)
        started = time.monotonic()
        self.requests += 1
        try:
            with replaced_attributes(changes):
                sys.argv = [str(self.script), *argv]
                self.module.main()
            import numpy as np
            prefix = Path(args.out).expanduser()
            pose_path = Path(str(prefix) + "_pose.txt")
            overlay = Path(str(prefix) + "_overlay.png")
            if not overlay.is_file():
                raise ValueError("register_one did not produce its overlay")
            pose = np.loadtxt(pose_path)
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError("register_one produced an invalid pose")
            return {"pose": pose.tolist(), "pose_txt": str(pose_path), "overlay": str(overlay),
                    "elapsed_s": time.monotonic() - started,
                    "cache": {"scorer_loads": 1, "refiner_loads": 1, "contexts": 1,
                              "estimators": len(self.estimators), "estimator_builds": self.estimator_builds,
                              "requests": self.requests}, "source_sha256": self.source_sha256}
        except BaseException:
            # Failed registrations must not leave a half-updated estimator in
            # the cache for the next frame. Shared predictors/context survive.
            self.estimators.pop(key, None)
            raise
        finally:
            sys.argv = original_argv
            sys.path[:] = original_path


def serve(work_dir, fp_dir, register_script):
    work_dir = Path(work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    requests, responses = work_dir / "requests", work_dir / "responses"
    requests.mkdir(exist_ok=True)
    responses.mkdir(exist_ok=True)
    # flock is released by the OS on crash. Never remove/recreate the lock file.
    with (work_dir / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"An FP worker already owns {work_dir}") from exc
        ready_path = work_dir / "ready.json"
        ready_path.unlink(missing_ok=True)
        session = uuid.uuid4().hex
        try:
            registrar = Registrar(fp_dir, register_script)
            atomic_json(ready_path, {"protocol": PROTOCOL, "session": session, "pid": os.getpid(),
                                    "fp_dir": str(registrar.fp_dir), "register_script": str(registrar.script),
                                    "source_sha256": registrar.source_sha256})
            print(f"FP worker ready: {work_dir}", flush=True)
            while True:
                pending = sorted(requests.glob("*.json"))
                for path in pending:
                    request_id = path.stem
                    response = {"id": request_id, "session": session}
                    try:
                        request = read_json(path)
                        if request.get("session") != session or request.get("id") != request_id:
                            raise ValueError("Stale worker session or mismatched request id")
                        if time.time() > float(request["expires_at"]):
                            raise TimeoutError("Request expired before registration")
                        argv = request["argv"]
                        if not isinstance(argv, list) or not all(isinstance(x, str) for x in argv):
                            raise ValueError("Request argv must be a string list")
                        log_path = Path(request["log_path"])
                        log_path.parent.mkdir(parents=True, exist_ok=True)
                        with log_path.open("w") as log, redirect_stdout(log), redirect_stderr(log):
                            try:
                                result = registrar.register(argv)
                            except (Exception, SystemExit):
                                traceback.print_exc()
                                raise
                        response.update(ok=True, result=result)
                    except (Exception, SystemExit) as exc:
                        response.update(ok=False, error=f"{type(exc).__name__}: {exc}")
                    atomic_json(responses / path.name, response)
                    path.unlink(missing_ok=True)
                if not pending:
                    time.sleep(0.02)
        finally:
            ready_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp-dir", required=True, type=Path)
    parser.add_argument("--register-script", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        serve(args.work_dir, args.fp_dir, args.register_script)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
