"""CPU-side client for the sequential FP worker (file requests and responses)."""
import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

from .fp_worker import PROTOCOL, atomic_json, read_json


def fp_environment_argv(config, argv):
    if not config.get("fp_env_script"):
        return argv
    # Source the laboratory environment once per worker, with literal arguments.
    return ["/bin/bash", "-c",
            'source "$1" && shift && export CUDA_VISIBLE_DEVICES="$1" && shift && exec "$@"',
            "real-bc-fp", str(Path(config["fp_env_script"]).expanduser()),
            str(config.get("fp_gpu", "1")), *argv]


def absolute_registration_argv(argv):
    argv = list(argv)
    if len(argv) < 3 or not argv[1].endswith(".py"):
        raise ValueError("FP worker expects register_argv = [python, register_one.py, ...]")
    argv[1] = str(Path(argv[1]).expanduser().resolve())
    for flag in ("--fp_dir", "--rgb", "--depth", "--mask", "--intr", "--mesh", "--out"):
        if flag not in argv:
            raise ValueError(f"FP worker requires {flag} in register_argv")
        index = argv.index(flag) + 1
        argv[index] = str(Path(argv[index]).expanduser().resolve())
    return argv


class WorkerClient:
    def __init__(self, config, argv, log_path):
        self.process = self.log = self.temporary = None
        self.failed = None
        self.timeout = float(config.get("timeout_s", 600))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout_s must be finite and positive")
        argv = absolute_registration_argv(argv)
        self.script = argv[1]
        self.fp_dir = argv[argv.index("--fp_dir") + 1]
        self.external = bool(config.get("fp_worker_dir"))
        self.log_path = None
        try:
            if self.external:
                self.directory = Path(config["fp_worker_dir"]).expanduser().resolve()
                if not (self.directory / "ready.json").is_file():
                    raise RuntimeError(f"FP worker is not ready at {self.directory}; start fp_worker.py first")
            else:
                self.temporary = tempfile.TemporaryDirectory(prefix="real-bc-fp-")
                self.directory = Path(self.temporary.name)
                self.log_path = Path(log_path).resolve().with_suffix(".worker.log")
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                self.log = self.log_path.open("w")
                command = [argv[0], "-u", str(Path(__file__).with_name("fp_worker.py").resolve()),
                           "--fp-dir", self.fp_dir, "--register-script", self.script,
                           "--work-dir", str(self.directory)]
                self.process = subprocess.Popen(fp_environment_argv(config, command),
                                                stdout=self.log, stderr=subprocess.STDOUT,
                                                stdin=subprocess.DEVNULL)
            self.ready = self._wait(self.directory / "ready.json", starting=True)
            expected = hashlib.sha256(Path(self.script).read_bytes()).hexdigest()
            if (self.ready.get("protocol") != PROTOCOL or self.ready.get("source_sha256") != expected
                    or self.ready.get("fp_dir") != self.fp_dir):
                raise RuntimeError("FP worker protocol, register_one.py hash, or fp_dir differs from client")
            self._check_alive()
        except BaseException:
            self.close()
            raise

    def _check_alive(self):
        if self.process is not None and self.process.poll() is not None:
            raise RuntimeError(f"FP worker exited ({self.process.returncode}); see {self.log_path}")
        if self.external:
            try:
                os.kill(int(self.ready["pid"]), 0)
            except (ProcessLookupError, KeyError, ValueError) as exc:
                raise RuntimeError("FP worker is no longer running") from exc
        current = read_json(self.directory / "ready.json")
        if current.get("session") != self.ready.get("session"):
            raise RuntimeError("FP worker restarted; refusing a stale session")

    def _wait(self, path, *, starting=False):
        deadline = time.monotonic() + self.timeout
        while not path.is_file():
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(f"FP worker exited ({self.process.returncode}); see {self.log_path}")
            if not starting:
                self._check_alive()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"FP worker timed out waiting for {path}; see {self.log_path or self.directory}")
            time.sleep(0.02)
        return read_json(path)

    def register(self, argv, log_path):
        if self.failed is not None:
            raise RuntimeError(f"FP worker session failed earlier; restart/reconnect before reuse: {self.failed}")
        argv = absolute_registration_argv(argv)
        if argv[1] != self.script or argv[argv.index("--fp_dir") + 1] != self.fp_dir:
            raise ValueError("Cannot change the FP installation/script during a worker session")
        self._check_alive()
        request_id = f"{time.time_ns():020d}-{uuid.uuid4().hex}"
        request_path = self.directory / "requests" / (request_id + ".json")
        response_path = self.directory / "responses" / (request_id + ".json")
        session = self.ready["session"]
        atomic_json(request_path, {"id": request_id, "session": session, "argv": argv[2:],
                                   "log_path": str(Path(log_path).resolve()),
                                   "expires_at": time.time() + self.timeout})
        try:
            response = self._wait(response_path)
            if response.get("session") != session or response.get("id") != request_id:
                raise RuntimeError("FP worker response does not match this request/session")
            if not response.get("ok"):
                raise ValueError(f"FP registration failed: {response.get('error')}; see {log_path}")
            return {"registration_backend": "worker", "registration_worker_session": session,
                    "registration_worker_dir": str(self.directory),
                    "registration_worker_log": str(self.log_path) if self.log_path else None,
                    "registration_worker": response["result"]}
        except (TimeoutError, RuntimeError, OSError) as exc:
            self.failed = str(exc)
            # A timed-out owned worker must not keep writing after the caller
            # marks the frame failed. External service ownership stays external.
            if not self.external:
                self.close()
            raise
        finally:
            # Removing a queued request prevents it from starting after timeout.
            # An in-flight external request may finish later; do NOT concurrently
            # retry that request via subprocess (could overwrite the same files).
            request_path.unlink(missing_ok=True)
            response_path.unlink(missing_ok=True)

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            self.process = None
        if self.log is not None:
            self.log.close()
            self.log = None
        if self.temporary is not None:
            self.temporary.cleanup()
            self.temporary = None
