"""Explicit subprocess/callable bindings to the lab's existing scripts.

No lab module is imported until an operator starts a live deployment. Argument
vectors follow the supplied lab scripts, updated on 2026-10-30.
"""
import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

from .io_utils import read_json

# Site-specific settings. Set these environment variables for your own setup;
# the defaults are placeholders. The camera serial is an allow-list: capture
# fails unless the connected D435 reports exactly this serial.
PLACEHOLDER_LAB_DIR = "/path/to/lab"
PLACEHOLDER_ROBOT_PYTHON = "/path/to/envs/robot/bin/python"
PLACEHOLDER_SAM_PYTHON = "/path/to/envs/sam2/bin/python"
PLACEHOLDER_CAMERA_SERIAL = "<D435_SERIAL>"

LAB_DIR = os.environ.get("REAL_BC_LAB_DIR", PLACEHOLDER_LAB_DIR)
ROBOT_PYTHON = os.environ.get("REAL_BC_ROBOT_PYTHON", PLACEHOLDER_ROBOT_PYTHON)
SAM_PYTHON = os.environ.get("REAL_BC_SAM_PYTHON", PLACEHOLDER_SAM_PYTHON)
CAMERA_SERIAL = os.environ.get("REAL_BC_CAMERA_SERIAL", PLACEHOLDER_CAMERA_SERIAL)


def default_config(scripts_dir=None):
    """Lab defaults; writing this configuration never imports hardware modules."""
    scripts = str(scripts_dir or LAB_DIR).rstrip("/")
    return {
        "sam_argv": [SAM_PYTHON, f"{scripts}/sam2_mask.py",
                     "{rgb_path}", "--box", "{x0}", "{y0}", "{x1}", "{y1}",
                     "--out", "{mask_path}", "--device", "cuda:0", "--erode", "2"],
        "register_argv": ["python", f"{scripts}/register_one.py", "--fp_dir",
                          f"{scripts}/foundationpose_workspace/FoundationPose", "--rgb", "{rgb_path}",
                          "--depth", "{depth_path}", "--mask", "{mask_path}",
                          "--intr", "{camera_info_path}", "--mesh", "{mesh_path}",
                          "--out", "{output_prefix}", "--crop", "{crop}"],
        "register_output": "prefix_txt",
        "fp_mode": "worker", "fp_worker_dir": None, "fp_worker_fallback": True,
        "capture_argv": [ROBOT_PYTHON, "{package_dir}/capture_frame.py",
                         "--capture", "--record-demo", f"{scripts}/record_demo.py", "--serial", "{serial}",
                         "--rgb", "{rgb_path}", "--depth", "{depth_path}", "--intr", "{camera_info_path}"],
        "fp_env_script": f"{scripts}/fp_env.sh", "fp_gpu": "1",
        "piper_safety_path": f"{scripts}/piper_safety.py",
        "robot_factory": "lerobot.common.robot_devices.robots.utils:make_robot",
        "timeout_s": 600,
    }


def load_script(path, name):
    path = Path(path).expanduser().resolve()
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load lab script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


class CommandBackend:
    def __init__(self, config, runner=subprocess.run):
        self.config, self.runner = config, runner
        self.worker = None
        self.worker_start_error = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def format_argv(self, name, values):
        template = self.config.get(name)
        if not isinstance(template, list) or not template or not all(isinstance(x, str) for x in template):
            raise ValueError(f"Configure {name} using the actual lab script's arguments first")
        bindings = {"package_dir": str(Path(__file__).resolve().parent), **values}
        argv = [str(Path(part.format_map({key: str(value) for key, value in bindings.items()})).expanduser())
                if part.startswith("~/") else part.format_map({key: str(value) for key, value in bindings.items()})
                for part in template]
        if name == "register_argv":
            if "--crop" not in argv or argv[argv.index("--crop") + 1:argv.index("--crop") + 2] != ["320"]:
                raise ValueError("FoundationPose command must include --crop 320")
        return argv

    def execute(self, name, values, log_path):
        argv = self.format_argv(name, values)
        if name == "register_argv":
            from .fp_client import fp_environment_argv
            argv = fp_environment_argv(self.config, argv)
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as log:
            self.runner(argv, check=True, stdout=log, stderr=subprocess.STDOUT,
                        timeout=float(self.config.get("timeout_s", 600)))

    def mask(self, **values):
        self.execute("sam_argv", values, values["log_path"])
        if "mask_path" in values:
            mask = Path(values["mask_path"])
            overlay = mask.with_name(mask.stem + "_overlay.png")
            if overlay.is_file():
                return {"sam_overlay_path": str(overlay)}

    def register(self, **values):
        output_format = self.config.get("register_output", "npy")
        if output_format not in ("npy", "prefix_txt"):
            raise ValueError("register_output must be npy or prefix_txt")
        if output_format == "prefix_txt":
            values["output_prefix"] = Path(values["pose_path"]).with_suffix("").with_name(
                Path(values["pose_path"]).stem + "_registration")
        # Verified prefix_txt bindings automatically gain worker reuse, including
        # existing lab configs. Custom legacy npy commands remain subprocesses.
        mode = self.config.get("fp_mode", "worker" if output_format == "prefix_txt" else "subprocess")
        if mode not in ("worker", "subprocess"):
            raise ValueError("fp_mode must be worker or subprocess")
        diagnostics = {"registration_backend": "subprocess"}
        if mode == "worker":
            if output_format != "prefix_txt":
                raise ValueError("FP worker requires the register_one prefix_txt output contract")
            from .fp_client import WorkerClient
            argv = self.format_argv("register_argv", values)
            if self.worker is None and self.worker_start_error is None:
                try:
                    self.worker = WorkerClient(self.config, argv, values["log_path"])
                except Exception as exc:
                    if not self.config.get("fp_worker_fallback", True):
                        raise
                    self.worker_start_error = f"{type(exc).__name__}: {exc}"
                    warnings.warn("FP worker startup failed; using subprocess for this batch: "
                                  + self.worker_start_error, RuntimeWarning, stacklevel=2)
            if self.worker is not None:
                diagnostics = self.worker.register(argv, values["log_path"])
            else:
                diagnostics["registration_worker_start_error"] = self.worker_start_error
        if diagnostics["registration_backend"] == "subprocess":
            self.execute("register_argv", values, values["log_path"])
        if output_format == "prefix_txt":
            import numpy as np
            from .features import pose_matrix
            text_path = Path(str(values["output_prefix"]) + "_pose.txt")
            overlay = Path(str(values["output_prefix"]) + "_overlay.png")
            if not overlay.is_file():
                raise ValueError(f"FoundationPose did not produce its review overlay: {overlay}")
            pose = pose_matrix(np.loadtxt(text_path), "register_one output")
            np.save(values["pose_path"], pose)
            return {**diagnostics, "registration_pose_txt": str(text_path), "registration_overlay_path": str(overlay)}
        return diagnostics

    def capture(self, rgb_path, depth_path, camera_info_path):
        template = self.config.get("capture_argv")
        if not isinstance(template, list) or not any("{serial}" in part for part in template):
            raise ValueError("Configure capture_argv with the required {serial} binding")
        self.execute("capture_argv", {"serial": CAMERA_SERIAL, "rgb_path": rgb_path,
                                     "depth_path": depth_path, "camera_info_path": camera_info_path},
                     Path(rgb_path).with_suffix(".capture.log"))
        for path in (rgb_path, depth_path, camera_info_path):
            if not Path(path).is_file():
                raise ValueError(f"Capture did not produce {path}")
        info = read_json(camera_info_path)
        if str(info.get("serial")) != CAMERA_SERIAL:
            raise ValueError(f"Capture must confirm D435 serial {CAMERA_SERIAL} in camera_info.json")


def load_live_robot(config):
    """Called only after --go and confirmation; preserve the lab SDK/environment."""
    safety_path = Path(config.get("piper_safety_path", f"{LAB_DIR}/piper_safety.py")).expanduser()
    factory = config.get("robot_factory")
    if not safety_path.is_file() or not factory or ":" not in factory:
        raise ValueError("Provide piper_safety.py and a verified module:make_robot binding")
    safety = load_script(safety_path, "piper_safety")
    for name in ("read_state", "state_is_sane", "safe_pose", "ramp_follower_to", "shutdown",
                 "disconnect_follower_only", "neutralize_del"):
        if not callable(getattr(safety, name, None)):
            raise ValueError(f"piper_safety.py is missing {name}")
    module, name = factory.split(":", 1)
    make_robot = getattr(importlib.import_module(module), name)
    from .exit_safety import DeploymentSafety
    return make_robot("piper", inference_time=True, cameras={}), DeploymentSafety(safety)


def main():
    parser = argparse.ArgumentParser(description="Write verified lab bindings without touching hardware")
    parser.add_argument("--write-config", type=Path, required=True)
    parser.add_argument("--scripts-dir", default=LAB_DIR)
    args = parser.parse_args()
    with args.write_config.open("x") as stream:
        json.dump(default_config(args.scripts_dir), stream, indent=2)
        stream.write("\n")
    print(args.write_config)


if __name__ == "__main__":
    main()
