"""One aligned D435 snapshot using record_demo.open_d435; never start teleop.

Hardware is imported only by capture_once, after an explicit --capture CLI flag.
The deploy --go path invokes this helper in the robot environment.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "real_bc"

from .io_utils import write_json
from .lab_interfaces import CAMERA_SERIAL, load_script


class _TrackedRealSense:
    """Keep a handle even when the recorder's startup/warmup raises."""
    def __init__(self, rs):
        self.rs, self.pipelines = rs, []

    def __getattr__(self, name):
        return getattr(self.rs, name)

    def pipeline(self, *args, **kwargs):
        pipe = self.rs.pipeline(*args, **kwargs)
        self.pipelines.append(pipe)
        return pipe


def capture_once(record_demo_path, rgb_path, depth_path, camera_info_path, *, serial=CAMERA_SERIAL,
                 width=1280, height=720, fps=30):
    if serial != CAMERA_SERIAL:
        raise ValueError(f"Only D435 serial {CAMERA_SERIAL} is allowed")
    destinations = [Path(path) for path in (rgb_path, depth_path, camera_info_path)]
    if len(set(path.resolve() for path in destinations)) != 3 or any(path.exists() for path in destinations):
        raise FileExistsError("Snapshot requires three distinct, new output files")
    for path in destinations:
        path.parent.mkdir(parents=True, exist_ok=True)
    recorder = load_script(record_demo_path, "real_bc_record_demo")
    original_rs = recorder.rs
    tracker = _TrackedRealSense(original_rs)
    recorder.rs = tracker
    pipe = None
    try:
        pipe, align, info = recorder.open_d435(serial, width, height, fps)
        frames = align.process(pipe.wait_for_frames())
        color_frame, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise ValueError("Aligned RGB-D frame is incomplete")
        color = np.asanyarray(color_frame.get_data()).copy()
        depth = np.asanyarray(depth_frame.get_data()).copy()
        if (color.shape != (height, width, 3) or color.dtype != np.uint8
                or depth.shape != (height, width) or depth.dtype != np.uint16):
            raise ValueError("Expected BGR uint8 and aligned uint16 depth at the requested resolution")
        if (str(info.get("serial")) != serial or info.get("depth_aligned_to") != "color"
                or (info.get("width"), info.get("height")) != (width, height)):
            raise ValueError("Recorder camera info does not match the requested aligned camera")
    finally:
        recorder.rs = original_rs
        # A successful return must include a successful stop. On failure, still
        # try all allocated pipelines before propagating the error.
        stop_errors = []
        for opened in tracker.pipelines:
            try:
                opened.stop()
            except Exception as exc:
                stop_errors.append(exc)
        if pipe is not None and stop_errors:
            raise RuntimeError("Could not close D435 pipeline") from stop_errors[0]
    # Camera has closed before files are handed to SAM / FoundationPose.
    for path, array in zip(destinations[:2], (color, depth)):
        if not recorder.cv2.imwrite(str(path), array):
            raise OSError(f"Failed to save snapshot: {path}")
    write_json(destinations[2], info)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", help="Explicitly open the allowed camera")
    parser.add_argument("--record-demo", type=Path, required=True)
    parser.add_argument("--serial", default=CAMERA_SERIAL)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--intr", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.capture:
        parser.error("Camera capture requires --capture (normally invoked by deploy_bc --go)")
    capture_once(args.record_demo, args.rgb, args.depth, args.intr, serial=args.serial)
    print("Saved one aligned RGB-D frame; D435 closed")


if __name__ == "__main__":
    main()
