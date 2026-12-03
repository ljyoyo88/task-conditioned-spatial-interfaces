"""Diagnostic-only release observation; no commands or termination decisions."""
from copy import deepcopy
import time

import numpy as np

from .io_utils import json_sha256
from .release_stop import RELEASE_STOP_RULE, ReleaseStopDetector, implementation_hashes
from .z_floor import GRIP_CHANGE_M


class ReleaseShadow:
    def __init__(self, calibration, fk, initial_error=None):
        self.detector = None
        self.error = initial_error
        self.first_event = None
        self.checks = 0
        self.max_compute_s = 0.0
        if initial_error:
            return
        try:
            if calibration.get("rule") != RELEASE_STOP_RULE or calibration.get("schema_version") != 1:
                raise ValueError("Unsupported release-shadow calibration")
            if json_sha256(calibration.get("fk")) != json_sha256(fk.metadata):
                raise ValueError("Release-shadow FK differs from calibration")
            if calibration.get("implementation_sha256") != implementation_hashes():
                raise ValueError("Release-shadow rule changed since calibration")
            if calibration.get("grip_change_m") != GRIP_CHANGE_M:
                raise ValueError("Release-shadow gripper threshold differs")
            zone = calibration["zone"]
            if zone.get("frame") != "robot_base" or zone.get("units") != "mm":
                raise ValueError("Release-shadow zone must be robot base XYZ in mm")
            # Intentionally accepts a NOT enable-eligible candidate. No result
            # from this observer is allowed into control or outcome selection.
            self.detector = ReleaseStopDetector(zone["lower_mm"], zone["upper_mm"], fk)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def observe(self, state, *, step, elapsed_s, monotonic_s, unix_s):
        if self.detector is None:
            return None
        started = time.perf_counter()
        try:
            event = self.detector.observe(np.array(state, dtype=np.float64, copy=True))
            event.update(mode="shadow", step=step, elapsed_s=elapsed_s,
                         monotonic_s=monotonic_s, unix_s=unix_s, state=np.asarray(state).tolist())
            if event["triggered"] and self.first_event is None:
                self.first_event = deepcopy(event)
            self.checks += 1
            return event
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.detector = None
            return {"mode": "shadow", "step": step, "elapsed_s": elapsed_s,
                    "monotonic_s": monotonic_s, "unix_s": unix_s,
                    "error": self.error, "shadow_disabled": True}
        finally:
            self.max_compute_s = max(self.max_compute_s, time.perf_counter() - started)
