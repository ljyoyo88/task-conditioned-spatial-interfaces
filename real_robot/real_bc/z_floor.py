"""Flange-height calibration and command projection; never opens a CAN device."""
import importlib.metadata
import inspect
from pathlib import Path

import numpy as np

from .features import finite_array
from .io_utils import file_sha256, json_sha256

DEFAULT_FLOOR_MARGIN_MM = 5.0
GRIP_CHANGE_M = 0.01
MAX_JOINT_STEP_RAD = 0.05
MAX_GRIPPER_STEP_M = 0.005


def nonnegative_floor_margin(value):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError("floor_margin_mm must be finite and nonnegative")
    return value


class PiperFK:
    def __init__(self):
        try:
            from piper_sdk import C_PiperForwardKinematics
        except ImportError as exc:
            raise RuntimeError("z-floor requires piper_sdk.C_PiperForwardKinematics in this Python environment") from exc
        # Match the SDK default explicitly and persist the exact kinematic model.
        self.solver = C_PiperForwardKinematics(dh_is_offset=0x01)
        source = inspect.getfile(C_PiperForwardKinematics)
        try:
            sdk_version = importlib.metadata.version("piper_sdk")
        except importlib.metadata.PackageNotFoundError:
            sdk_version = "unpackaged"
        self.metadata = {"class": "piper_sdk.C_PiperForwardKinematics", "dh_is_offset": 1,
                         "sdk_version": sdk_version,
                         "source_sha256": file_sha256(source),
                         "dh": {name: list(getattr(self.solver, name)) for name in ("_a", "_alpha", "_theta", "_d")},
                         "input_units": "rad", "output_units": "mm", "link": -1}

    def position(self, q):
        q = finite_array(q, (6,), "FK joints")
        return finite_array(self.solver.CalFK(q.tolist())[-1][:3], (3,), "FK flange xyz mm")

    def z(self, q):
        return float(self.position(q)[2])


def load_piper_fk():
    return PiperFK()


def checked_z(fk, q):
    value = float(fk.z(finite_array(q, (6,), "FK joints")))
    if not np.isfinite(value):
        raise ValueError("FK flange z must be finite (mm)")
    return value


def calibrate_training_floor(episodes, fk):
    """All recorded follower states of accepted episodes, before edge trimming."""
    if not episodes:
        raise ValueError("No accepted training episodes for z-floor calibration")
    minimum, argmin, rows = float("inf"), None, []
    for ep in episodes:
        path = Path(ep.path) / "lowdim.npz"
        if file_sha256(path) != ep.source_hashes["lowdim.npz"]:
            raise ValueError(f"Training data changed before z-floor calibration: {path}")
        with np.load(path, allow_pickle=False) as archive:
            states = np.asarray(archive["state"], dtype=np.float64)
        if states.ndim != 2 or states.shape[1] != 7 or not len(states) or not np.isfinite(states).all():
            raise ValueError(f"Invalid recorded follower state for z-floor: {path}")
        z = np.array([checked_z(fk, q[:6]) for q in states])
        index = int(z.argmin())
        local_min = float(z[index])
        if local_min < minimum:
            minimum = local_min
            argmin = {"episode": str(ep.path), "frame_index": index, "joints_rad": states[index, :6].tolist()}
        rows.append({"episode": str(ep.path), "condition": ep.condition, "frames": len(states),
                     "min_flange_z_mm": local_min, "frame_index": index,
                     "lowdim_sha256": ep.source_hashes["lowdim.npz"]})
    return {"schema_version": 1, "min_flange_z_mm": minimum, "argmin": argmin,
            "scope": "all recorded follower state rows in accepted training episodes, before trimming",
            "frames": sum(row["frames"] for row in rows), "episodes": rows, "fk": fk.metadata}


class ZFloorViolation(ValueError):
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


class ZFloorGuard:
    def __init__(self, minimum_mm, fk, margin_mm=DEFAULT_FLOOR_MARGIN_MM, *, grasp_floor_enabled=False):
        if not np.isfinite(minimum_mm):
            raise ValueError("Checkpoint min_flange_z_mm must be finite")
        self.margin_mm = nonnegative_floor_margin(margin_mm)
        self.minimum_mm, self.fk = float(minimum_mm), fk
        self.global_floor_mm = self.minimum_mm - self.margin_mm
        # The original grasp latch blocked normal demonstrated approaches and
        # placements. Keep observing it for diagnostics; only the calibrated
        # global floor is enforced by default (pre-test operator decision).
        self.grasp_floor_enabled = bool(grasp_floor_enabled)
        self.z_grasp_mm = None
        self.max_open_m = self.min_closed_m = None
        self.measured_z_mm = None

    @classmethod
    def from_checkpoint(cls, checkpoint, fk=None, margin_mm=DEFAULT_FLOOR_MARGIN_MM, *, grasp_floor_enabled=False):
        calibration = checkpoint.get("z_floor_calibration")
        if not isinstance(calibration, dict) or "min_flange_z_mm" not in checkpoint:
            raise ValueError("Checkpoint lacks z-floor calibration; run real_bc.calibrate_z_floor on its training data "
                             "or explicitly use --no-z-floor")
        if checkpoint["min_flange_z_mm"] != calibration.get("min_flange_z_mm"):
            raise ValueError("Checkpoint z-floor minimum disagrees with its calibration")
        fk = load_piper_fk() if fk is None else fk
        if json_sha256(calibration.get("fk")) != json_sha256(fk.metadata):
            raise ValueError("FK model/version differs from checkpoint z-floor calibration; recalibrate with this SDK")
        return cls(checkpoint["min_flange_z_mm"], fk, margin_mm, grasp_floor_enabled=grasp_floor_enabled)

    @property
    def grasp_floor_mm(self):
        """Diagnostic candidate bound, including when its enforcement is off."""
        return self.z_grasp_mm - self.margin_mm if self.z_grasp_mm is not None else None

    @property
    def floor_mm(self):
        grasp_floor = self.grasp_floor_mm
        return max(self.global_floor_mm, grasp_floor) if self.grasp_floor_enabled and grasp_floor is not None else self.global_floor_mm

    def observe(self, state):
        state = finite_array(state, (7,), "z-floor measured state")
        self.measured_z_mm = checked_z(self.fk, state[:6])
        opening = float(state[6])
        if self.z_grasp_mm is None:
            self.max_open_m = opening if self.max_open_m is None else max(self.max_open_m, opening)
            if self.max_open_m - opening > GRIP_CHANGE_M + 1e-9:
                self.z_grasp_mm = self.measured_z_mm
                self.min_closed_m = opening
        else:
            self.min_closed_m = min(self.min_closed_m, opening)
            if opening - self.min_closed_m > GRIP_CHANGE_M + 1e-9:
                self.z_grasp_mm = self.min_closed_m = None
                self.max_open_m = opening

    def project(self, command, previous):
        """Project after the original clamp; re-clamp and verify before any send."""
        original = finite_array(command, (7,), "z-floor input command").copy()
        previous = finite_array(previous, (7,), "previous command")
        q = original.copy()
        floor = self.floor_mm
        diagnostic = {"enabled": True, "floor_mm": floor, "global_floor_mm": self.global_floor_mm,
                      "z_grasp_mm": self.z_grasp_mm, "measured_z_mm": self.measured_z_mm,
                      "grasp_floor_enabled": self.grasp_floor_enabled, "grasp_floor_mm": self.grasp_floor_mm,
                      "grasp_floor_diagnostic_triggered": False, "grasp_floor_diagnostic_deficit_mm": 0.0,
                      "z_before_mm": None, "z_mm": None, "triggered": False, "iterations": 0,
                      "correction_rad": [0.0] * 6, "projection_correction_rad": [0.0] * 6,
                      "rounding_correction_rad": [0.0] * 6,
                      "step_limit_reapplied": False, "valid": False, "input_command": original.tolist(),
                      "command": q.tolist()}
        try:
            z = checked_z(self.fk, q[:6])
            diagnostic.update(z_before_mm=z, z_mm=z, triggered=z < floor)
            grasp_gap = max(0.0, self.grasp_floor_mm - z) if self.grasp_floor_mm is not None else 0.0
            diagnostic.update(grasp_floor_diagnostic_triggered=grasp_gap > 0,
                              grasp_floor_diagnostic_deficit_mm=grasp_gap)
            for iteration in range(3):
                if z >= floor:
                    break
                g = np.empty(6)
                epsilon = 1e-4  # radians, central finite difference; g has units mm/rad
                for joint in range(6):
                    plus, minus = q[:6].copy(), q[:6].copy()
                    plus[joint] += epsilon
                    minus[joint] -= epsilon
                    g[joint] = (checked_z(self.fk, plus) - checked_z(self.fk, minus)) / (2 * epsilon)
                norm_squared = float(g @ g)
                if not np.isfinite(norm_squared) or norm_squared < 1e-12:
                    raise ValueError("z_floor_zero_or_invalid_gradient")
                projected = q[:6] + g * (floor - z) / norm_squared
                # Round outward along the ascent direction: a projection exactly
                # on the boundary can otherwise fall below it when send_action
                # converts joints to float32. At most one float32 ULP beyond the
                # nearest representation; this is numerical rounding, not a
                # second physical margin. The gripper is never rounded here.
                rounded = np.nextafter(projected.astype(np.float32),
                                       np.where(g > 0, np.float32(np.inf), np.float32(-np.inf)))
                q[:6] = np.where(g != 0, rounded.astype(np.float64), projected)
                diagnostic["rounding_correction_rad"] = (
                    np.asarray(diagnostic["rounding_correction_rad"]) + q[:6] - projected).tolist()
                diagnostic["iterations"] = iteration + 1
                z = checked_z(self.fk, q[:6])
            diagnostic["projection_correction_rad"] = (q[:6] - original[:6]).tolist()
            # A projection may exceed the existing per-step limits. Reapply them
            # and then re-evaluate height; never send a re-clamped command below floor.
            bounded = previous[:6] + np.clip(q[:6] - previous[:6], -MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD)
            diagnostic["step_limit_reapplied"] = bool(np.any(bounded != q[:6]))
            q[:6] = bounded
            z = checked_z(self.fk, q[:6])
            diagnostic.update(z_mm=z, correction_rad=(q[:6] - original[:6]).tolist(), command=q.tolist())
            if z < floor:
                raise ValueError("z_floor_not_reached_within_three_iterations_and_step_limits")
            if (np.any(np.abs(q[:6] - previous[:6]) > MAX_JOINT_STEP_RAD + 1e-12)
                    or abs(q[6] - previous[6]) > MAX_GRIPPER_STEP_M + 1e-12):
                raise ValueError("z_floor_final_command_exceeds_step_limit")
            # send_action receives float32. Check that rounding does not put the
            # actual requested joint values below the floor either.
            diagnostic["wire_z_mm"] = checked_z(self.fk, q[:6].astype(np.float32).astype(np.float64))
            if diagnostic["wire_z_mm"] < floor:
                raise ValueError("z_floor_float32_command_below_floor")
            diagnostic["valid"] = True
            return q, diagnostic
        except Exception as exc:
            diagnostic["error"] = f"{type(exc).__name__}: {exc}"
            raise ZFloorViolation(str(exc), diagnostic) from exc
