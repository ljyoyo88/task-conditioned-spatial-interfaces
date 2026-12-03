"""One Piper trial. Default is a mock-robot dry run; --go enables live adapters."""
import argparse
import json
import math
from pathlib import Path
import select
import sys
import time

import numpy as np
import torch

from .dataset import qc_reasons
from .config import DEFAULT_OBSTACLE_BUMP_THRESHOLD_M
from .features import finite_array
from .io_utils import file_sha256, read_json, write_json
from .lab_interfaces import CAMERA_SERIAL, CommandBackend, load_live_robot
from .perception_prep import PerceptionProcessor, assemble_perception, review_overlays
from .perception_gate import (PerceptionFailed, acquire_qualified_scene, assess as assess_perception,
                              bind_reference)
from .policy import Policy
from .release_stop import verified_detector
from .release_shadow import ReleaseShadow
from .target_symmetry import TARGET_SYMMETRIES
from .temporal_ensemble import DEFAULT_ENSEMBLE_M, TemporalEnsembler, nonnegative_ensemble_m
from .fresh_head import FRESH_HEAD_ALPHA, fresh_head_request
from .trial_metrics import annotate_trial, initial_metrics, initialization_failure_metrics
from .z_floor import (DEFAULT_FLOOR_MARGIN_MM, MAX_GRIPPER_STEP_M, MAX_JOINT_STEP_RAD,
                     ZFloorGuard, ZFloorViolation, load_piper_fk, nonnegative_floor_margin)

OUTCOMES = ("success", "miss_grasp", "drop", "hit_obstacle", "wrong_place", "timeout", "aborted",
            "initialization_failed", "perception_failed")
DEFAULT_ABORT_RAD = 0.25


def positive_abort_rad(value):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("abort_rad must be finite and positive")
    return value


class MockRobot:
    def __init__(self, state):
        self.state = finite_array(state, (7,), "mock state").copy()
        self.sent = []
        self.connected = False

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def send_action(self, command):
        self.state = np.asarray(command, dtype=np.float64).copy()
        self.sent.append(self.state.copy())


class MockSafety:
    @staticmethod
    def read_state(robot):
        return robot.state.copy()

    @staticmethod
    def state_is_sane(state):
        return np.asarray(state).shape == (7,) and np.isfinite(state).all()

    @staticmethod
    def ramp_follower_to(robot, state, *, fps=30):
        robot.send_action(torch.tensor(state))
        return True

    @staticmethod
    def shutdown(robot):
        robot.disconnect()

    @staticmethod
    def neutralize_del(robot):
        robot.is_connected = False


class EnterAbort:
    """Empty Enter/other input aborts; f + Enter requests normal manual finish."""
    def __call__(self):
        if not sys.stdin.isatty():
            return False
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if not ready:
            return False
        line = sys.stdin.readline()
        return "finish" if line.strip().lower() == "f" else bool(line)


def limit_command(requested, previous, abort_rad=DEFAULT_ABORT_RAD):
    """Apply safeguards to the requested command AFTER temporal ensembling."""
    abort_rad = positive_abort_rad(abort_rad)
    requested = finite_array(requested, (7,), "pre-clamp command")
    previous = finite_array(previous, (7,), "previous command")
    if np.any(np.abs(requested[:6] - previous[:6]) > abort_rad):
        raise ValueError(f"pre_clamp_joint_jump_over_{abort_rad:g}_rad")
    limits = np.array([MAX_JOINT_STEP_RAD] * 6 + [MAX_GRIPPER_STEP_M])
    return previous + np.clip(requested - previous, -limits, limits)


def run_trial(policy, robot, safety, perception, trial_dir, metadata, *, go=False,
              steps=None, abort=None, outcome=None, clock=time.monotonic, sleep=time.sleep,
              emit=print, state_wait_s=10.0, abort_rad=DEFAULT_ABORT_RAD,
              temporal_ensemble=True, ensemble_m=DEFAULT_ENSEMBLE_M,
              fresh_head_smoothing=False,
              z_floor=True, floor_margin_mm=DEFAULT_FLOOR_MARGIN_MM, fk=None, grasp_z_floor=False,
              release_stop=False, release_stop_calibration=None, release_shadow=False):
    """Inject robot/safety/clock for tests; the live CLI alone authorizes construction.

    The caller has already confirmed the scene before go=True. Dry mode neither
    calls send_action nor ramp/shutdown helpers that could send hidden commands.
    """
    abort_rad = positive_abort_rad(abort_rad)
    ensemble_m = nonnegative_ensemble_m(ensemble_m)
    if fresh_head_smoothing and temporal_ensemble:
        raise ValueError("fresh_head_smoothing requires temporal_ensemble=False")
    predict_every_step = temporal_ensemble or fresh_head_smoothing
    floor_margin_mm = nonnegative_floor_margin(floor_margin_mm)
    if grasp_z_floor and not z_floor:
        raise ValueError("grasp_z_floor requires z_floor")
    if release_stop and release_shadow:
        raise ValueError("release_stop and release_shadow are mutually exclusive")
    floor_guard = ZFloorGuard.from_checkpoint(policy.checkpoint, fk, floor_margin_mm,
                                             grasp_floor_enabled=grasp_z_floor) if z_floor else None
    release_detector = None
    if release_stop:
        if release_stop_calibration is None:
            raise ValueError("release_stop requires validated release_stop_calibration")
        release_fk = floor_guard.fk if floor_guard else (fk if fk is not None else load_piper_fk())
        release_detector = verified_detector(release_stop_calibration, policy.checkpoint, release_fk)
    shadow = None
    if release_shadow:
        shadow_error = metadata.get("release_shadow_error")
        shadow_fk = floor_guard.fk if floor_guard else fk
        if shadow_fk is None and shadow_error is None:
            try:
                shadow_fk = load_piper_fk()
            except Exception as exc:
                shadow_error = f"{type(exc).__name__}: {exc}"
        shadow = ReleaseShadow(release_stop_calibration, shadow_fk, shadow_error)
    ensembler = TemporalEnsembler(policy.config.horizon, ensemble_m) if temporal_ensemble else None
    trial_dir = Path(trial_dir)
    trial_dir.mkdir(parents=True, exist_ok=True)
    if (trial_dir / "control.jsonl").exists():
        raise FileExistsError("Refusing to reuse an existing control log")
    hz = float(policy.control_hz)
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("Checkpoint must contain a positive measured control frequency")
    hard_limit = float(policy.checkpoint["time_limit_s"])
    if not np.isfinite(hard_limit) or hard_limit <= 0:
        raise ValueError("Invalid checkpoint trial time limit")
    if steps is None:
        steps = max(1, math.ceil(float(policy.checkpoint["longest_demo_s"]) * hz))
    if steps <= 0:
        raise ValueError("steps must be positive")
    condition = metadata["condition"]
    bump_threshold = getattr(policy.config, "obstacle_bump_threshold_m", DEFAULT_OBSTACLE_BUMP_THRESHOLD_M)
    if qc_reasons(perception, obstacle_bump_threshold_m=bump_threshold, vertices=getattr(policy, "vertices", None)):
        raise ValueError("Perception failed QC")
    policy.begin_episode(perception, condition)
    perception = getattr(policy, "scene_perception", None) or perception
    row = {**metadata, **initial_metrics(condition), "arm": policy.config.arm, "seed": policy.config.seed,
           "target_symmetry": getattr(policy, "target_symmetry", "none"),
           "target_symmetry_override": getattr(policy, "target_symmetry_override", False),
           "target_symmetry_audit": perception.get("target_symmetry"),
           "practice_only": getattr(policy, "practice_only", False),
           "release_stop": bool(release_stop), "release_stop_triggered": False,
           "release_stop_event": None,
           "release_stop_calibration": release_stop_calibration if release_stop or release_shadow else None,
           "release_shadow": bool(release_shadow), "release_shadow_checks": 0,
           "release_shadow_first_event": None, "release_shadow_error": shadow.error if shadow else None,
           "release_shadow_active": shadow.detector is not None if shadow else False,
           "release_shadow_max_compute_s": 0.0,
           "dry_run": not go, "control_hz": hz, "n_action_steps": policy.config.n_action_steps,
           "temporal_ensemble": bool(temporal_ensemble), "ensemble_m": ensemble_m,
           "fresh_head_smoothing": bool(fresh_head_smoothing),
           "smoothing_alpha": FRESH_HEAD_ALPHA if fresh_head_smoothing else None,
           "action_filter": "fresh_head_ema_0p5" if fresh_head_smoothing else ("temporal_ensemble" if temporal_ensemble else "chunk"),
           "horizon": policy.config.horizon,
           "prediction_interval_steps": 1 if predict_every_step else policy.config.n_action_steps,
           "z_floor": bool(z_floor), "floor_margin_mm": floor_margin_mm, "grasp_z_floor": bool(grasp_z_floor),
           "grasp_floor_diagnostic_triggers": 0,
           "min_flange_z_mm": floor_guard.minimum_mm if floor_guard else None,
           "global_z_floor_mm": floor_guard.global_floor_mm if floor_guard else None,
           "z_floor_fk": floor_guard.fk.metadata if floor_guard else None,
           "z_floor_triggers": 0, "z_floor_checks": 0, "z_floor_failures": 0,
           "poses": {key: value for key, value in perception.items() if key.startswith("T_")},
           "target_local_center_m": perception.get("target_local_center_m", [0, 0, 0]),
           "obstacle_bump_threshold_m": bump_threshold, "abort_rad": abort_rad,
           "started_at_unix_s": time.time(), "status": "running", "outcome": None,
           "commands": 0, "stop_reason": None}
    write_json(trial_dir / "trial.json", row)
    abort = abort or (lambda: False)
    forced_outcome = None
    connected_attempted = False
    with (trial_dir / "control.jsonl").open("x") as log:
        def record(value):
            log.write(json.dumps({"monotonic_s": clock(), "unix_s": time.time(), **value}, allow_nan=False) + "\n")
            log.flush()

        try:
            connected_attempted = True
            robot.connect()
            wait_start, consecutive = clock(), 0
            state = None
            while consecutive < 5:
                if abort():
                    raise InterruptedError("operator_abort_during_state_wait")
                if clock() - wait_start >= state_wait_s:
                    raise TimeoutError("state_never_sane_for_five_reads")
                candidate = safety.read_state(robot)
                sane = bool(safety.state_is_sane(candidate))
                if sane:
                    state = finite_array(candidate, (7,), "measured state")
                    if floor_guard:
                        floor_guard.observe(state)
                    consecutive += 1
                else:
                    consecutive = 0
                record({"phase": "state_wait", "sane": sane, "consecutive": consecutive,
                        "state": state.tolist() if sane else None})
                sleep(min(0.1, 1 / hz))
            start_pose = finite_array(policy.checkpoint["common_start_state"], (7,), "common start pose")
            if go:
                if not safety.state_is_sane(start_pose):
                    raise ValueError("common_start_pose_is_unsafe")
                parked = safety.ramp_follower_to(robot, start_pose, fps=hz)
                record({"phase": "start_ramp", "reached": bool(parked), "fps": hz})
                if not parked:
                    raise RuntimeError("start_ramp_failed_or_timed_out")
                if abort():
                    raise InterruptedError("operator_abort_after_start_ramp")
                previous = start_pose.copy()
            else:
                emit("DRY RUN: would ramp to " + json.dumps(start_pose.tolist()))
                previous = state.copy()
            started = deadline = clock()
            if go:
                emit("Running: f + Enter = finish and label outcome after shutdown; Enter or Ctrl-C = abort.")
            for index in range(steps):
                request = abort()
                if request:
                    if request == "finish" and clock() - started < hard_limit:
                        row["stop_reason"] = "operator_finished"
                    elif request == "finish":
                        forced_outcome, row["stop_reason"] = "timeout", "hard_time_limit"
                    else:
                        forced_outcome, row["stop_reason"] = "aborted", "operator_abort"
                    record({"phase": "operator_stop", "step": index, "reason": row["stop_reason"],
                            "elapsed_s": clock() - started, "commands": row["commands"]})
                    break
                sleep(max(0.0, min(deadline - clock(), hard_limit - (clock() - started))))
                if clock() - started >= hard_limit:
                    forced_outcome, row["stop_reason"] = "timeout", "hard_time_limit"
                    break
                state = finite_array(safety.read_state(robot), (7,), "measured state")
                if not safety.state_is_sane(state):
                    raise ValueError("state_became_unsafe")
                if floor_guard:
                    floor_guard.observe(state)
                # Capture observation timing, not the later diagnostic compute time.
                shadow_timing = {"step": index, "elapsed_s": clock() - started,
                                 "monotonic_s": clock(), "unix_s": time.time()} if shadow else None
                if release_detector:
                    release_event = release_detector.observe(state)
                    release_event.update(step=index, elapsed_s=clock() - started,
                                         monotonic_s=clock(), unix_s=time.time(), state=state.tolist())
                    record({"phase": "release_stop", **release_event})
                    if release_event["triggered"]:
                        row.update(release_stop_triggered=True, release_stop_event=release_event,
                                   stop_reason=release_event["reason"])
                        # No next prediction/command. Normal shutdown followed by
                        # outcome entry; the geometric event does not imply success.
                        break
                if predict_every_step:
                    chunk = np.asarray(policy.predict_chunk(state), dtype=np.float64)
                    raw = chunk[0] if chunk.ndim == 2 and len(chunk) else np.array([])
                else:
                    chunk = None
                    raw = np.asarray(policy.act(state), dtype=np.float64)
                prediction = {"phase": "prediction", "step": index, "state": state.tolist(),
                              "raw_command": np.where(np.isfinite(raw), raw, None).tolist(),
                              "raw_chunk": np.where(np.isfinite(chunk), chunk, None).tolist() if predict_every_step else None,
                              "raw_finite": bool(np.isfinite(chunk if predict_every_step else raw).all()),
                              "ensemble_command": None, "previous_command": previous.tolist(),
                              "action_filter": row["action_filter"], "smoothed_command": None, "requested_command": None,
                              "ensemble_source_steps": [], "ensemble_weights": []}
                try:
                    if ensembler:
                        requested, details = ensembler.update(chunk)
                        prediction.update(details)
                    elif fresh_head_smoothing:
                        requested = fresh_head_request(chunk, previous, abort_rad)
                        prediction["smoothed_command"] = requested.tolist()
                    else:
                        requested = finite_array(raw, (7,), "policy command")
                    prediction["requested_command"] = requested.tolist()
                    prediction["ensemble_command"] = None if fresh_head_smoothing else requested.tolist()
                finally:
                    # Preserve malformed/nonfinite raw predictions as JSON nulls
                    # even when aggregation fails before any command is sent.
                    record(prediction)
                command = limit_command(requested, previous, abort_rad)
                floor_diagnostic = {"enabled": False, "floor_mm": None, "z_mm": None,
                                    "triggered": False, "correction_rad": [0.0] * 6, "valid": True}
                if floor_guard:
                    try:
                        command, floor_diagnostic = floor_guard.project(command, previous)
                    except ZFloorViolation as exc:
                        floor_diagnostic = exc.diagnostics
                        raise
                    finally:
                        row["z_floor_checks"] += 1
                        row["z_floor_triggers"] += int(floor_diagnostic["triggered"])
                        row["z_floor_failures"] += int(not floor_diagnostic["valid"])
                        row["grasp_floor_diagnostic_triggers"] += int(floor_diagnostic["grasp_floor_diagnostic_triggered"])
                        record({"phase": "z_floor", "step": index, **floor_diagnostic})
                # Inference may be slow; recheck deadline and Enter before any send.
                if clock() - started >= hard_limit:
                    forced_outcome, row["stop_reason"] = "timeout", "hard_time_limit_after_prediction"
                    break
                request = abort()
                if request:
                    if request == "finish":
                        row["stop_reason"] = "operator_finished"
                    else:
                        forced_outcome, row["stop_reason"] = "aborted", "operator_abort_before_send"
                    record({"phase": "operator_stop", "step": index, "reason": row["stop_reason"],
                            "elapsed_s": clock() - started, "commands": row["commands"]})
                    break
                if go:
                    robot.send_action(torch.tensor(command, dtype=torch.float32))
                else:
                    emit("DRY RUN command: " + json.dumps(command.tolist()))
                record({"phase": "control", "step": index, "state": state.tolist(),
                        "raw_command": raw.tolist(), "ensemble_command": None if fresh_head_smoothing else requested.tolist(),
                        "requested_command": requested.tolist(),
                        "smoothed_command": requested.tolist() if fresh_head_smoothing else None,
                        "action_filter": row["action_filter"],
                        "previous_command": previous.tolist(), "command": command.tolist(), "sent": bool(go),
                        "z_floor": floor_diagnostic,
                        "elapsed_s": clock() - started})
                row["commands"] += 1
                previous = command
                if shadow:
                    # Observe only AFTER this step's command has been sent and
                    # logged. No shadow return value affects prediction, command,
                    # limits, stop_reason, outcome or the manual abort checks.
                    shadow_event = shadow.observe(state, **shadow_timing)
                    if shadow_event is not None:
                        record({"phase": "release_shadow", **shadow_event})
                    row.update(release_shadow_checks=shadow.checks,
                               release_shadow_first_event=shadow.first_event,
                               release_shadow_error=shadow.error,
                               release_shadow_active=shadow.detector is not None,
                               release_shadow_max_compute_s=shadow.max_compute_s)
                # Fixed-rate observation deadlines include inference time. Skip
                # missed deadlines instead of emitting a burst of catch-up commands.
                deadline += 1 / hz
                if deadline < clock():
                    deadline += (math.floor((clock() - deadline) * hz) + 1) / hz
            else:
                row["stop_reason"] = "demo_duration_completed"
            row["control_elapsed_s"] = clock() - started
        except (Exception, KeyboardInterrupt) as exc:
            forced_outcome = "aborted"
            row["stop_reason"] = f"{type(exc).__name__}: {exc}"
            record({"phase": "abort", "reason": row["stop_reason"]})
        finally:
            if connected_attempted:
                try:
                    if go:
                        logged_shutdown = getattr(safety, "shutdown_with_log", None)
                        if logged_shutdown is not None:
                            try:
                                logged_shutdown(robot, record=record, clock=clock,
                                                sleep=sleep, fps=hz, emit=emit)
                            finally:
                                row["exit_shutdown"] = safety.exit_report
                        else:
                            safety.shutdown(robot)
                    else:
                        robot.disconnect()
                except (Exception, KeyboardInterrupt) as exc:
                    forced_outcome = "aborted"
                    row["shutdown_error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    if go:
                        # Even shutdown/confirmation/disable failure must not
                        # let LeRobot's __del__ issue a disconnect motion later.
                        try:
                            safety.neutralize_del(robot)
                        except Exception as exc:
                            forced_outcome = "aborted"
                            row["neutralize_error"] = f"{type(exc).__name__}: {exc}"
            row["status"] = "awaiting_outcome" if forced_outcome is None else "complete"
            row["outcome"] = forced_outcome
            write_json(trial_dir / "trial.json", row)
    if forced_outcome is None:
        selected = outcome() if callable(outcome) else outcome
        if selected is None:
            selected = "aborted"
        if selected not in OUTCOMES:
            raise ValueError(f"Unknown outcome: {selected}")
        row["outcome"] = selected
    row["status"] = "complete"
    write_json(trial_dir / "trial.json", row)
    return row


def initialize_scene(policy, backend, processor, boxes, target_mesh, obstacle_mesh, output, condition, prompt=input):
    """Capture processes exit (closing camera) before any SAM/FP subprocess starts."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frames = [("target", "Keep the carton at this trial's placement; remove the obstacle for target capture, then press Enter: ", boxes["target"], target_mesh)]
    if condition != "none":
        frames.append(("obs_first", "Place the obstacle, then press Enter: ", boxes[f"obstacle_{condition}"], obstacle_mesh))
    records = {}
    bump_threshold = getattr(getattr(policy, "config", None), "obstacle_bump_threshold_m",
                             DEFAULT_OBSTACLE_BUMP_THRESHOLD_M)
    for name, message, box, mesh in frames:
        prompt(message)
        rgb, depth, info = output / f"{name}_rgb.png", output / f"{name}_depth.png", output / f"{name}_camera_info.json"
        backend.capture(rgb, depth, info)
        records[name] = processor.process_frame(name, rgb, depth, info, box, mesh, output / "perception")
    result = assemble_perception(records, condition, policy.vertices, require_last=False,
                                 obstacle_bump_threshold_m=bump_threshold)
    write_json(output / "perception.json", result)
    return result


def prompt_outcome():
    while True:
        answer = input("Outcome [" + ", ".join(OUTCOMES) + "]: ").strip()
        if answer in OUTCOMES:
            return answer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--target-symmetry", choices=TARGET_SYMMETRIES,
                        help="default: checkpoint contract; changing it is practice-only (v2: use d2_camera_v1)")
    parser.add_argument("--out", type=Path, required=True, help="eval/<run_id>/trial_XXX (new directory)")
    parser.add_argument("--condition", choices=("none", "low", "high"), required=True)
    parser.add_argument("--placement", required=True)
    parser.add_argument("--pair-id", default="0")
    parser.add_argument("--go", action="store_true")
    parser.add_argument("--perception", type=Path, help="precomputed initial scene, dry run only")
    parser.add_argument("--perception-gate", type=Path,
                        help="training-bound gate reference; required for live runs (defaults to frozen root/perception_gate_reference.json)")
    parser.add_argument("--replacement-for", type=Path, help="original trial.json for an authorized perception replacement; never overwritten")
    parser.add_argument("--interfaces", type=Path)
    parser.add_argument("--fp-mode", choices=("worker", "subprocess"), help="override the interface FP backend")
    parser.add_argument("--fp-worker-dir", type=Path, help="connect to an already running FP worker across trials")
    parser.add_argument("--boxes", type=Path)
    parser.add_argument("--placement-boxes-sha256", help="predeclared calibration SHA; required with placement-boxes")
    parser.add_argument("--placement-boxes", type=Path, help="predeclared shared S/SG target boxes; fallback after default rejection")
    parser.add_argument("--target-mesh", type=Path)
    parser.add_argument("--obstacle-mesh", type=Path)
    parser.add_argument("--steps", type=int, help="optional dry-run command count")
    parser.add_argument("--outcome", choices=OUTCOMES, help="dry-run label; live labels are entered after shutdown")
    parser.add_argument("--notes", default="")
    parser.add_argument("--abort-rad", type=positive_abort_rad, default=DEFAULT_ABORT_RAD,
                        help="abort when the post-ensemble joint target differs from the previous command by more than this (default .25)")
    parser.add_argument("--temporal-ensemble", action=argparse.BooleanOptionalAction, default=True,
                        help="predict a full chunk every step and combine overlapping predictions (default on)")
    parser.add_argument("--fresh-head-smoothing", action="store_true",
                        help="predict every step, use head0 + 0.5 previous final command; requires --no-temporal-ensemble")
    parser.add_argument("--ensemble-m", type=nonnegative_ensemble_m, default=DEFAULT_ENSEMBLE_M,
                        help="exp(-m*i) decay, i=0 is the oldest covering prediction (default .1)")
    parser.add_argument("--z-floor", action=argparse.BooleanOptionalAction, default=True,
                        help="protect flange height with calibrated FK floor (default on)")
    parser.add_argument("--floor-margin-mm", type=nonnegative_floor_margin, default=DEFAULT_FLOOR_MARGIN_MM,
                        help="margin below training minimum and grasp height in mm (default 5)")
    parser.add_argument("--grasp-z-floor", action=argparse.BooleanOptionalAction, default=False,
                        help="enforce the original grasp latch bound (default off; latch is logged for diagnostics)")
    parser.add_argument("--release-stop", action=argparse.BooleanOptionalAction, default=False,
                        help="stop on a validated gripper release in the base-frame placement zone (default off)")
    parser.add_argument("--release-shadow", action=argparse.BooleanOptionalAction, default=False,
                        help="log release-rule observations only; never stop or change commands (default off)")
    parser.add_argument("--release-stop-calibration", type=Path,
                        help="required for release-stop or release-shadow; shadow accepts an unvalidated candidate")
    args = parser.parse_args(argv)
    if args.fresh_head_smoothing and args.temporal_ensemble:
        parser.error("--fresh-head-smoothing requires --no-temporal-ensemble")
    if args.grasp_z_floor and not args.z_floor:
        parser.error("--grasp-z-floor requires --z-floor")
    if args.release_stop and args.release_shadow:
        parser.error("--release-stop and --release-shadow are mutually exclusive")
    if (args.release_stop or args.release_shadow) and args.release_stop_calibration is None:
        parser.error("--release-stop/--release-shadow requires --release-stop-calibration (stop requires a passed audit)")
    if args.go and (args.perception or args.steps is not None or args.outcome):
        parser.error("Live runs use fresh scene initialization and operator outcome; omit perception/steps/outcome")
    if args.go and any(x is None for x in (args.interfaces, args.boxes, args.target_mesh, args.obstacle_mesh)):
        parser.error("--go requires interfaces, boxes, target-mesh and obstacle-mesh")
    if not args.go and args.perception is None:
        parser.error("Dry run requires --perception; no camera is opened")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    policy = (Policy(args.checkpoint) if args.target_symmetry is None else
              Policy(args.checkpoint, target_symmetry=args.target_symmetry))
    if args.go and args.perception_gate is None:
        args.perception_gate = Path(__file__).resolve().parents[1] / "perception_gate_reference.json"
    args.out.mkdir(parents=True, exist_ok=False)
    metadata = {"condition": args.condition, "placement": args.placement, "pair_id": args.pair_id,
                "run_id": args.out.parent.name, "trial_id": args.out.name, "notes": args.notes,
                "checkpoint": str(args.checkpoint.resolve()), "camera_serial": CAMERA_SERIAL,
                "target_symmetry": getattr(policy, "target_symmetry", "none"),
                "trained_target_symmetry": getattr(policy.config, "target_symmetry", "none"),
                "target_symmetry_override": getattr(policy, "target_symmetry_override", False),
                "practice_only": getattr(policy, "practice_only", False),
                "release_stop": args.release_stop, "release_stop_triggered": False,
                "release_stop_event": None,
                "release_shadow": args.release_shadow, "release_shadow_first_event": None,
                "release_shadow_error": None,
                "release_stop_calibration_path": str(args.release_stop_calibration) if args.release_stop_calibration else None,
                "abort_rad": args.abort_rad, "temporal_ensemble": args.temporal_ensemble,
                "fresh_head_smoothing": args.fresh_head_smoothing,
                "smoothing_alpha": FRESH_HEAD_ALPHA if args.fresh_head_smoothing else None,
                "action_filter": "fresh_head_ema_0p5" if args.fresh_head_smoothing else ("temporal_ensemble" if args.temporal_ensemble else "chunk"),
                "ensemble_m": args.ensemble_m, "horizon": policy.config.horizon,
                "prediction_interval_steps": 1 if args.temporal_ensemble or args.fresh_head_smoothing else policy.config.n_action_steps,
                "z_floor": args.z_floor, "floor_margin_mm": args.floor_margin_mm, "grasp_z_floor": args.grasp_z_floor,
                "grasp_floor_diagnostic_triggers": 0,
                "z_floor_triggers": 0, "z_floor_checks": 0, "z_floor_failures": 0,
                "perception_gate_reference": str(args.perception_gate) if args.perception_gate else None,
                "perception_attempts_count": 0, "perception_retry_count": 0,
                **initial_metrics(args.condition)}
    write_json(args.out / "trial.json", {**metadata, "dry_run": not args.go, "arm": policy.config.arm,
                                         "seed": policy.config.seed, "status": "initializing", "outcome": None})
    try:
        if args.replacement_for:
            source = read_json(args.replacement_for)
            if (source.get("arm") != policy.config.arm or source.get("condition") != args.condition
                    or str(source.get("placement")) != str(args.placement)
                    or str(source.get("pair_id")) != str(args.pair_id)):
                raise ValueError("Replacement must preserve original arm, condition, placement and pair")
            metadata["replacement_for"] = {"trial_path": str(args.replacement_for.resolve()),
                                           "trial_sha256": file_sha256(args.replacement_for),
                                           "original_trial_id": source["trial_id"],
                                           "original_run_id": source["run_id"]}
        # Validate calibration and instantiate only the mathematical FK class
        # before camera initialization or construction of a live robot.
        floor_guard = ZFloorGuard.from_checkpoint(policy.checkpoint, margin_mm=args.floor_margin_mm,
                                                 grasp_floor_enabled=args.grasp_z_floor) if args.z_floor else None
        release_calibration = None
        release_fk = floor_guard.fk if floor_guard else None
        if args.release_stop:
            release_calibration = read_json(args.release_stop_calibration)
            release_fk = release_fk if release_fk is not None else load_piper_fk()
            verified_detector(release_calibration, policy.checkpoint, release_fk)
            metadata["release_stop_calibration_sha256"] = file_sha256(args.release_stop_calibration)
        elif args.release_shadow:
            try:
                release_calibration = read_json(args.release_stop_calibration)
                metadata["release_stop_calibration_sha256"] = file_sha256(args.release_stop_calibration)
            except Exception as exc:
                # Diagnostics must not prevent an otherwise valid manual trial.
                metadata["release_shadow_error"] = f"{type(exc).__name__}: {exc}"
        gate_reference = (bind_reference(args.perception_gate, args.checkpoint, policy.checkpoint)
                          if args.perception_gate else None)
        if gate_reference:
            metadata["perception_gate_reference_sha256"] = file_sha256(args.perception_gate)
        if args.go:
            config = read_json(args.interfaces)
            if args.fp_mode:
                config["fp_mode"] = args.fp_mode
            if args.fp_worker_dir:
                config["fp_worker_dir"] = str(args.fp_worker_dir)
            from .placement_boxes import load_placement_box, rerun_target
            if args.placement_boxes and (not args.placement_boxes_sha256 or file_sha256(args.placement_boxes) != args.placement_boxes_sha256):
                raise ValueError('placement-boxes requires matching predeclared --placement-boxes-sha256')
            tight = (load_placement_box(args.placement_boxes, args.placement, args.boxes)
                     if args.placement_boxes else None)
            if tight:
                metadata.update(placement_boxes_path=str(args.placement_boxes.resolve()),
                                placement_boxes_sha256=file_sha256(args.placement_boxes),
                                placement_box_calibration=tight)
            with CommandBackend(config) as backend:
                processor = PerceptionProcessor(backend)
                fallback = {'source': None}
                def acquire(directory):
                    if fallback['source'] is not None:
                        return rerun_target(fallback['source'], processor, tight, directory, args.condition,
                                            policy.vertices, policy.config.obstacle_bump_threshold_m)
                    value = initialize_scene(policy, backend, processor, read_json(args.boxes),
                                             args.target_mesh, args.obstacle_mesh, directory, args.condition, prompt=input)
                    value['box_source'] = 'default'
                    if 'target' in value.get('frames', {}):
                        value['frames']['target']['box_source'] = 'default'
                    write_json(directory / 'perception.json', value)
                    return value
                def review(value, verdict):
                    print('Pose gate:', 'PASS' if verdict['passed'] else 'FAIL', '; '.join(verdict['reasons']))
                    for frame in value['frames'].values():
                        for kind, path in review_overlays(frame):
                            print(f"Review {value.get('box_source', 'default')} {kind}:", path)
                    return input('Accept SAM/FP overlays [y]; n rejects (default -> predeclared tight box): ').strip().lower() == 'y'
                def activate_fallback(value):
                    if tight is None or value.get('box_source') == 'placement_tight':
                        return False
                    fallback['source'] = value
                    return True
                perception, attempts = acquire_qualified_scene(acquire, gate_reference, args.out, args.condition,
                                                                review=review, activate_fallback=activate_fallback)
                metadata.update(perception_gate_passed=True, perception_attempts_count=len(attempts['attempts']),
                                perception_retry_count=attempts['retry_count'], box_source=perception.get('box_source', 'default'),
                                perception_accepted_attempt=attempts['accepted_attempt'],
                                box_source_history=[x.get('box_source', 'default') for x in attempts['attempts']])
            policy.begin_episode(perception, args.condition)
            perception = getattr(policy, "scene_perception", None) or perception
            write_json(args.out / "policy_perception.json", perception)
            print(json.dumps({key: value for key, value in perception.items() if key.startswith("T_")}, indent=2))
            print("Target symmetry:", getattr(policy, "target_symmetry", "none"),
                  "practice_only:", getattr(policy, "practice_only", False))
            if input("Confirm scene and allow motion [y]: ").strip().lower() != "y":
                raise InterruptedError("Scene not confirmed; robot was not constructed")
        else:
            perception = read_json(args.perception)
            if gate_reference:
                verdict = assess_perception(perception, args.condition, gate_reference)
                write_json(args.out / "perception_gate.json", verdict)
                metadata["perception_gate_passed"] = verdict["passed"]
                if not verdict["passed"]:
                    raise PerceptionFailed("dry_run_perception_failed: " + "; ".join(verdict["reasons"]))
        if qc_reasons(perception, obstacle_bump_threshold_m=policy.config.obstacle_bump_threshold_m,
                      vertices=policy.vertices):
            raise ValueError("Perception failed QC")
        policy.begin_episode(perception, args.condition)
        perception = getattr(policy, "scene_perception", None) or perception
        write_json(args.out / "policy_perception.json", perception)
        if args.go:
            robot, safety = load_live_robot(config)
        else:
            robot, safety = MockRobot(policy.checkpoint["common_start_state"]), MockSafety()
    except (Exception, KeyboardInterrupt) as exc:
        row = read_json(args.out / "trial.json")
        row.update(metadata)
        history_path = args.out / "perception_attempts.json"
        if history_path.exists():
            history = read_json(history_path)
            row.update(perception_attempts_count=len(history["attempts"]), perception_retry_count=history["retry_count"],
                       perception_gate_passed=history["passed"], perception_accepted_attempt=history["accepted_attempt"],
                       box_source=(history["attempts"][-1].get("box_source", "default") if history["attempts"] else None),
                       box_source_history=[x.get("box_source", "default") for x in history["attempts"]])
        row.update(status="complete", outcome="perception_failed" if isinstance(exc, PerceptionFailed) else "initialization_failed",
                   commands=0, error=str(exc), stop_reason=type(exc).__name__ + ": " + str(exc),
                   **initialization_failure_metrics(args.condition))
        write_json(args.out / "trial.json", row)
        if isinstance(exc, PerceptionFailed):
            print(json.dumps(row, ensure_ascii=False, indent=2))
            return row
        raise
    result = run_trial(policy, robot, safety, perception, args.out, metadata, go=args.go, steps=args.steps,
                       abort=EnterAbort(), outcome=prompt_outcome if args.go else (args.outcome or "aborted"),
                       abort_rad=args.abort_rad, temporal_ensemble=args.temporal_ensemble, ensemble_m=args.ensemble_m,
                       fresh_head_smoothing=args.fresh_head_smoothing,
                       z_floor=args.z_floor, floor_margin_mm=args.floor_margin_mm, grasp_z_floor=args.grasp_z_floor,
                       fk=release_fk, release_stop=args.release_stop,
                       release_stop_calibration=release_calibration, release_shadow=args.release_shadow)
    if args.go:
        # run_trial has already shut down/neutralized the robot. Ask even after
        # a forced abort/timeout so a completed crossing is not lost.
        result = annotate_trial(result, args.out / "trial.json")
        try:
            result["notes"] = input("Notes: ").strip()
        except (EOFError, KeyboardInterrupt) as exc:
            result["notes_error"] = type(exc).__name__
        write_json(args.out / "trial.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
