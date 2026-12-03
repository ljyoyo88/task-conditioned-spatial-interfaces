"""Deployment-only exit adapter; never edits the supplied laboratory helpers."""
import time

import numpy as np
import torch

from .features import finite_array

EXIT_RULE = "open_confirm_then_park_v1"
# Verified maximum follower opening in the 36 bound demonstrations: 70.0000003
# mm (float32). A 1 mm feedback tolerance accepts the observed ~69 mm opening.
EXIT_OPEN_M = 0.070
EXIT_TOLERANCE_M = 0.001
EXIT_GRIPPER_STEP_M = 0.003
EXIT_TIMEOUT_S = 10.0
EXIT_CONFIRM_READS = 3


class DeploymentSafety:
    """Forward all running-policy operations unchanged; replace exit handling."""

    def __init__(self, lab):
        self.lab = lab
        self.exit_report = None

    def __getattr__(self, name):
        return getattr(self.lab, name)

    def shutdown(self, robot):
        return self.shutdown_with_log(robot)

    def shutdown_with_log(self, robot, *, record=lambda row: None, clock=time.monotonic,
                          sleep=time.sleep, fps=30.0, emit=print):
        report = self.exit_report = {
            "rule": EXIT_RULE, "requested_opening_m": EXIT_OPEN_M,
            "tolerance_m": EXIT_TOLERANCE_M, "max_gripper_step_m": EXIT_GRIPPER_STEP_M,
            "timeout_s": EXIT_TIMEOUT_S, "required_consecutive_reads": EXIT_CONFIRM_READS,
            "open_confirmed": False, "park_started": False, "completed": False,
        }
        started = clock()
        original_target = None
        follower = None

        def read():
            state = finite_array(self.lab.read_state(robot), (7,), "exit measured state").copy()
            if not self.lab.state_is_sane(state):
                raise ValueError("exit_state_not_sane")
            return state

        try:
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("invalid_exit_fps")
            # Resolve the park pose before sending anything. safe_pose provides
            # rad/m even when the original stored target uses raw units.
            follower = robot.follower_arm
            original_target = follower.safe_disable_position
            park = np.asarray(self.lab.safe_pose(robot), dtype=float).copy()
            if park.shape != (7,) or not np.isfinite(park[:6]).all():
                raise ValueError("invalid_exit_park_pose")
            state = read()
            held_joints = state[:6].copy()
            target_opening = max(EXIT_OPEN_M, float(state[6]))
            command = state.copy()
            consecutive = 0
            emit(f"[exit] opening gripper to {target_opening * 1000:.2f} mm; "
                 "holding arm joints until feedback confirms open")
            record({"phase": "exit_open_start", "state": state.tolist(),
                    "target_opening_m": target_opening, "rule": EXIT_RULE})
            while clock() - started < EXIT_TIMEOUT_S:
                # Never close an already wider gripper. Only the gripper moves
                # during this stage; the six arm targets stay at entry feedback.
                target_opening = max(target_opening, float(state[6]))
                command[:6] = held_joints
                command[6] = min(target_opening,
                                 max(float(command[6]), float(state[6])) + EXIT_GRIPPER_STEP_M)
                wire = torch.tensor(command, dtype=torch.float32)
                robot.send_action(wire)
                sleep(1.0 / fps)
                state = read()
                reached = state[6] >= target_opening - EXIT_TOLERANCE_M - 1e-9
                consecutive = consecutive + 1 if reached else 0
                record({"phase": "exit_open", "elapsed_s": clock() - started,
                        "command": wire.tolist(), "state": state.tolist(),
                        "target_opening_m": target_opening, "consecutive": consecutive})
                if consecutive >= EXIT_CONFIRM_READS:
                    report.update(open_confirmed=True, confirmed_opening_m=float(state[6]),
                                  open_elapsed_s=clock() - started)
                    break
            if not report["open_confirmed"]:
                raise TimeoutError("exit_gripper_not_open_no_automatic_park")

            # The park target and follower.safe_disconnect() must agree on the
            # gripper opening. Keep it open through the final disable call.
            # The actual single-arm Piper driver then disables at current stroke.
            park[6] = max(target_opening, float(state[6]))
            if not self.lab.state_is_sane(park):
                raise ValueError("exit_park_pose_not_sane")
            follower.safe_disable_position = park.tolist()
            report.update(park_started=True, park_target=park.tolist())
            record({"phase": "exit_open_confirmed", "state": state.tolist(), **report})
            emit("[exit] gripper open confirmed; parking with gripper held open")
            # Use the lab ramp/disable primitives explicitly. Its combined
            # shutdown catches a park failure and offers a forced disconnect;
            # this exit path must not report completion after a failed park.
            parked = self.lab.ramp_follower_to(robot, park, fps=fps)
            state = read()
            report['park_reached'] = bool(parked)
            record({"phase": "exit_park", "reached": bool(parked),
                    "state": state.tolist(), "park_target": park.tolist()})
            if (not parked or np.max(np.abs(state[:6] - park[:6])) > np.deg2rad(3)
                    or state[6] < park[6] - EXIT_TOLERANCE_M - 1e-9):
                raise RuntimeError("exit_park_not_confirmed_no_automatic_disable")
            emit("[exit] parked with gripper open; follower motors will be disabled in ~2 s; support the arm")
            self.lab.disconnect_follower_only(robot)
            report["completed"] = True
            record({"phase": "exit_complete", **report})
        except (Exception, KeyboardInterrupt) as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            emit("[exit] automatic exit incomplete; no fallback closed-gripper park. "
                 "Use the lab manual support / e-stop procedure.")
            record({"phase": "exit_failed", **report})
            raise
        finally:
            # Neutralize before restoring the configured closed park target:
            # a later LeRobot __del__ must never send that target.
            self.lab.neutralize_del(robot)
            if follower is not None and original_target is not None:
                follower.safe_disable_position = original_target
