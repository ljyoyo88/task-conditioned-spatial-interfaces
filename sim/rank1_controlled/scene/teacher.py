"""Scripted privileged demonstrator: Cartesian pick-and-place routed through the barrier opening."""
from __future__ import annotations

from copy import deepcopy

from ..common import ContractError, canonical
from .construction import opening_from_boxes
from .layouts import CANDIDATES


PHASES = ("approach", "descend", "close", "lift", "transport", "lower", "open", "retreat", "hold")


def controller_contract(runtime):
    c = runtime.env.robots[0].controller
    fields = ("input_min", "input_max", "output_min", "output_max", "kp", "kd", "initial_joint")
    return {"class":type(c).__name__, "use_delta":bool(c.use_delta), "eef_name":c.eef_name,
            "impedance_mode":c.impedance_mode,
            **{k:runtime.np.asarray(getattr(c,k)).tolist() for k in fields}}


def validate_config(c):
    canonical(c)  # reject NaN/Infinity in the immutable run configuration
    if c["schema"] != 1 or c["name"] != "cartesian_high_lift_v1":
        raise ContractError("Unexpected teacher configuration")
    if type(c["max_episode_steps"]) is not int or not 1 <= c["max_episode_steps"] <= 1000:
        raise ContractError("Invalid teacher horizon")
    if tuple(p["name"] for p in c["phases"]) != PHASES or set(c["grasp_root_z_offset_m"]) != set(CANDIDATES):
        raise ContractError("Unexpected teacher phases or targets")
    for p in c["phases"]:
        if (type(p["min_steps"]) is not int or type(p["max_steps"]) is not int
                or not 1 <= p["min_steps"] <= p["max_steps"] <= c["max_episode_steps"]
                or not 0 < p["position_tolerance_m"] <= 1):
            raise ContractError("Invalid phase limits")
    for k in ("translation_action_limit", "rotation_action_limit"):
        if not 0 < c[k] <= 1:
            raise ContractError("Teacher actions must remain within the native action bounds")
    for k in ("position_gain", "rotation_gain"):
        if not 0 < c[k] <= 30:
            raise ContractError("Invalid teacher feedback gain")
    return c


class CartesianTeacher:
    def __init__(self, runtime, snapshot, target, config):
        self.runtime, self.config, self.target = runtime, validate_config(config), target
        np = runtime.np
        controller = runtime.env.robots[0].controller
        if (not controller.use_delta or controller.impedance_mode != "fixed"
                or not np.array_equal(controller.output_max, [.05,.05,.05,.5,.5,.5])
                or not np.array_equal(controller.output_min, [-.05,-.05,-.05,-.5,-.5,-.5])):
            raise ContractError("Teacher requires the inherited relative OSC action scaling")
        self.desired_rotation = np.array(config["grip_site_rotation"], dtype=float)
        if (self.desired_rotation.shape != (3, 3)
                or not np.allclose(self.desired_rotation.T @ self.desired_rotation, np.eye(3))
                or not np.isclose(np.linalg.det(self.desired_rotation), 1)):
            raise ContractError("Invalid gripper control-site rotation")
        self.start = np.array(snapshot["objects"][target]["root_world_position"])
        dest = np.array(snapshot["invariant"]["destination_region"]["world_center"])
        grasp = self.start.copy()
        grasp[2] += config["grasp_root_z_offset_m"][target]
        at = lambda xy, z: np.array([*xy[:2], z], dtype=float)
        self.goals = [at(self.start, config["approach_height_m"]), grasp, grasp,
                      at(self.start, config["transport_height_m"]), at(dest, config["transport_height_m"]),
                      at(dest, config["release_height_m"]), at(dest, config["release_height_m"]),
                      at(dest, config["retreat_height_m"]), at(dest, config["retreat_height_m"])]
        self.gripper_commands = [-1, -1, 1, 1, 1, 1, -1, -1, -1]
        self.phase_index = self.phase_steps = 0
        self.failure = None
        self.transitions = []

    def action(self, total_steps):
        from robosuite.utils.transform_utils import mat2quat, quat2axisangle
        r, np, c = self.runtime, self.runtime.np, self.config
        phase = c["phases"][self.phase_index]
        delta = self.goals[self.phase_index] - r.obs["robot0_eef_pos"]
        ready = (self.phase_steps >= phase["min_steps"]
                 and np.linalg.norm(delta) <= phase["position_tolerance_m"])
        expired = self.phase_steps >= phase["max_steps"]
        if ready or expired:
            if expired and not ready:
                self.failure = f"waypoint_timeout:{phase['name']}"
                return None, phase["name"]
            if phase["name"] == "close" and not r.domain._check_grasp(r.env.robots[0].gripper, r.domain.objects_dict[self.target]):
                self.failure = "no_grasp_after_closing"
                return None, phase["name"]
            if phase["name"] == "lift":
                height = r.env.sim.data.body_xpos[r.domain.obj_body_id[self.target]][2]
                if height - self.start[2] < .05:
                    self.failure = "object_not_retained_during_lift"
                    return None, phase["name"]
            self.transitions.append({"completed_phase": phase["name"], "step": total_steps,
                                     "position_error_m": float(np.linalg.norm(delta))})
            if self.phase_index == len(PHASES)-1:
                return None, phase["name"]
            self.phase_index += 1
            self.phase_steps = 0
            phase = c["phases"][self.phase_index]
            delta = self.goals[self.phase_index] - r.obs["robot0_eef_pos"]
        # OSC uses grip_site orientation; robot0_eef_quat describes a different
        # hand frame. Mixing these rotates the jaw axis by 90 degrees.
        robot = r.env.robots[0]
        site = r.env.sim.model.site_name2id(robot.controller.eef_name)
        R = r.env.sim.data.site_xmat[site].reshape(3, 3)
        rotation = quat2axisangle(mat2quat(self.desired_rotation @ R.T))
        action = np.r_[np.clip(delta*c["position_gain"], -c["translation_action_limit"], c["translation_action_limit"]),
                       np.clip(rotation*c["rotation_gain"], -c["rotation_action_limit"], c["rotation_action_limit"]),
                       self.gripper_commands[self.phase_index]]
        self.phase_steps += 1
        return action, phase["name"]


class PortalTeacher(CartesianTeacher):
    def __init__(self, runtime, snapshot, target, teacher_config, geometry_config, planning_boxes):
        c = deepcopy(teacher_config)
        c["max_episode_steps"] = geometry_config["development_horizon_steps"]
        c["transport_height_m"] = geometry_config["transport_height_m"]
        super().__init__(runtime, snapshot, target, c)
        self.config["phases"][4]["max_steps"] = geometry_config["route_segment_max_steps"]
        opening = opening_from_boxes(planning_boxes)
        np, z = runtime.np, c["transport_height_m"]
        # A sufficiently wide opening admits the direct inherited route.
        if opening["width"] > .8:
            self.route = [self.goals[4].copy()]
        else:
            margin = geometry_config["route_wall_margin_m"]
            if opening['width'] <= 2*margin:
                raise ContractError('Opening is narrower than the declared route margin')
            # Stay inside the eroded opening while avoiding an unnecessarily
            # distant outer corner near the arm's extension limit.
            x = float(np.clip(self.goals[4][0], opening['x_min']+margin, opening['x_max']-margin))
            y = opening["center_y"]
            self.route = [np.array([x,y+geometry_config["route_front_offset_y_m"],z]),
                          np.array([x,y+geometry_config["route_back_offset_y_m"],z]), self.goals[4].copy()]
        self.route_index = 0
        self.route_tolerance = geometry_config["route_waypoint_tolerance_m"]
        self.transport_action_limit = geometry_config["transport_translation_action_limit"]
        self.goals[4] = self.route[0]
        self.route_transitions = []

    def action(self, total_steps):
        if (self.phase_index == 4 and self.route_index < len(self.route)-1
                and self.runtime.np.linalg.norm(self.goals[4]-self.runtime.obs["robot0_eef_pos"]) < self.route_tolerance):
            self.route_transitions.append({"step":total_steps,"waypoint":self.route_index})
            self.route_index += 1
            self.goals[4] = self.route[self.route_index]
            self.phase_steps = 0
        action, phase = super().action(total_steps)
        if action is not None and phase == 'transport':
            action[:3] = self.runtime.np.clip(action[:3], -self.transport_action_limit, self.transport_action_limit)
        return action, phase
