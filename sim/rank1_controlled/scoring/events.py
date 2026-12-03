"""Separate release, observable grasp-assisted lifts, and task violations."""
from __future__ import annotations

from copy import deepcopy
import math

from ..common import ContractError
from ..scene.layouts import CANDIDATES, OBSTACLES
from .base import (MONITORED, PlacementScorer as ReleaseScorer,
                              validate_config as validate_placement, validate_frame)


def validate_config(config):
    if (set(config) != {"schema", "name", "grasp_lift_steps", "fingerpad_groups", "placement"}
            or config["schema"] != 2 or config["name"] != "grasp_assisted_released_placement_v2"):
        raise ContractError("Unexpected v2 scoring configuration")
    validate_placement(config["placement"])
    if type(config["grasp_lift_steps"]) is not int or config["grasp_lift_steps"] < 1:
        raise ContractError("Invalid grasp-lift window")
    groups = config["fingerpad_groups"]
    if set(groups) != {"left", "right"}:
        raise ContractError("Two explicit fingerpad groups are required")
    for group in groups.values():
        if not isinstance(group, list) or not group or any(not isinstance(g, str) or not g for g in group):
            raise ContractError("Invalid fingerpad geometry names")
        if len(set(group)) != len(group):
            raise ContractError("Duplicate fingerpad geometry")
    if set(groups["left"]) & set(groups["right"]):
        raise ContractError("Fingerpad groups must be disjoint")
    return config


def validate_grasp_frame(frame):
    validate_frame(frame)
    for obj in frame["objects"].values():
        pads = obj.get("fingerpad_contacts")
        if (not isinstance(pads, dict) or set(pads) != {"left", "right"}
                or any(type(x) is not bool for x in pads.values())):
            raise ContractError("Missing measured per-fingerpad contacts")
        if any(pads.values()) and not obj["gripper_contact"]:
            raise ContractError("Fingerpad and aggregate gripper contacts disagree")


def task_violations(transport, observed_steps):
    """Require the cumulative physics-substep monitor; missing is never clean."""
    if not isinstance(transport, dict):
        raise ContractError("Task scoring requires measured transport constraints")
    required = {"violations", "constraints_satisfied", "physics_samples", "measurement"}
    if not required.issubset(transport) or not isinstance(transport["violations"], dict):
        raise ContractError("Incomplete transport measurements")
    if (type(transport["constraints_satisfied"]) is not bool
            or transport["constraints_satisfied"] != (not transport["violations"])
            or type(transport["physics_samples"]) is not int or transport["physics_samples"] < 1
            or transport["measurement"] != "each physics substep before integration plus synchronized control endpoints"):
        raise ContractError("Invalid transport measurement contract")
    known = {"target_above_carry_height", "target_below_workspace", "target_outside_transport_workspace",
             "nonfinite_target_position"}
    if set(transport["violations"]) - known:
        raise ContractError("Unknown task violation")
    for violation in transport["violations"].values():
        step = violation.get("control_step")
        if type(step) is not int or not 0 <= step <= observed_steps:
            raise ContractError("Task violation lies outside the observed trajectory")
    return deepcopy(transport["violations"])


class PlacementScorer:
    """Stop at first raw released placement, regardless of whether it is clean.

    Both pads must contact the same elevated object at each of five consecutive
    samples. This operational grasp proxy is not a force-closure or intent test.
    Raw release uses the unchanged v1 implementation; its clean flag is ignored.
    """

    def __init__(self, target, initial, config):
        self.config = deepcopy(validate_config(config))
        validate_grasp_frame(initial)
        self.raw = ReleaseScorer(target, deepcopy(initial), self.config["placement"])
        self.target = target
        self.initial = {n: deepcopy(o["position"]) for n, o in initial["objects"].items()}
        self.grasp_streaks = dict.fromkeys(MONITORED, 0)
        self.grasp_lifted = set()
        self.first_grasp_lift = None
        self.grasp_lift_events = []
        self.contact_steps = dict.fromkeys(MONITORED, 0)
        self.max_translation = dict.fromkeys(MONITORED, 0.)

    def update(self, step, frame):
        if self.raw.release_step is not None:
            raise ContractError("Episode completed at first release; post-completion scoring needs a separate protocol")
        validate_grasp_frame(frame)
        # Snapshot inputs: callers may reuse/mutate observation buffers.
        event = self.raw.update(step, deepcopy(frame))
        newly = []
        for name, obj in frame["objects"].items():
            above = obj["position"][2] - self.initial[name][2] >= self.config["placement"]["lift_height_m"]
            qualifies = above and all(obj["fingerpad_contacts"].values())
            self.grasp_streaks[name] = self.grasp_streaks[name] + 1 if qualifies else 0
            self.contact_steps[name] += int(obj["gripper_contact"])
            self.max_translation[name] = max(self.max_translation[name], math.dist(obj["position"], self.initial[name]))
            if self.grasp_streaks[name] >= self.config["grasp_lift_steps"] and name not in self.grasp_lifted:
                self.grasp_lifted.add(name)
                newly.append(name)
                self.grasp_lift_events.append({"object": name, "step": step,
                                              "window_start_step": step - self.config["grasp_lift_steps"] + 1})
        if self.first_grasp_lift is None and newly:
            self.first_grasp_lift = newly[0] if len(newly) == 1 else "ambiguous"
        return {"step": step, "new_grasp_lifts": newly, "first_grasp_lift": self.first_grasp_lift,
                "release_streak": event["release_streak"], "release_stable_now": event["release_stable_now"],
                "released_success": event["released_success"]}

    def result(self, transport):
        raw = self.raw.result()
        physical = task_violations(transport, self.raw.last_step)
        wrong_candidates = sorted((self.grasp_lifted & set(CANDIDATES)) - {self.target})
        obstacles = sorted(self.grasp_lifted & set(OBSTACLES))
        wrong_entries = raw["wrong_in_basket"]
        first_correct = self.first_grasp_lift == self.target
        selection_clean = first_correct and not (wrong_candidates or obstacles or wrong_entries)
        placement_clean = bool(raw["released_success"] and selection_clean)
        clean = placement_clean and not physical
        reasons = []
        if not raw["released_success"]:
            reasons.append("requested_object_not_released_stably")
        if not first_correct:
            reasons.append("no_grasp_assisted_lift" if self.first_grasp_lift is None else "wrong_or_ambiguous_first_grasp_lift")
        if wrong_candidates:
            reasons.append("wrong_candidate_grasp_lift")
        if obstacles:
            reasons.append("obstacle_grasp_lift")
        if wrong_entries:
            reasons.append("non_target_entered_basket")
        reasons.extend(sorted(physical))
        return deepcopy({
            "schema": 2, "scorer": self.config["name"], "observed_steps": self.raw.last_step,
            "completion_boundary": "first requested released placement or observed attempt end",
            "raw_placement": {k: raw[k] for k in ("native_soup_success", "requested_in_success", "released_success",
                              "requested_entry_step", "released_step", "entry_events", "exit_events")},
            "first_grasp_lift": self.first_grasp_lift, "first_target_correct": first_correct,
            "grasp_lift_events": self.grasp_lift_events,
            "violations": {"task_constraints": physical, "wrong_candidate_grasp_lifts": wrong_candidates,
                           "obstacle_grasp_lifts": obstacles, "non_target_basket_entries": wrong_entries,
                           "ambiguous_first_grasp_lift": self.first_grasp_lift == "ambiguous"},
            "constraints_satisfied": not physical,
            "constraint_valid_placement": bool(raw["released_success"] and not physical),
            "placement_clean_success": placement_clean,
            "clean_success": clean, "task_success": clean, "clean_failure_reasons": reasons,
            "diagnostics": {"first_stable_elevation": raw["first_lift"], "elevation_events": raw["lift_events"],
                            "elevated_without_grasp_lift": sorted(self.raw.lifted - self.grasp_lifted),
                            "gripper_contact_steps": self.contact_steps,
                            "max_translation_from_initial_m": self.max_translation,
                            "contact_sampling": "control-step endpoints; not continuous grasp certification"}})
