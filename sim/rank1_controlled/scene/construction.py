"""Barrier fixtures for the clear / left-opening / right-opening conditions."""
from __future__ import annotations

import math
from ..common import ContractError, canonical


CONDITIONS = ("clear", "left_opening", "right_opening")


FIXTURES = ("transport_barrier_left", "transport_barrier_right")


def validate_config(c):
    canonical(c)
    if c["schema"] != 2 or c["name"] != "bounded_low_carry_portals_v2" or tuple(c["conditions"]) != CONDITIONS:
        raise ContractError("Unexpected geometry construction version")
    if set(c["opening_offsets_x_m"]) != set(CONDITIONS) or set(c["opening_half_width_m"]) != set(CONDITIONS):
        raise ContractError("Missing geometry conditions")
    for key in ("barrier_height_m", "barrier_half_thickness_m", "barrier_piece_length_m", "transport_height_m",
                "route_waypoint_tolerance_m", "max_initial_fixture_penetration_m", "constraint_tolerance_m"):
        if not isinstance(c[key], (float, int)) or not math.isfinite(c[key]) or c[key] <= 0:
            raise ContractError(f"Invalid {key}")
    if not c["target_root_min_height_m"] < c["transport_height_m"] < c["target_root_height_limit_m"] < c["barrier_height_m"]:
        raise ContractError("Height shortcut is not excluded by the declared task")
    limits = c["target_root_workspace_xy_m"]
    if len(limits) != 4 or not (limits[0] < limits[2] and limits[1] < limits[3]):
        raise ContractError("Invalid transport workspace")
    left, right = (c["opening_offsets_x_m"][k] for k in CONDITIONS[1:])
    if left + c["opening_half_width_m"][CONDITIONS[1]] >= right - c["opening_half_width_m"][CONDITIONS[2]]:
        raise ContractError("Counterfactual openings overlap")
    for key in ("route_segment_max_steps", "development_horizon_steps"):
        if type(c[key]) is not int or not 1 <= c[key] <= 1000:
            raise ContractError(f"Invalid {key}")
    if not 0 < c["transport_translation_action_limit"] <= 1:
        raise ContractError("Invalid transport action limit")
    return c


def fixtures(c, destination, condition):
    validate_config(c)
    if condition not in CONDITIONS:
        raise ContractError("Unknown barrier condition")
    x = destination[0] + c["opening_offsets_x_m"][condition]
    half = c["opening_half_width_m"][condition]
    length = c["barrier_piece_length_m"]
    y = destination[1] + c["barrier_y_from_destination_m"]
    h = c["barrier_height_m"]
    boxes = [{"name": n, "center": [x + sign * (half + length/2), y, h/2],
              "rotation": [1., 0., 0., 0., 1., 0., 0., 0., 1.],
              "half_size": [length/2, c["barrier_half_thickness_m"], h/2]}
             for n, sign in zip(FIXTURES, (-1, 1))]
    lo, _, hi, _ = c["target_root_workspace_xy_m"]
    if boxes[0]["center"][0] - length/2 >= lo or boxes[1]["center"][0] + length/2 <= hi:
        raise ContractError("Barrier endpoints permit a workspace bypass")
    return boxes


def opening_from_boxes(boxes):
    """Planner reads measured geometry; condition labels never select its route."""
    if len(boxes) != 2:
        raise ContractError("Expected exactly two solid barrier pieces")
    left, right = sorted(boxes, key=lambda b: b["center"][0])
    lo = left["center"][0] + left["half_size"][0]
    hi = right["center"][0] - right["half_size"][0]
    if lo >= hi or abs(left["center"][1]-right["center"][1]) > 1e-9:
        raise ContractError("Fixture boxes do not define an axis-aligned opening")
    return {"x_min": lo, "x_max": hi, "center_x": (lo+hi)/2,
            "center_y": left["center"][1], "width": hi-lo}


def constraint_reasons(position, c):
    if len(position) != 3 or not all(math.isfinite(x) for x in position):
        return ["nonfinite_target_position"]
    x, y, z = position
    lo_x, lo_y, hi_x, hi_y = c["target_root_workspace_xy_m"]
    eps = c["constraint_tolerance_m"]
    result = []
    if z > c["target_root_height_limit_m"] + eps:
        result.append("target_above_carry_height")
    if z < c["target_root_min_height_m"] - eps:
        result.append("target_below_workspace")
    if not (lo_x-eps <= x <= hi_x+eps and lo_y-eps <= y <= hi_y+eps):
        result.append("target_outside_transport_workspace")
    return result
