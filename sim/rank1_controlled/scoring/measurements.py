"""Same contact adapter for archived evaluator logs and live measurements."""
from __future__ import annotations

from copy import deepcopy
import math
import xml.etree.ElementTree as ET

from ..common import ContractError
from .base import Measurements as LegacyMeasurements
from .events import validate_config, validate_grasp_frame


def validate_pad_geometry(xml, config):
    names = {g.get("name") for g in ET.fromstring(xml).iter("geom")}
    pads = {g for group in config["fingerpad_groups"].values() for g in group}
    if not pads.issubset(names):
        raise ContractError("Declared fingerpad geometry is absent from the compiled scene")


def with_fingerpad_contacts(frame, config):
    """Require actual geometry contact rows; never infer grasp from a command."""
    if not isinstance(frame.get("contacts"), list):
        raise ContractError("Per-geometry contact records are required")
    groups = config["fingerpad_groups"]
    result = deepcopy(frame)
    touched = set()
    for obj in result["objects"].values():
        obj["fingerpad_contacts"] = dict.fromkeys(groups, False)
    for contact in frame["contacts"]:
        if not {"geom1", "geom2", "object1", "object2", "gripper_contact", "distance_m"}.issubset(contact):
            raise ContractError("Incomplete contact record")
        if (type(contact["gripper_contact"]) is not bool
                or type(contact["distance_m"]) not in (int, float) or not math.isfinite(contact["distance_m"])):
            raise ContractError("Invalid contact measurement")
        for i, j in ((1, 2), (2, 1)):
            name = contact[f"object{j}"]
            if name not in result["objects"]:
                continue
            if contact["gripper_contact"]:
                touched.add(name)
            for side, geoms in groups.items():
                if contact[f"geom{i}"] in geoms:
                    if not contact["gripper_contact"] or contact[f"object{i}"] is not None:
                        raise ContractError("Fingerpad geometry/owner/flag disagree")
                    result["objects"][name]["fingerpad_contacts"][side] = True
    for name, obj in result["objects"].items():
        if obj["gripper_contact"] != (name in touched):
            raise ContractError("Contact list and aggregate object contact disagree")
    validate_grasp_frame(result)
    return result


class Measurements(LegacyMeasurements):
    """Drop-in measurement producer for the next collector/live rollout harness."""

    def __init__(self, runtime, initial_snapshot, config):
        self.semantic_config = deepcopy(validate_config(config))
        super().__init__(runtime, initial_snapshot, config["placement"])
        actual = runtime.env.robots[0].gripper.important_geoms
        for side, geoms in config["fingerpad_groups"].items():
            if set(actual[side + "_fingerpad"]) != set(geoms):
                raise ContractError("Pinned pad groups differ from the live gripper model")
        validate_pad_geometry(runtime.env.sim.model.get_xml(), config)

    def frame(self):
        return with_fingerpad_contacts(super().frame(), self.semantic_config)
