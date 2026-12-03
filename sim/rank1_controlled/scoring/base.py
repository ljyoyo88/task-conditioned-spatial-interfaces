"""Release-placement scorer and per-step measurements that the clean-success scorer extends."""
from __future__ import annotations

import math

from ..common import ContractError
from ..scene.geometry import world_corners
from ..scene.layouts import BASKET, CANDIDATES, DESTINATION, OBJECTS, OBSTACLES


MONITORED = (*CANDIDATES, *OBSTACLES)


def validate_config(c):
    names = {"schema", "name", "lift_height_m", "lift_steps", "release_steps",
             "open_gripper_width_m", "release_linear_speed_m_s", "release_angular_speed_rad_s",
             "release_translation_m", "release_rotation_rad", "containment_margin_m"}
    if set(c) != names or c["schema"] != 1 or c["name"] != "requested_released_placement_v1":
        raise ContractError("Unexpected scoring configuration")
    for k in ("lift_steps", "release_steps"):
        if type(c[k]) is not int or c[k] < 1:
            raise ContractError(f"Invalid {k}")
    for k in names - {"schema", "name", "lift_steps", "release_steps"}:
        if type(c[k]) not in (float, int) or not math.isfinite(c[k]) or not 0 < c[k] <= 1:
            raise ContractError(f"Invalid {k}")
    return c


def validate_frame(frame):
    if set(frame["objects"]) != set(MONITORED):
        raise ContractError("Scoring needs every candidate and obstacle")
    for o in frame["objects"].values():
        for key, size in (("position", 3), ("rotation", 9)):
            if len(o[key]) != size or any(type(v) not in (int, float) or not math.isfinite(v) for v in o[key]):
                raise ContractError("Invalid scoring pose")
        for key in ("linear_speed", "angular_speed"):
            if type(o[key]) not in (int, float) or not math.isfinite(o[key]) or o[key] < 0:
                raise ContractError("Invalid scoring velocity")
        for key in ("in_basket", "footprint_inside", "gripper_contact"):
            if type(o[key]) is not bool:
                raise ContractError("Scoring predicates must be booleans")
    width = frame["gripper_width"]
    if type(width) not in (int, float) or not math.isfinite(width) or width < 0:
        raise ContractError("Invalid gripper width")
    if type(frame["native_success"]) is not bool or frame["native_success"] != frame["objects"][CANDIDATES[0]]["in_basket"]:
        raise ContractError("Native soup and parallel soup predicates disagree")


class PlacementScorer:
    def __init__(self, target, initial, config):
        if target not in CANDIDATES:
            raise ContractError("Unknown requested object")
        validate_frame(initial)
        if any(o["in_basket"] for o in initial["objects"].values()):
            raise ContractError("Initial goal occupancy is not a valid demonstration start")
        self.config, self.target = validate_config(config), target
        self.initial = {n: o["position"][2] for n, o in initial["objects"].items()}
        self.streaks = dict.fromkeys(MONITORED, 0)
        self.lifted, self.wrong_in = set(), set()
        self.first_lift = self.entry_step = self.release_step = None
        self.last_step = 0
        self.native_ever = self.clean_success = False
        self.release_window = []
        self.entry_events, self.lift_events = [], []
        self.was_in = dict.fromkeys(MONITORED, False)
        self.exit_events = []

    def update(self, step, frame):
        if type(step) is not int or step != self.last_step + 1:
            raise ContractError("Scorer must observe consecutive control steps")
        validate_frame(frame)
        self.last_step = step
        self.native_ever |= frame["native_success"]
        newly = []
        for n, o in frame["objects"].items():
            above = o["position"][2] - self.initial[n] >= self.config["lift_height_m"]
            self.streaks[n] = self.streaks[n] + 1 if above else 0
            if self.streaks[n] >= self.config["lift_steps"] and n not in self.lifted:
                self.lifted.add(n)
                newly.append(n)
                self.lift_events.append({"object": n, "step": step})
            if o["in_basket"] and not self.was_in[n]:
                self.entry_events.append({"object": n, "step": step})
            if self.was_in[n] and not o["in_basket"]:
                self.exit_events.append({"object": n, "step": step})
            self.was_in[n] = o["in_basket"]
            if n != self.target and o["in_basket"]:
                self.wrong_in.add(n)
        if self.first_lift is None and newly:
            self.first_lift = newly[0] if len(newly) == 1 else "ambiguous"
        o, c = frame["objects"][self.target], self.config
        if o["in_basket"] and self.entry_step is None:
            self.entry_step = step
        released = (o["in_basket"] and o["footprint_inside"] and not o["gripper_contact"]
                    and frame["gripper_width"] >= c["open_gripper_width_m"]
                    and o["linear_speed"] <= c["release_linear_speed_m_s"]
                    and o["angular_speed"] <= c["release_angular_speed_rad_s"])
        self.release_window = (self.release_window + [o])[-c["release_steps"]:] if released else []
        stable = len(self.release_window) == c["release_steps"]
        if stable:
            first = self.release_window[0]
            for row in self.release_window:
                # trace(R_first.T @ R_row) is the Frobenius inner product.
                angle = math.acos(max(-1., min(1., (sum(a*b for a,b in zip(first["rotation"], row["rotation"])) - 1)/2)))
                stable &= (math.dist(first["position"], row["position"]) <= c["release_translation_m"]
                           and angle <= c["release_rotation_rad"])
        if stable and self.release_step is None:
            self.release_step = step
            self.clean_success = (self.first_lift == self.target and not self.wrong_in
                                  and not (self.lifted - {self.target}))
        return {"step": step, "newly_lifted": newly, "first_lift": self.first_lift,
                "release_streak": len(self.release_window), "release_stable_now": bool(stable),
                "released_success": self.release_step is not None, "clean_success": self.clean_success}

    def result(self):
        reasons = []
        if self.release_step is None:
            reasons.append("requested_object_not_released_stably")
        if self.first_lift != self.target:
            reasons.append("no_stable_lift" if self.first_lift is None else "wrong_or_ambiguous_first_lift")
        if self.lifted - {self.target}:
            reasons.append("non_target_lifted")
        if self.wrong_in:
            reasons.append("non_target_entered_basket")
        return {"native_soup_success": self.native_ever, "requested_in_success": self.entry_step is not None,
                "released_success": self.release_step is not None, "clean_success": self.clean_success,
                "first_target_correct": self.first_lift == self.target, "first_lift": self.first_lift,
                "requested_entry_step": self.entry_step, "released_step": self.release_step,
                "observed_steps": self.last_step, "wrong_lifts": sorted(self.lifted - {self.target}),
                "wrong_in_basket": sorted(self.wrong_in), "lift_events": self.lift_events,
                "entry_events": self.entry_events, "exit_events": self.exit_events,
                "clean_failure_reasons": [] if self.clean_success else reasons}


class Measurements:
    def __init__(self, runtime, initial_snapshot, config):
        self.runtime, self.config = runtime, config
        self.bounds = {n: initial_snapshot["objects"][n]["collision"] for n in OBJECTS}
        sim, domain = runtime.env.sim, runtime.domain
        self.owner = {sim.model.geom_name2id(g): n for n, obj in domain.objects_dict.items() for g in obj.contact_geoms}
        self.gripper = set(sim.model.geom_name2id(g) for g in runtime.env.robots[0].gripper.contact_geoms)

    def poses(self):
        sim, domain = self.runtime.env.sim, self.runtime.domain
        return {n: {"root_world_position": sim.data.body_xpos[domain.obj_body_id[n]].tolist(),
                    "world_rotation": sim.data.body_xmat[domain.obj_body_id[n]].reshape(3, 3).tolist(),
                    "collision": self.bounds[n]} for n in OBJECTS}

    def frame(self):
        import mujoco
        r, c = self.runtime, self.config
        np, sim = r.np, r.env.sim
        poses, predicates = self.poses(), r.predicates()
        contact_names, contacts = set(), []
        for contact in sim.data.contact[:sim.data.ncon]:
            a, b = int(contact.geom1), int(contact.geom2)
            na, nb = self.owner.get(a), self.owner.get(b)
            if a in self.gripper and nb:
                contact_names.add(nb)
            if b in self.gripper and na:
                contact_names.add(na)
            if na or nb or a in self.gripper or b in self.gripper:
                contacts.append({"geom1": sim.model.geom_id2name(a), "geom2": sim.model.geom_id2name(b),
                                 "object1": na, "object2": nb, "distance_m": float(contact.dist),
                                 "gripper_contact": a in self.gripper or b in self.gripper})
        site = sim.model.site_name2id(DESTINATION)
        center = np.array(sim.data.site_xpos[site])
        # Match SiteObject.in_box's declared world-AABB convention, retaining
        # native In itself as a separate predicate. This extra test checks the
        # complete collision-box XY footprint, not only the root-body point.
        half = abs(sim.data.site_xmat[site].reshape(3, 3) @ sim.model.site_size[site])
        objects = {}
        for n in MONITORED:
            qvel = sim.data.get_joint_qvel(r.domain.objects_dict[n].joints[-1])
            corners = world_corners(poses[n])
            inside = bool(((corners[:, :2] > center[:2]-half[:2]+c["containment_margin_m"])
                           & (corners[:, :2] < center[:2]+half[:2]-c["containment_margin_m"])).all())
            objects[n] = {"position": poses[n]["root_world_position"],
                          "rotation": np.array(poses[n]["world_rotation"]).reshape(-1).tolist(),
                          "linear_speed": float(np.linalg.norm(qvel[:3])),
                          "angular_speed": float(np.linalg.norm(qvel[3:])),
                          "in_basket": predicates[n], "footprint_inside": inside,
                          "gripper_contact": n in contact_names}
        width = float(abs(r.obs["robot0_gripper_qpos"][0]-r.obs["robot0_gripper_qpos"][1]))
        clearance = {n: min(float(mujoco.mj_geomDistance(sim.model._model, sim.data._data, g, h, .05, None))
                            for g in self.gripper for h, owner in self.owner.items() if owner == n)
                     for n in OBJECTS}
        return {"objects": objects, "native_success": bool(r.env.check_success()),
                "gripper_width": width, "contacts": contacts,
                "gripper_surface_clearance_m": clearance,
                "clearance_cap_m": .05,
                "basket_position": poses[BASKET]["root_world_position"]}

    def destination_clearance(self):
        """Reject collision-box overhang into the basket opening from above."""
        r, np = self.runtime, self.runtime.np
        sim = r.env.sim
        site = sim.model.site_name2id(DESTINATION)
        center = np.array(sim.data.site_xpos[site])
        half = abs(sim.data.site_xmat[site].reshape(3, 3) @ sim.model.site_size[site])
        blocked = []
        for n, obj in self.poses().items():
            if n == BASKET:
                continue
            corners = world_corners(obj)
            lo, hi = corners.min(0), corners.max(0)
            overlaps_xy = bool(((hi[:2] >= center[:2]-half[:2]) & (lo[:2] <= center[:2]+half[:2])).all())
            if overlaps_xy and hi[2] >= center[2]-half[2]-.01:
                blocked.append(n)
        return {"clear": not blocked, "blocking_objects": blocked,
                "method": "conservative collision-box XY overlap with native region, including overhead"}


def advance(runtime, action):
    runtime.obs, _, _, _ = runtime.env.step(action)
    # Use one explicit synchronization convention for recording and replay.
    runtime.obs = runtime.env.set_init_state(runtime.state())
