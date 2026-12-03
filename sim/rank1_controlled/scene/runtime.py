"""LIBERO/MuJoCo scene runtime, barrier fixtures and physics-substep contact monitoring."""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import os
import platform
from pathlib import Path
import random
import xml.etree.ElementTree as ET

from ..common import ContractError, digest, file_hash
from .construction import FIXTURES, constraint_reasons
from .geometry import measured_objects, world_corners
from .layouts import BASKET, CANDIDATES, DESTINATION, OBJECTS, OBSTACLES


def array_hash(a):
    import numpy as np
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype.str, a.shape)).encode() + a.tobytes()).hexdigest()


class SceneRuntime:
    def __init__(self, bddl_path, config, render=True):
        self.env = None
        self.config, self.render = config, render
        config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", Path.home()/".libero"))
        if not (config_dir/"config.yaml").is_file():
            raise ContractError("LIBERO config is missing. Activate the existing simulator environment first; no interactive installation is performed.")
        try:
            import numpy as np
            import mujoco
            from libero.libero.envs.env_wrapper import ControlEnv
        except ImportError as exc:
            raise ContractError("Live materialization needs LIBERO, robosuite, MuJoCo and NumPy; plan/verify do not.") from exc
        self.np = np
        # MuJoCo 3.8's asset-cache hits omit inferred mesh content_type in
        # exported XML. Clear only the compiler cache so a second environment
        # has the same full XML as the first; keep exact identity checks.
        self.cleared_asset_cache = hasattr(mujoco, "mj_clearCache") and hasattr(mujoco, "mj_getCache")
        if self.cleared_asset_cache:
            mujoco.mj_clearCache(mujoco.mj_getCache())
        self.env = ControlEnv(bddl_file_name=str(Path(bddl_path).resolve()), use_camera_obs=render,
                              has_offscreen_renderer=render, hard_reset=False, ignore_done=True,
                              control_freq=config["control_freq"], camera_heights=config["image_size"],
                              camera_widths=config["image_size"], initialization_noise=None, horizon=1000)
        if set(self.env.env.objects_dict) != set(OBJECTS):
            self.close()
            raise ContractError("Compiled scene has the wrong inventory")
        self.obs = None

    @property
    def domain(self):
        return self.env.env

    def reset(self, seed):
        random.seed(seed)
        self.np.random.seed(seed)
        self.env.seed(seed)
        # Native ControlEnv.reset retries silently; call once and expose failure.
        self.obs = self.domain.reset()
        for robot in self.env.robots:
            if not hasattr(robot.controller, "use_delta"):
                raise ContractError("Expected relative OSC_POSE controller")
            robot.controller.use_delta = True
            if type(robot.gripper).__name__ != "PandaGripper":
                raise ContractError("Expected PandaGripper for the explicit open-gripper reset")
            # Robosuite's soft reset retains the incremental gripper command.
            # Reset this hidden memory explicitly, including in a fresh env.
            robot.gripper.current_action = self.np.array([1.0, -1.0])
        return self.state()

    def state(self):
        return self.np.array(self.env.get_sim_state(), copy=True)

    def restore(self, state, seed):
        self.reset(seed)  # resets controllers, observable caches and actuator internals
        self.obs = self.env.set_init_state(state)
        for robot in self.env.robots:
            robot.controller.update(force=True)
            robot.controller.reset_goal()

    def move_xy(self, placements, names=OBJECTS):
        for n in names:
            obj = self.domain.objects_dict[n]
            q = self.np.array(self.env.sim.data.get_joint_qpos(obj.joints[-1]), copy=True)
            if q.shape != (7,):
                raise ContractError(f"Expected free joint: {n}")
            q[:2] = placements[n]
            self.env.sim.data.set_joint_qpos(obj.joints[-1], q)
            self.env.sim.data.set_joint_qvel(obj.joints[-1], self.np.zeros(6))
        self.obs = self.env.set_init_state(self.state())

    def settle(self, steps):
        for _ in range(steps):
            self.obs, _, _, _ = self.env.step(self.np.array(self.config["settle_action"], dtype=float))
        # mj_step's derived transforms can lag its final integrated qpos. Refresh
        # them just as restoration does before comparing exact observations.
        self.obs = self.env.set_init_state(self.state())

    def obstacle_state(self):
        return {n: {"qpos": self.env.sim.data.get_joint_qpos(self.domain.objects_dict[n].joints[-1]).copy(),
                    "qvel": self.env.sim.data.get_joint_qvel(self.domain.objects_dict[n].joints[-1]).copy()}
                for n in OBSTACLES}

    def compose(self, canonical_state, obstacles, seed):
        """Retain common settled robot/candidates/basket bit-for-bit; replace only obstacles.

        This creates the authoritative start state. Stability is checked by a
        separate rollout, then this exact start state is restored and archived.
        """
        self.restore(canonical_state, seed)
        for n, values in obstacles.items():
            joint = self.domain.objects_dict[n].joints[-1]
            self.env.sim.data.set_joint_qpos(joint, values["qpos"])
            self.env.sim.data.set_joint_qvel(joint, values["qvel"])
        self.obs = self.env.set_init_state(self.state())

    def predicates(self):
        from libero.libero.envs.predicates import eval_predicate_fn
        states = self.domain.object_states_dict
        inside = {n: bool(eval_predicate_fn("in", states[n], states[DESTINATION]))
                  for n in OBJECTS if n != BASKET}
        if bool(self.env.check_success()) != inside[CANDIDATES[0]]:
            raise ContractError("Parallel soup predicate differs from the native control")
        return inside

    def snapshot(self):
        from robosuite.utils.transform_utils import quat2axisangle
        np, sim = self.np, self.env.sim
        objects = measured_objects(self.domain)
        obs = self.obs
        proprio = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()),
                                  obs["robot0_gripper_qpos"]]).tolist()
        robot = self.env.robots[0]
        robot_base = sim.model.body_name2id(robot.robot_model.root_body)
        site = sim.model.site_name2id(DESTINATION)
        region = {"site_name_scorer_only": DESTINATION,
                  "world_center": sim.data.site_xpos[site].tolist(),
                  "world_rotation": sim.data.site_xmat[site].reshape(3, 3).tolist(),
                  "local_half_size": sim.model.site_size[site].tolist(),
                  "site_type": int(sim.model.site_type[site]),
                  "predicate": "native In = contact and SiteObject.in_box; not a root-body box"}
        invariant = {"proprio": proprio, "robot_joint_pos": obs["robot0_joint_pos"].tolist(),
                     "robot_joint_vel": obs["robot0_joint_vel"].tolist(),
                     "robot_base_position": sim.data.body_xpos[robot_base].tolist(),
                     "robot_base_rotation": sim.data.body_xmat[robot_base].tolist(),
                     "objects": {n: objects[n] for n in (*CANDIDATES, BASKET)},
                     "destination_region": region}
        hashes = {k: array_hash(v) for k, v in obs.items()
                  if hasattr(v, "shape") and (k.startswith("robot0_") or k.endswith("_image"))}
        return {"objects": objects, "invariant": invariant, "invariant_hash": digest(invariant),
                "in_basket": self.predicates(), "history": {"policy_cache": "not_loaded", "action_queue": []},
                "identity": {"state": array_hash(self.state()), "observations": hashes,
                             "xml": hashlib.sha256(sim.model.get_xml().encode()).hexdigest()},
                "rendered": self.render}

    def validity(self, snapshot, placements):
        np, sim = self.np, self.env.sim
        reasons, contacts = [], []
        if not np.isfinite(self.state()).all():
            reasons.append("nonfinite_state")
        owner = {}
        for n, obj in self.domain.objects_dict.items():
            for g in obj.contact_geoms:
                owner[sim.model.geom_name2id(g)] = n
        supported = set()
        for c in sim.data.contact[:sim.data.ncon]:
            a, b = int(c.geom1), int(c.geom2)
            na, nb = sim.model.geom_id2name(a), sim.model.geom_id2name(b)
            oa, ob = owner.get(a), owner.get(b)
            record = {"geom1": na, "geom2": nb, "distance_m": float(c.dist)}
            if oa or ob:
                contacts.append(record)
                if c.dist < -self.config["max_penetration_m"]:
                    reasons.append(f"deep_penetration:{na}:{nb}")
                if oa and ob and oa != ob:
                    reasons.append(f"initial_object_contact:{oa}:{ob}")
                for n, other_name in [(oa, nb), (ob, na)]:
                    if n and other_name and ("floor" in other_name or "ground" in other_name):
                        if c.dist <= self.config["max_support_gap_m"]:
                            supported.add(n)
                    elif n and other_name and ("robot" in other_name or "gripper" in other_name):
                        reasons.append(f"initial_robot_contact:{n}:{other_name}")
        for n, obj in snapshot["objects"].items():
            if n not in supported:
                reasons.append(f"no_floor_support_contact:{n}")
            if np.linalg.norm(np.array(obj["root_world_position"][:2])-placements[n]) > self.config["max_initial_planar_drift_m"]:
                reasons.append(f"placement_drift:{n}")
            v = sim.data.get_joint_qvel(self.domain.objects_dict[n].joints[-1])
            if np.linalg.norm(v[:3]) > self.config["max_object_speed"] or np.linalg.norm(v[3:]) > self.config["max_object_angular_speed"]:
                reasons.append(f"unsettled_velocity:{n}")
            if not np.isfinite(world_corners(obj)).all():
                reasons.append(f"nonfinite_geometry:{n}")
        if np.max(np.abs(snapshot["invariant"]["robot_joint_vel"])) > self.config["max_robot_joint_speed"]:
            reasons.append("unsettled_robot")
        if any(snapshot["in_basket"].values()):
            reasons.append("initial_goal_satisfied")
        return {"reasons": sorted(set(reasons)), "contacts": contacts}

    def validate_start(self, placements, seed):
        np = self.np
        start = self.state()
        before = self.snapshot()
        report = self.validity(before, placements)
        self.settle(self.config["stability_steps"])
        after = self.snapshot()
        after_report = self.validity(after, placements)
        report["stability_end_reasons"] = after_report["reasons"]
        report["reasons"].extend("stability_end:"+r for r in after_report["reasons"])
        changes = {}
        for n in OBJECTS:
            a, b = before["objects"][n], after["objects"][n]
            distance = float(np.linalg.norm(np.array(a["root_world_position"])-b["root_world_position"]))
            rotation = np.array(a["world_rotation"]).T @ np.array(b["world_rotation"])
            angle = float(np.arccos(np.clip((np.trace(rotation)-1)/2, -1, 1)))
            changes[n] = {"translation_m": distance, "rotation_rad": angle}
            if distance > self.config["max_stability_translation_m"] or angle > self.config["max_stability_rotation_rad"]:
                report["reasons"].append(f"unstable_pose:{n}")
        report["stability_changes"] = changes
        self.restore(start, seed)
        replayed = self.snapshot()
        report["replay_exact"] = replayed["identity"] == before["identity"]
        if not report["replay_exact"]:
            report["reasons"].append("reset_replay_identity_mismatch")
        # Verify that reset also reproduces controller/actuator behaviour, not
        # just a frozen image. No policy is loaded for this no-op probe.
        self.settle(1)
        first_probe = self.snapshot()["identity"]
        report["one_step_identity"] = first_probe
        self.restore(start, seed)
        self.settle(1)
        report["one_step_replay_exact"] = self.snapshot()["identity"] == first_probe
        if not report["one_step_replay_exact"]:
            report["reasons"].append("one_step_replay_mismatch")
        self.restore(start, seed)
        report["valid"] = not report["reasons"]
        return start, before, report

    def save_images(self, root):
        if not self.render:
            return []
        from PIL import Image
        paths = []
        for name in ("agentview_image", "robot0_eye_in_hand_image"):
            path = Path(root)/f"{name}.png"
            Image.fromarray(self.obs[name]).save(path)
            paths.append(path)
        return paths

    def fingerprint(self):
        import libero.libero.envs.env_wrapper as wrapper
        import libero.libero.envs.bddl_base_domain as domain
        import libero.libero.envs.problems.libero_floor_manipulation as floor
        import libero.libero.envs.predicates.base_predicates as predicates
        import libero.libero.envs.objects.hope_objects as hope
        import libero.libero.envs.objects.google_scanned_objects as google
        import libero.libero.envs.objects.site_object as site
        import libero.libero.envs.object_states.base_object_states as object_states
        import libero.libero.envs.regions.workspace_region_sampler as sampler
        import robosuite.utils.binding_utils as bindings
        xml = self.env.sim.model.get_xml()
        assets = {}
        for node in ET.fromstring(xml).iter():
            if node.get("file"):
                path = Path(node.get("file"))
                if not path.is_file():
                    raise ContractError(f"Cannot fingerprint referenced asset: {path}")
                assets[str(path)] = file_hash(path)
        return {"platform": platform.platform(), "python": platform.python_version(),
                "versions": {n: importlib.metadata.version(n) for n in ("numpy", "mujoco", "robosuite", "bddl")},
                "libero_sources": {m.__name__: file_hash(inspect.getfile(m)) for m in
                                   (wrapper, domain, floor, predicates, hope, google, site, object_states, sampler, bindings)},
                "compiled_xml_hash": hashlib.sha256(xml.encode()).hexdigest(),
                "assets": assets, "rendered": self.render,
                "compiler_asset_cache_cleared": self.cleared_asset_cache,
                "reset_protocol": "relative_OSC_refreshed_goal_Panda_open_command_v1"}

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def identity(runtime):
    return {"state": array_hash(runtime.state()),
            "observations": {k: array_hash(v) for k, v in runtime.obs.items()
                             if hasattr(v, "shape") and (k.startswith("robot0_") or k.endswith("_image"))}}


def raw_proprio(runtime):
    from robosuite.utils.transform_utils import quat2axisangle
    o, np = runtime.obs, runtime.np
    return np.r_[o["robot0_eef_pos"], quat2axisangle(o["robot0_eef_quat"].copy()), o["robot0_gripper_qpos"]]


class BarrierRuntime(SceneRuntime):
    def __init__(self, bddl_path, config, boxes, render=False):
        super().__init__(bddl_path, config, render=render)
        # Compiled XML inherits all native assets/controller conventions. The
        # new geoms are static, so the generalized state ordering is unchanged.
        xml = ET.fromstring(self.env.sim.model.get_xml())
        world = xml.find("worldbody")
        for box in boxes:
            ET.SubElement(world, "geom", name=box["name"], type="box",
                          pos=" ".join(map(str, box["center"])),
                          size=" ".join(map(str, box["half_size"])),
                          rgba="0.48 0.55 0.62 1", group="1", contype="1", conaffinity="1",
                          friction="1 .005 .0001")
        self.env.reset_from_xml_string(ET.tostring(xml, encoding="unicode"))

    def boxes(self):
        sim = self.env.sim
        return [{"name": name, "center": sim.data.geom_xpos[sim.model.geom_name2id(name)].tolist(),
                 "rotation": sim.data.geom_xmat[sim.model.geom_name2id(name)].tolist(),
                 "half_size": sim.model.geom_size[sim.model.geom_name2id(name)].tolist()}
                for name in FIXTURES]


class SubstepMonitor:
    """Read each pre-integration contact solve; no changes to physics stepping.

    Body transforms after mj_step correspond to that substep's contact solve.
    The next sim.forward supplies the integrated position; the final control-step
    observation is explicitly sampled too. Native step/forward are unmodified.
    """
    def __init__(self, runtime, target, config):
        self.runtime, self.target, self.config = runtime, target, config
        sim = runtime.env.sim
        self.original_step = sim.step
        self.samples = 0
        self.violations = {}
        self.contacts = {}
        self.max_height = -float("inf")
        self.min_height = float("inf")
        self.crossings = []
        self.previous = None
        self.control_step = 0
        self.fixture_ids = {sim.model.geom_name2id(n) for n in FIXTURES}
        self.body = runtime.domain.obj_body_id[target]
        self.object_geom_owner = {sim.model.geom_name2id(g): n for n,o in runtime.domain.objects_dict.items() for g in o.contact_geoms}
        self.basket_geom_ids = {g for g,n in self.object_geom_owner.items() if n == "basket_1"}
        self.basket_contacts = set()
        sim.step = self.step
        self.sample()

    def sample(self):
        sim = self.runtime.env.sim
        self.samples += 1
        p = sim.data.body_xpos[self.body].copy()
        time = float(sim.data.time)
        self.max_height = max(self.max_height, float(p[2]))
        self.min_height = min(self.min_height, float(p[2]))
        for reason in constraint_reasons(p, self.config):
            self.violations.setdefault(reason, {"control_step": self.control_step, "sim_time": time, "position": p.tolist()})
        y = self.runtime.boxes()[0]["center"][1]
        if self.previous is not None and (self.previous[1]-y)*(p[1]-y) < 0:
            frac = (y-self.previous[1])/(p[1]-self.previous[1])
            self.crossings.append({"control_step": self.control_step, "sim_time": time,
                                   "position": (self.previous+frac*(p-self.previous)).tolist(),
                                   "direction": "to_basket" if p[1] > self.previous[1] else "to_candidates"})
        self.previous = p
        for contact in sim.data.contact[:sim.data.ncon]:
            a,b = int(contact.geom1), int(contact.geom2)
            if not self.fixture_ids.intersection((a,b)):
                continue
            other = b if a in self.fixture_ids else a
            name = sim.model.geom_id2name(other) or str(other)
            # Exclude support-plane/room contacts; retain every robot and object part.
            if other not in self.object_geom_owner and not (name.startswith("robot") or name.startswith("gripper")):
                continue
            names = tuple(sorted((sim.model.geom_id2name(a), sim.model.geom_id2name(b))))
            row = self.contacts.setdefault(names, {"geoms":list(names), "first_control_step":self.control_step,
                                                  "first_sim_time":time, "samples":0, "min_distance_m":0.})
            row["samples"] += 1
            row["min_distance_m"] = min(row["min_distance_m"], float(contact.dist))
            if other in self.basket_geom_ids:
                self.basket_contacts.add(names)

    def step(self):
        self.sample()
        self.original_step()

    def result(self):
        return {"physics_samples":self.samples, "violations":self.violations,
                "max_target_root_height_m":self.max_height, "min_target_root_height_m":self.min_height,
                "barrier_contacts":list(self.contacts.values()), "barrier_crossings":self.crossings,
                "constraints_satisfied":not self.violations,
                "measurement":"each physics substep before integration plus synchronized control endpoints"}

    def close(self):
        self.runtime.env.sim.step = self.original_step
