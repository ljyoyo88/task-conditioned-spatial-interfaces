"""Measured collision boxes of the movable objects."""
from __future__ import annotations

from ..common import ContractError


def local_bounds(domain, name, geom_names):
    import numpy as np
    from mujoco import mjtGeom
    m, d = domain.sim.model, domain.sim.data
    root = domain.obj_body_id[name]
    origin = np.array(d.body_xpos[root])
    axes = np.array(d.body_xmat[root]).reshape(3, 3)
    boxes = []
    for gn in geom_names:
        g = m.geom_name2id(gn)
        R = axes.T @ np.array(d.geom_xmat[g]).reshape(3, 3)
        p = axes.T @ (np.array(d.geom_xpos[g]) - origin)
        size = np.array(m.geom_size[g])
        kind = int(m.geom_type[g])
        if kind == int(mjtGeom.mjGEOM_MESH):
            mesh = int(m.geom_dataid[g])
            start, count = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
            vertices = np.array(m.mesh_vert[start:start+count], dtype=np.float64)
            # Avoid platform BLAS floating-status warnings on tall, three-column
            # matrices; explicitly sum the three coordinate products.
            points = np.einsum("ij,kj->ik", vertices, R, optimize=False) + p
            lo, hi = points.min(0), points.max(0)
        else:
            if kind == int(mjtGeom.mjGEOM_BOX):
                half = abs(R) @ size
            elif kind == int(mjtGeom.mjGEOM_SPHERE):
                half = np.full(3, size[0])
            elif kind == int(mjtGeom.mjGEOM_ELLIPSOID):
                half = np.sqrt(R**2 @ size**2)
            elif kind == int(mjtGeom.mjGEOM_CYLINDER):
                half = np.sqrt(R[:, 0]**2 + R[:, 1]**2) * size[0] + abs(R[:, 2]) * size[1]
            elif kind == int(mjtGeom.mjGEOM_CAPSULE):
                half = np.full(3, size[0]) + abs(R[:, 2]) * size[1]
            else:
                raise ContractError(f"Unsupported object geometry: {gn}, type {kind}")
            lo, hi = p - half, p + half
        boxes.append((lo, hi))
    if not boxes:
        raise ContractError(f"Missing geometry for {name}")
    lo = np.min([x[0] for x in boxes], axis=0)
    hi = np.max([x[1] for x in boxes], axis=0)
    return {"local_center": ((lo+hi)/2).tolist(), "extent": (hi-lo).tolist()}


def measured_objects(domain):
    import numpy as np
    out = {}
    for name, obj in domain.objects_dict.items():
        body = domain.obj_body_id[name]
        R = np.array(domain.sim.data.body_xmat[body]).reshape(3, 3)
        p = np.array(domain.sim.data.body_xpos[body])
        visual = local_bounds(domain, name, obj.visual_geoms)
        collision = local_bounds(domain, name, obj.contact_geoms)
        out[name] = {"root_world_position": p.tolist(), "world_rotation": R.tolist(),
                     "visual": visual, "collision": collision,
                     "visual_world_center": (p+R @ np.array(visual["local_center"])).tolist(),
                     "joint_qpos": domain.sim.data.get_joint_qpos(obj.joints[-1]).tolist()}
    return out


def world_corners(obj):
    import numpy as np
    from itertools import product
    bound = obj["collision"]
    points = np.array(list(product((-1, 1), repeat=3))) * np.array(bound["extent"]) / 2
    points += np.array(bound["local_center"])
    return points @ np.array(obj["world_rotation"]).T + np.array(obj["root_world_position"])
