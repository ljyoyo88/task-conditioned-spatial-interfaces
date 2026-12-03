"""Geometry-only representative of an axis-aligned rectangular carton's D2 orbit.

Camera coordinates: +x right, +y down, +z away from the camera. No axis
permutations, texture cues, robot state, policy output or outcome enter this rule.
"""
from copy import deepcopy
import numpy as np

D2_CAMERA = "d2_camera_v1"
TARGET_SYMMETRIES = ("none", D2_CAMERA)
D2 = {"I": (1, 1, 1), "Rx_pi": (1, -1, -1),
      "Ry_pi": (-1, 1, -1), "Rz_pi": (-1, -1, 1)}


def validate_target_symmetry(mode):
    if mode not in TARGET_SYMMETRIES:
        raise ValueError(f"target_symmetry must be one of {TARGET_SYMMETRIES}")
    return mode


def canonicalize_target(transform, local_center=(0, 0, 0)):
    """Choose z toward camera (-camera z), then x toward camera left (-x).

Maximize (-R[2,2], -R[0,0]) lexicographically over the four candidates.
Exact ties use (-z_y, -z_x, -x_y, -x_z). This totally orders the orbit even
when a principal projection is zero. There is no tolerance-dependent branch
or history: the geometric chart is discontinuous at its sign boundaries.

Apply T C D C^-1 about the mesh bounding-box centre, preserving R c + t.
"""
    from .features import finite_array, pose_matrix
    pose = pose_matrix(transform, "T_target")
    center = finite_array(local_center, (3,), "target mesh local center")
    rotation = pose[:3, :3]
    candidates = []
    for name, signs in D2.items():
        candidate = rotation * np.asarray(signs)[None, :]
        key = (-candidate[2, 2], -candidate[0, 0], -candidate[1, 2],
               -candidate[0, 2], -candidate[1, 0], -candidate[2, 0])
        candidates.append((key, name, candidate))
    _, name, selected = max(candidates, key=lambda item: item[0])
    result = pose.copy()
    result[:3, :3] = selected
    result[:3, 3] += (rotation - selected) @ center
    return result, {"mode": D2_CAMERA, "group_element": name,
                    "local_center_m": center.tolist(),
                    "camera_center_m": (rotation @ center + pose[:3, 3]).tolist(),
                    "z_toward_camera_projection": float(-selected[2, 2]),
                    "x_toward_camera_left_projection": float(-selected[0, 0])}


def canonicalize_perception(perception, mode):
    """Preserve raw registration and make serialized preprocessing idempotent.

The per-frame FP outputs/overlays remain raw; T_target is the policy pose.
Reject an explicitly canonicalized dataset with a legacy feature contract.
"""
    validate_target_symmetry(mode)
    existing = perception.get("target_symmetry")
    if existing is not None and existing.get("mode") != mode:
        raise ValueError("Perception target_symmetry differs from the feature contract")
    if mode == "none":
        return perception
    raw = perception.get("T_target_raw", perception["T_target"])
    pose, audit = canonicalize_target(raw, perception.get("target_local_center_m", (0, 0, 0)))
    if existing is not None and not np.allclose(perception["T_target"], pose, atol=1e-9, rtol=0):
        raise ValueError("Canonical T_target does not match its saved raw pose")
    result = deepcopy(perception)
    result.update(T_target_raw=np.asarray(raw).tolist(), T_target=pose.tolist(), target_symmetry=audit)
    return result


def rotation_branch(transform):
    """Diagnostic signs of R's diagonal; not an input to canonicalization."""
    diagonal = np.diag(np.asarray(transform, dtype=np.float64)[:3, :3])
    return "/".join("+" if value > 0 else "-" if value < 0 else "0" for value in diagonal)
