"""The sole feature/normalization path for training and offline inference.

Geometry stays in the camera frame. Metadata, destination, timestamps and
last-frame poses are never accepted as policy input channels.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .target_symmetry import canonicalize_perception

EPSILON = 1e-8
GEOMETRY_STD_FLOOR = 0.01


def finite_array(value, shape, name):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name}: expected finite {shape}, got {array.shape}")
    return array


def pose_matrix(value, name="pose"):
    pose = finite_array(value, (4, 4), name)
    rotation = pose[:3, :3]
    if not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6, rtol=0):
        raise ValueError(f"{name}: invalid homogeneous last row")
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4, rtol=0)):
        raise ValueError(f"{name}: expected a proper rotation")
    return pose


def validate_vertices(vertices):
    vertices = np.asarray(vertices, dtype=np.float64)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4
            or not np.isfinite(vertices).all() or np.any(np.ptp(vertices, axis=0) <= 0)):
        raise ValueError("Obstacle mesh must contain finite 3D vertices with positive extents")
    return vertices


def load_vertices(path, scale=1.0):
    """Read every OBJ vertex (not just a local bounding box), or an Nx3 .npy."""
    path = Path(path)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("mesh scale must be positive and convert mesh units to metres")
    if path.suffix.lower() == ".npy":
        vertices = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".obj":
        vertices = []
        with path.open() as source:
            for line in source:
                fields = line.split()
                if fields and fields[0] == "v":
                    if len(fields) < 4:
                        raise ValueError(f"Malformed OBJ vertex in {path}")
                    vertices.append([float(x) for x in fields[1:4]])
    else:
        raise ValueError("Use an OBJ mesh or an Nx3 .npy vertex array")
    return validate_vertices(vertices) * scale


def target_slot(transform, local_center=(0, 0, 0)):
    pose = pose_matrix(transform, "T_target")
    center = pose[:3, :3] @ finite_array(local_center, (3,), "target mesh local center") + pose[:3, 3]
    return np.concatenate((center, pose[:3, :2].T.reshape(6))).astype(np.float32)


def obstacle_slot(transform, vertices):
    """[present, camera AABB centre, full camera AABB extents]; no raw rotation."""
    pose = pose_matrix(transform, "T_obs_first")
    points = validate_vertices(vertices) @ pose[:3, :3].T + pose[:3, 3]
    lower, upper = points.min(0), points.max(0)
    return np.concatenate(([1.0], (lower + upper) / 2, upper - lower)).astype(np.float32)


@dataclass(frozen=True)
class Scene:
    target: np.ndarray
    obstacle: np.ndarray

    def __post_init__(self):
        target = finite_array(self.target, (9,), "target slot").astype(np.float32)
        obstacle = finite_array(self.obstacle, (7,), "obstacle slot").astype(np.float32)
        if obstacle[0] not in (0, 1):
            raise ValueError("obstacle presence must be 0 or 1")
        if obstacle[0] == 0 and np.any(obstacle != 0):
            raise ValueError("absent obstacle must be all zero")
        if obstacle[0] == 1 and np.any(obstacle[4:] <= 0):
            raise ValueError("obstacle AABB extents must be positive")
        target.setflags(write=False)
        obstacle.setflags(write=False)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "obstacle", obstacle)


def scene_from_perception(perception, condition, vertices=None, target_symmetry="none"):
    if condition == "clear":
        condition = "none"
    if condition not in ("none", "low", "high"):
        raise ValueError(f"Unknown condition: {condition}")
    perception = canonicalize_perception(perception, target_symmetry)
    target = target_slot(perception["T_target"], perception.get("target_local_center_m", (0, 0, 0)))
    obstacle = np.zeros(7, np.float32)
    if condition != "none":
        if vertices is None:
            raise ValueError("An obstacle mesh is required for low/high episodes")
        obstacle = obstacle_slot(perception["T_obs_first"], vertices)
    return Scene(target, obstacle)


class Normalizer:
    def __init__(self, stats):
        self.stats = stats
        self.arrays = {}
        for key, width in (("target", 9), ("obstacle", 7), ("state", 7), ("action", 7)):
            for field in ("mean", "std"):
                value = finite_array(stats[key][field], (width,), f"{key}.{field}")
                if field == "std" and np.any(value < 0):
                    raise ValueError("Normalization std cannot be negative")
                if field == "std" and key in ("target", "obstacle") and np.any(value <= 0):
                    raise ValueError("Geometry std must be positive")
                self.arrays[key, field] = value.astype(np.float32)

    @classmethod
    def fit(cls, episodes):
        if not episodes:
            raise ValueError("Cannot fit normalization without training episodes")
        stats = {"scope": "accepted training episodes only", "epsilon": EPSILON,
                 "geometry_std_floor_m": GEOMETRY_STD_FLOOR}
        # Each episode contributes its initial geometry exactly once.
        target = np.stack([ep.scene.target for ep in episodes]).astype(np.float64)
        obstacle = np.array([ep.scene.obstacle for ep in episodes if ep.scene.obstacle[0]])
        for key, values, width, scaled in (
            ("target", target, 9, slice(0, 3)),
            ("obstacle", obstacle, 7, slice(1, 7)),
        ):
            mean, std = np.zeros(width), np.ones(width)
            if len(values):
                mean[scaled] = values.mean(0)[scaled]
                std[scaled] = np.maximum(values.std(0)[scaled], GEOMETRY_STD_FLOOR)
            stats[key] = {"mean": mean.tolist(), "std": std.tolist()}
        # Raw measured/command frames only: no padded or repeated chunk values.
        for key in ("state", "action"):
            values = np.concatenate([getattr(ep, key) for ep in episodes]).astype(np.float64)
            stats[key] = {"mean": values.mean(0).tolist(), "std": values.std(0).tolist()}
        return cls(stats)

    def normalize(self, key, value):
        epsilon = EPSILON if key in ("state", "action") else 0.0
        return (np.asarray(value, dtype=np.float32) - self.arrays[key, "mean"]) / (
            self.arrays[key, "std"] + epsilon)

    def denormalize_action(self, value):
        return np.asarray(value, dtype=np.float32) * (
            self.arrays["action", "std"] + EPSILON) + self.arrays["action", "mean"]


def pack_inputs(scene, state, normalizer, arm):
    """Two 13D geometry positions + normalized 7D proprio padded to 32.

    S preserves the sim's zero-G ablation and identical parameter shapes. Its
    obstacle position is an information-free placeholder, including presence.
    """
    if arm not in ("S", "SG"):
        raise ValueError("arm must be S or SG")
    state = np.asarray(state, dtype=np.float32)
    if state.shape[-1:] != (7,) or state.ndim not in (1, 2) or not np.isfinite(state).all():
        raise ValueError("state must be finite [7] or [batch,7], in rad/m")
    slots = np.zeros((2, 13), np.float32)
    slots[0, :9] = normalizer.normalize("target", scene.target)
    if arm == "SG" and scene.obstacle[0]:
        slots[1, :7] = normalizer.normalize("obstacle", scene.obstacle)
    state32 = np.zeros((*state.shape[:-1], 32), np.float32)
    state32[..., :7] = normalizer.normalize("state", state)
    if state.ndim == 2:
        slots = np.broadcast_to(slots, (len(state), 2, 13)).copy()
    if not np.isfinite(slots).all() or not np.isfinite(state32).all():
        raise ValueError("Nonfinite normalized inputs")
    return slots, state32
