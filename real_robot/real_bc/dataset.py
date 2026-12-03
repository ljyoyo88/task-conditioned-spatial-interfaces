"""Read record_demo.py episodes without importing any robot/perception SDK."""
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import warnings
import numpy as np
import torch

from .features import Normalizer, Scene, obstacle_slot, pack_inputs, scene_from_perception
from .config import TrainConfig, validate_bump_threshold
from .io_utils import file_sha256, json_sha256, read_json


@dataclass
class Episode:
    path: Path
    condition: str
    placement: object
    scene: Scene
    state: np.ndarray
    action: np.ndarray
    timestamps: np.ndarray
    source_hashes: dict
    timing: dict
    trimming: dict = field(default_factory=dict)

    @property
    def duration_s(self):
        return float(self.timestamps[-1] - self.timestamps[0] + 1 / self.timing["mean_hz"])


def validate_units(units):
    channels = ["rad"] * 6 + ["m"]
    if isinstance(units, dict):
        if units.get("joints") == "rad" and units.get("gripper") == "m":
            return
        if units.get("state") == channels and units.get("action") == channels:
            return
    raise ValueError('meta.units must declare {"joints":"rad","gripper":"m"} '
                     'or state/action lists of six "rad" and one "m"; no automatic conversion')


def qc_reasons(perception, *, obstacle_bump_threshold_m=None, vertices=None):
    qc = perception.get("qc")
    if not isinstance(qc, dict):
        raise ValueError("perception.json must contain an explicit qc object")
    reasons = []
    for name in ("perception_failed", "obstacle_bumped"):
        if type(qc.get(name)) is not bool:
            raise ValueError(f"perception.qc.{name} must be a boolean")
        flagged = qc[name]
        if name == "obstacle_bumped" and obstacle_bump_threshold_m is not None:
            validate_bump_threshold(obstacle_bump_threshold_m)
            displacement = perception.get("obstacle_center_displacement_m")
            if vertices is not None and "T_obs_first" in perception and "T_obs_last" in perception:
                first = obstacle_slot(perception["T_obs_first"], vertices)
                last = obstacle_slot(perception["T_obs_last"], vertices)
                displacement = float(np.linalg.norm(last[1:4] - first[1:4]))
            if displacement is not None:
                if not np.isfinite(displacement) or displacement < 0:
                    raise ValueError("Invalid obstacle center displacement")
                flagged = displacement > obstacle_bump_threshold_m
            # A legacy flag without poses/displacement cannot be reclassified.
        if flagged:
            reasons.append(name)
    return reasons


def trim_bounds(state, action, timestamps, config):
    """Keep movement boundaries and interior holds; trim stationary edges only.

    Both measured and commanded velocities count, so follower lag or a gripper
    command cannot silently remove an otherwise useful part of a demonstration.
    """
    total = len(state)
    start, stop = 0, total
    if config.trim_stationary:
        dt = np.diff(timestamps)
        stationary = np.ones(total - 1, dtype=bool)
        for values in (state, action):
            velocity = np.abs(np.diff(values.astype(np.float64), axis=0)) / dt[:, None]
            stationary &= (velocity[:, :6].max(1) < config.trim_velocity_threshold_rad_s)
            stationary &= (velocity[:, 6] < config.trim_gripper_velocity_threshold_m_s)
        moving = np.flatnonzero(~stationary)
        if not len(moving):
            raise ValueError("all_stationary: no motion above configured joint/gripper velocity thresholds")
        leading, trailing = int(moving[0]), int(total - 2 - moving[-1])
        if leading >= config.trim_min_frames:
            start = leading
        if trailing >= config.trim_min_frames:
            stop = total - trailing
    return start, stop, {"enabled": config.trim_stationary, "original_frames": total,
                         "start_index": start, "stop_index_exclusive": stop,
                         "removed_head_frames": start, "removed_tail_frames": total - stop,
                         "kept_frames": stop - start,
                         "original_duration_s": float(timestamps[-1] - timestamps[0])}


def read_episode(path, meta, perception, vertices, config=None):
    config = config or TrainConfig()
    condition = meta.get("condition")
    if condition == "clear":
        condition = "none"
    validate_units(meta.get("units"))
    reasons = qc_reasons(perception, obstacle_bump_threshold_m=config.obstacle_bump_threshold_m, vertices=vertices)
    if reasons:
        raise ValueError(", ".join(reasons))
    scene = scene_from_perception(perception, condition, vertices, config.target_symmetry)
    with np.load(path / "lowdim.npz", allow_pickle=False) as source:
        if "joint_names" in source and source["joint_names"].tolist() != ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]:
            raise ValueError("lowdim.joint_names must match record_demo order j1..j6, gripper")
        state = np.asarray(source["state"], dtype=np.float32)
        action = np.asarray(source["action"], dtype=np.float32)
        timestamps = np.asarray(source["t"], dtype=np.float64)
    if state.ndim != 2 or state.shape[1] != 7 or len(state) < 2:
        raise ValueError("state must have shape [T,7] with at least two frames")
    if action.shape != state.shape or timestamps.shape != (len(state),):
        raise ValueError("state/action/t lengths must match; action is the aligned master command")
    if not all(np.isfinite(x).all() for x in (state, action, timestamps)):
        raise ValueError("Nonfinite state, action or timestamp")
    intervals = np.diff(timestamps)
    if np.any(intervals <= 0):
        raise ValueError("t must be strictly increasing wall-clock seconds")
    if "n_frames" in meta and meta["n_frames"] != len(state):
        raise ValueError("meta.n_frames does not match lowdim.npz")
    start, stop, trimming = trim_bounds(state, action, timestamps, config)
    raw_mean_hz = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
    raw_max_gap = float(intervals.max())
    state, action, timestamps = state[start:stop], action[start:stop], timestamps[start:stop]
    intervals = np.diff(timestamps)
    measured_hz = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
    median_hz = 1 / np.median(intervals)
    timing_warnings = []
    if abs(measured_hz / 30 - 1) > 0.1 or abs(median_hz / 30 - 1) > 0.1:
        timing_warnings.append(f"Expected ~30 Hz; measured mean={measured_hz:.3f}, median={median_hz:.3f} Hz")
    if raw_max_gap > 2.5 / 30:
        timing_warnings.append("Timestamp gap exceeds 2.5 nominal frames; episode retained without resampling")
    for message in timing_warnings:
        warnings.warn(f"{path}: {message}", UserWarning, stacklevel=2)
    return Episode(path, condition, meta.get("placement"), scene, state, action, timestamps,
                   {name: file_sha256(path / name)
                    for name in ("meta.json", "perception.json", "lowdim.npz")},
                   {"mean_hz": float(measured_hz), "median_hz": float(median_hz),
                    "max_gap_s": float(intervals.max()), "warnings": timing_warnings,
                    "recorded_mean_hz": float(raw_mean_hz), "recorded_max_gap_s": raw_max_gap}, trimming)


def load_episodes(root, vertices=None, config=None):
    """Return accepted episodes AND an audit report, including every exclusion."""
    config = config or TrainConfig()
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Data root does not exist: {root}")
    paths = sorted(path for path in root.rglob("ep_*") if path.is_dir())
    episodes, excluded, configuration_errors = [], [], []
    for path in paths:
        if path.name.endswith("_DISCARDED"):
            excluded.append({"path": str(path), "reason": "directory marked _DISCARDED"})
            continue
        try:
            meta = read_json(path / "meta.json")
            if meta.get("keep") is False:
                excluded.append({"path": str(path), "reason": "keep=false",
                                 "discard_reason": meta.get("discard_reason")})
                continue
            if meta.get("keep") is not True:
                raise ValueError("meta.keep must be explicitly true or false")
            perception = read_json(path / "perception.json")
            if meta.get("condition") in ("low", "high") and vertices is None:
                configuration_errors.append(f"{path}: --obstacle-mesh is required")
                raise ValueError("An obstacle mesh is required for low/high episodes")
            episodes.append(read_episode(path, meta, perception, vertices, config))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            excluded.append({"path": str(path), "reason": f"{type(exc).__name__}: {exc}"})
    used = [{"path": str(ep.path), "condition": ep.condition, "placement": ep.placement,
             "frames": len(ep.state), "duration_s": ep.duration_s,
             "sampling_rate": ep.timing, "trimming": ep.trimming, "sha256": ep.source_hashes} for ep in episodes]
    counts = dict(Counter(ep.condition for ep in episodes))
    warnings = []
    if set(counts) != {"none", "low", "high"}:
        warnings.append("Training data do not cover all three conditions")
    if counts and len(set(counts.values())) != 1:
        warnings.append("Accepted episode counts are not balanced across conditions")
    warnings.extend(f"{ep.path}: {message}" for ep in episodes for message in ep.timing["warnings"])
    measured_hz = float(sum(len(ep.timestamps) - 1 for ep in episodes) /
                        sum(ep.timestamps[-1] - ep.timestamps[0] for ep in episodes)) if episodes else None
    if episodes and any(abs(ep.timing["mean_hz"] / measured_hz - 1) > 0.1 for ep in episodes):
        warnings.append("Episode rates differ by >10% from pooled control rate; frames are not resampled")
    report = {"root": str(root), "used": used, "excluded": excluded, "preprocessing": config.data_options(),
              "condition_counts": counts, "warnings": warnings,
              "configuration_errors": configuration_errors,
              "sampling_rate": {"control_hz": measured_hz,
                                "aggregation": "sum(T-1) / sum(t_last-t_first); accepted episodes only",
                                "nominal_hz": 30.0, "resampled": False},
              "obstacle_vertices_m": vertices.tolist() if vertices is not None else None}
    report["fingerprint"] = json_sha256(report)
    return episodes, report


def action_chunk(actions, start, horizon):
    if not 0 <= start < len(actions) or horizon <= 0:
        raise ValueError("Invalid chunk anchor or horizon")
    indices = np.arange(start, start + horizon)
    pads = indices >= len(actions)
    return actions[np.minimum(indices, len(actions) - 1)].copy(), pads


class TrainingData:
    def __init__(self, episodes, normalizer: Normalizer, config):
        if not episodes:
            raise ValueError("No accepted training episodes; inspect dataset_report.json")
        self.episodes, self.normalizer, self.config = episodes, normalizer, config
        slots, states, labels, masks, lengths = [], [], [], [], []
        for episode in episodes:
            anchors = np.arange(len(episode.state))
            s, q = pack_inputs(episode.scene, episode.state[anchors], normalizer, config.arm)
            chunks, pads = zip(*(action_chunk(episode.action, int(t), config.horizon) for t in anchors))
            slots.append(s)
            states.append(q)
            labels.append(normalizer.normalize("action", np.stack(chunks)))
            masks.append(np.stack(pads))
            lengths.append(len(anchors))
        self.slots = torch.from_numpy(np.concatenate(slots))
        self.state = torch.from_numpy(np.concatenate(states))
        self.actions = torch.from_numpy(np.concatenate(labels))
        self.pads = torch.from_numpy(np.concatenate(masks))
        self.lengths = torch.tensor(lengths, dtype=torch.long)
        self.offsets = torch.cat([torch.zeros(1, dtype=torch.long), self.lengths.cumsum(0)[:-1]])

    def indices(self, generator):
        # Real data have no simulation family hierarchy. Uniform episode -> anchor.
        episodes = (torch.rand(self.config.episodes_per_batch, generator=generator)
                    * len(self.episodes)).long()
        within = (torch.rand((self.config.episodes_per_batch, self.config.anchors_per_episode),
                             generator=generator) * self.lengths[episodes, None]).long()
        return (self.offsets[episodes, None] + within).reshape(-1)

    def batch(self, indices, device="cpu"):
        return tuple(value[indices].to(device) for value in
                     (self.slots, self.state, self.actions, self.pads))
