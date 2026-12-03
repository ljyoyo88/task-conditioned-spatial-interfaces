"""Frozen simulation recipe, with 0.5-second chunks at the real data rate."""
from dataclasses import asdict, dataclass
import math
from .target_symmetry import validate_target_symmetry

EARLIER_SIM_FINAL_UPDATES = 60000  # bc_long_training_001; an earlier stage.
SIM_FINAL_UPDATES = 120000  # Matched S/SG continuations verified in budget_audit.json.
FINAL_UPDATES = SIM_FINAL_UPDATES  # Fixed recipe: 120k updates, confirmed by completed simulation runs.
DEFAULT_OBSTACLE_BUMP_THRESHOLD_M = 0.010


def validate_bump_threshold(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError("obstacle_bump_threshold_m must be finite and nonnegative")
    return value


def chunk_steps(fps):
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    return max(1, int(fps * 0.5 + 0.5))


@dataclass(frozen=True)
class TrainConfig:
    arm: str = "SG"
    seed: int = 17
    updates: int = FINAL_UPDATES
    device: str = "cpu"
    threads: int = 4
    fps: float = 30.0
    horizon: int = 15
    n_action_steps: int = 15
    episodes_per_batch: int = 12
    anchors_per_episode: int = 8
    peak_lr: float = 3e-4
    final_lr: float = 1e-5
    warmup: int = 300
    cosine_end: int = 12000
    betas: tuple = (0.9, 0.95)
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    log_every: int = 300
    checkpoint_every: int = 3000
    diagnostic_every: int = 3000
    trim_stationary: bool = True
    trim_velocity_threshold_rad_s: float = 0.02
    trim_gripper_velocity_threshold_m_s: float = 0.002
    trim_min_frames: int = 5
    obstacle_bump_threshold_m: float = DEFAULT_OBSTACLE_BUMP_THRESHOLD_M
    target_symmetry: str = "none"  # Legacy checkpoints retain their original feature contract.

    def __post_init__(self):
        if self.arm not in ("S", "SG") or self.seed not in (17, 18, 19):
            raise ValueError("arm must be S/SG and seed must be 17/18/19")
        if self.device not in ("cpu", "cuda:0"):
            raise ValueError("Only cpu or cuda:0 is supported; GPU 1 is reserved")
        for name in ("updates", "threads", "log_every", "checkpoint_every", "diagnostic_every"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if (self.horizon, self.n_action_steps) != (chunk_steps(self.fps), chunk_steps(self.fps)):
            raise ValueError("Predict/execute window must be 0.5 seconds rounded to measured-rate steps")
        if self.updates > FINAL_UPDATES:
            raise ValueError("The fixed recipe ends at 120000 updates")
        for name in ("trim_velocity_threshold_rad_s", "trim_gripper_velocity_threshold_m_s"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if type(self.trim_stationary) is not bool or type(self.trim_min_frames) is not int or self.trim_min_frames < 1:
            raise ValueError("trim_stationary must be boolean and trim_min_frames a positive integer")
        validate_bump_threshold(self.obstacle_bump_threshold_m)
        validate_target_symmetry(self.target_symmetry)

    def to_dict(self):
        return asdict(self)

    def data_options(self):
        return {name: getattr(self, name) for name in (
            "trim_stationary", "trim_velocity_threshold_rad_s", "trim_gripper_velocity_threshold_m_s",
            "trim_min_frames", "obstacle_bump_threshold_m", "target_symmetry")}


def learning_rate(step, config):
    """Keep the inherited 12k cosine; extend its constant tail through 120k."""
    if step > config.cosine_end:
        return config.final_lr
    cosine = 0.5 * (1 + math.cos(math.pi * max(0, step - config.warmup)
                               / (config.cosine_end - config.warmup)))
    return min(1.0, step / config.warmup) * (
        config.final_lr + (config.peak_lr - config.final_lr) * cosine)
