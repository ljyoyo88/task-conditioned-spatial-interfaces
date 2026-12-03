"""Checkpoint-backed, hardware-free inference using exactly the training packer."""
from pathlib import Path
import numpy as np
import torch

from . import INTERFACE_VERSION
from .config import TrainConfig
from .features import Normalizer, pack_inputs, scene_from_perception
from .model import SlotTransformer
from .runtime import configure_runtime
from .target_symmetry import D2_CAMERA, canonicalize_perception, validate_target_symmetry


class Policy:
    def __init__(self, checkpoint, device="cpu", target_symmetry=None):
        if device not in ("cpu", "cuda:0"):
            raise ValueError("Only cpu or cuda:0 is supported")
        self.runtime = configure_runtime(device)
        saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        if saved["interface_version"] != INTERFACE_VERSION:
            raise ValueError("Unsupported checkpoint interface")
        self.config = TrainConfig(**saved["config"])
        self.target_symmetry = validate_target_symmetry(
            self.config.target_symmetry if target_symmetry is None else target_symmetry)
        self.target_symmetry_override = self.target_symmetry != self.config.target_symmetry
        # All legacy v2 models, including deployment-only feature overrides, are practice-only.
        self.practice_only = self.config.target_symmetry != D2_CAMERA or self.target_symmetry_override
        self.control_hz = float(saved["control_hz"])
        if not np.isfinite(self.control_hz) or self.control_hz <= 0 or self.control_hz != self.config.fps:
            raise ValueError("Checkpoint control frequency is invalid or inconsistent")
        self.device, self.checkpoint = device, saved
        self.normalizer = Normalizer(saved["normalization"])
        self.vertices = (np.asarray(saved["obstacle_vertices_m"], dtype=np.float64)
                         if saved["obstacle_vertices_m"] is not None else None)
        self.model = SlotTransformer(self.config.horizon).to(device)
        self.model.load_state_dict(saved["model"], strict=True)
        self.model.eval()
        self.scene = None
        self.reset()

    def reset(self):
        self.scene = None
        self.scene_perception = None
        self._chunk = None
        self._cursor = 0

    def begin_episode(self, perception, condition):
        self.reset()
        self.scene_perception = canonicalize_perception(perception, self.target_symmetry)
        self.scene = scene_from_perception(self.scene_perception, condition, self.vertices, self.target_symmetry)

    @torch.inference_mode()
    def predict_chunk(self, state):
        if self.scene is None:
            raise RuntimeError("Call begin_episode before prediction")
        slots, state32 = pack_inputs(self.scene, state, self.normalizer, self.config.arm)
        if state32.shape != (32,):
            raise ValueError("Policy predicts one current state at a time")
        normalized = self.model(torch.from_numpy(slots)[None].to(self.device),
                                torch.from_numpy(state32)[None].to(self.device))[0].cpu().numpy()
        actions = self.normalizer.denormalize_action(normalized)
        if not np.isfinite(actions).all():
            raise RuntimeError("Nonfinite policy output")
        return actions

    def act(self, state):
        """Return one rad/m command; caller owns timing and all hardware safeguards."""
        if self._chunk is None or self._cursor == self.config.n_action_steps:
            self._chunk = self.predict_chunk(state)
            self._cursor = 0
        command = self._chunk[self._cursor].copy()
        self._cursor += 1
        return command
