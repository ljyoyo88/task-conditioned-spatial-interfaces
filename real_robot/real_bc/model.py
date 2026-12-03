"""Adapted from bc_slot_transformer_001/model.py; see DEVIATIONS.md."""
import torch
from torch import nn


class SlotTransformer(nn.Module):
    def __init__(self, horizon=15):
        super().__init__()
        self.horizon = horizon
        self.slot_encoder = nn.Sequential(nn.Linear(13, 128), nn.GELU(), nn.Linear(128, 128))
        self.roles = nn.Embedding(2, 128)
        self.state_proj = nn.Linear(32, 128)
        self.register_buffer("role_index", torch.tensor([0, 1]), persistent=False)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(128, 4, dim_feedforward=256, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(128)
        self.head = nn.Sequential(nn.Linear(3 * 128, 512), nn.SiLU(),
                                  nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, horizon * 7))

    def forward(self, slots, state32):
        if slots.ndim != 3 or slots.shape[1:] != (2, 13) or state32.shape != (len(slots), 32):
            raise ValueError("Expected Bx2x13 geometry and Bx32 normalized/padded proprio")
        geometry = self.slot_encoder(slots) + self.roles(self.role_index)[None]
        x = torch.cat([geometry, self.state_proj(state32)[:, None]], dim=1)
        for layer in self.layers:
            x = layer(x)
        return self.head(self.norm(x).flatten(1)).reshape(-1, self.horizon, 7)


def masked_mse(pred, target, pads):
    if pred.shape != target.shape or pred.shape[-1] != 7 or pads.shape != pred.shape[:2]:
        raise ValueError("MSE expects matching BxHx7 actions and BxH padding masks")
    valid = ~pads
    if not valid.any(1).all():
        raise ValueError("Each anchor needs at least one real action")
    # Select before squaring so masked values cannot contribute NaN/Inf gradients.
    errors = (pred - target).masked_fill(pads[:, :, None], 0).square()
    return errors.sum((1, 2)) / (valid.sum(1) * 7)
