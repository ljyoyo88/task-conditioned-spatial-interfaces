"""Small spatial Transformer: current SG slots/proprio -> ten actions.

There is no temporal memory, previous action, image, language, case ID, or
teacher phase. Slot ordering and normalization are inherited from SG.
"""
import torch
from torch import nn


class SlotTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.slot_encoder = nn.Sequential(nn.Linear(13, 128), nn.GELU(), nn.Linear(128, 128))
        self.roles = nn.Embedding(3, 128)
        self.state_proj = nn.Linear(32, 128)
        self.register_buffer('role_index', torch.tensor([0, 1] + [2]*8), persistent=False)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(128, 4, dim_feedforward=256, dropout=0.,
                                       activation='gelu', batch_first=True, norm_first=True)
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(128)
        self.head = nn.Sequential(nn.Linear(11*128, 512), nn.SiLU(),
                                  nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 10*7))

    def forward(self, slots, state32):
        if slots.ndim != 3 or slots.shape[1:] != (10, 13) or state32.shape != (len(slots), 32):
            raise ValueError('Expected Bx10x13 SG slots and Bx32 normalized/padded proprio')
        geometry = self.slot_encoder(slots) + self.roles(self.role_index)[None]
        x = torch.cat([geometry, self.state_proj(state32)[:, None]], dim=1)
        # All 11 tokens are real positions, including SG's fixed null slots.
        # Bidirectional spatial attention; no observation history or time IDs.
        for layer in self.layers:
            x = layer(x)
        return self.head(self.norm(x).flatten(1)).reshape(-1, 10, 7)


def masked_mse(pred, target, pads):
    valid = ~pads
    return ((pred-target).square()*valid[:, :, None]).sum((1, 2)) / (valid.sum(1)*7)
