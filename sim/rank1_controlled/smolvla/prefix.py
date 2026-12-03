"""CPU-testable prefix prototype; never loads a pretrained model.

Runtime integration must pass the SAME tuple to native training and sampling.
Only 8 real proprio channels use native normalization/padding/state_proj.
"""
import torch
from torch import nn


class NumericPrefix(nn.Module):
    def __init__(self, state_proj):
        super().__init__()
        if state_proj.in_features != 32 or state_proj.out_features != 960:
            raise ValueError('Expected the audited 32 -> 960 native state projection')
        self.state_proj = state_proj
        self.slot_encoder = nn.Sequential(nn.Linear(13, 128), nn.GELU(), nn.Linear(128, 960))
        self.roles = nn.Embedding(3, 960)  # target, destination, surrounding geometry
        nn.init.normal_(self.roles.weight, std=.02)
        self.register_buffer('role_index', torch.tensor([0, 1] + [2]*8), persistent=False)

    def forward(self, slots, state32):
        if slots.ndim != 3 or tuple(slots.shape[1:]) != (10, 13):
            raise ValueError('Expected B x 10 x 13 explicit numeric slots')
        if state32.shape != (slots.shape[0], 32):
            raise ValueError('Expected B x 32 normalized/padded proprioception')
        if not torch.isfinite(slots).all() or not torch.isfinite(state32).all() or torch.any(state32[:, 8:] != 0):
            raise ValueError('Nonfinite data or extra information in proprio padding')
        numeric = self.slot_encoder(slots) + self.roles(self.role_index)[None]
        state = self.state_proj(state32)[:, None]
        embeddings = torch.cat([numeric, state], dim=1)
        # Constant null tokens for invalid slots. No arm-dependent padding mask.
        pad_mask = torch.ones(slots.shape[0], 11, dtype=torch.bool, device=slots.device)
        attention_flags = torch.zeros_like(pad_mask)
        attention_flags[:, -1] = True  # state can read all numeric slots
        return embeddings, pad_mask, attention_flags


def proposed_attention_mask(pad_mask, attention_flags):
    """Local specification; runtime must compare to pinned make_att_2d_masks."""
    blocks = attention_flags.cumsum(dim=1)
    return ((blocks[:, :, None] >= blocks[:, None, :])
            & pad_mask[:, :, None] & pad_mask[:, None, :])


def initialize_prefix(state_proj, seed=2017):
    """Construct new parameters on CPU without advancing the policy RNG.

    The full runtime must explicitly move the complete module to its device
    afterwards. The existing state projection is reused, never reinitialized.
    """
    if state_proj.weight.device.type != 'cpu':
        raise ValueError('Initialize before moving the full receiver to GPU')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return NumericPrefix(state_proj)
