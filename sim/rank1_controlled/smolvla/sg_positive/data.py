"""Only the sealed 12 training episodes; uniform episode/anchor sampling."""
from pathlib import Path
import numpy as np
import torch

from .core import read
from ..sg_probe.structured_flow import Condition


class TrainingData:
    def __init__(self, bundle, device):
        bundle = Path(bundle)
        self.rows = read(bundle/'data/training_manifest.json')['rows']
        if len(self.rows) != 12 or {r['family'] for r in self.rows} != {'layout_000000'}:
            raise RuntimeError('Only the original 12 layout_000000 demonstrations may train this arm')
        self.lengths = torch.tensor([r['anchors'] for r in self.rows])
        self.offsets = torch.cat((torch.zeros(1, dtype=torch.long), self.lengths.cumsum(0)[:-1]))
        self.device = torch.device(device)
        native = read(bundle/'data/input_contract.json')
        parts = {k: [] for k in ('slots', 'state32', 'action', 'action_is_pad')}
        with np.load(bundle/'data/train_interface.npz', allow_pickle=False) as f:
            for row in self.rows:
                n = row['anchors']
                for key in parts:
                    a = f[row['key']+'_'+key].copy()
                    if len(a) != n:
                        raise RuntimeError('Episode/anchor mismatch')
                    parts[key].append(a)
        values = {k: np.concatenate(v) for k, v in parts.items()}
        if len(values['slots']) != 475:
            raise RuntimeError('Expected the fixed 475 anchors')
        actions = np.zeros((475, 10, 32), np.float32)
        actions[..., :7] = (values['action'] - np.asarray(native['action_mean'], np.float32)) / (
            np.asarray(native['action_std'], np.float32) + np.float32(native['normalizer_epsilon']))
        self.values = {k: torch.from_numpy(v).to(self.device) for k, v in values.items()}
        self.actions32 = torch.from_numpy(actions).to(self.device)
        if not all(torch.isfinite(v).all() for v in self.values.values()) or self.values['action_is_pad'].all(1).any():
            raise RuntimeError('Invalid training arrays')

    def indices(self, generator):
        # Same episode order and 12 x 8 independent uniform draws as dense 002.
        within = (torch.rand((12, 8), generator=generator)*self.lengths[:, None]).long()
        return (within+self.offsets[:, None]).reshape(-1)

    def batch(self, indices):
        index = indices.to(self.device)
        condition = Condition(self.values['slots'].index_select(0, index), self.values['state32'].index_select(0, index))
        return condition, self.actions32.index_select(0, index), self.values['action_is_pad'].index_select(0, index)
