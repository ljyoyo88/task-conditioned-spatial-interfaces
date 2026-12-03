"""Unchanged sampler and labels; one independent G per episode per update."""
from pathlib import Path
import numpy as np
import torch
from ..sg_positive.data import TrainingData as SGTrainingData
from ..sg_probe.structured_flow import Condition
from .conditioning import DonorBank, replace_g


class TrainingData(SGTrainingData):
    def __init__(self, bundle, device):
        super().__init__(bundle, device)
        self.bank = DonorBank(bundle)
        with np.load(Path(bundle)/'shuffle/training_donors.npz', allow_pickle=False) as f:
            self.schedule = f['choices'].copy()
        self.pools = [self.bank.pools[row['target']] for row in self.rows]
        # No torch or global NumPy RNG calls: original sampling/noise/time are preserved.
        self.bank_tensor = torch.from_numpy(np.stack([self.bank.arrays[f'e{i:03d}'] for i in range(12)])).to(device)
        self.step = None
        self.last_donor_ids = None

    def set_update(self, step):
        if not 0 <= step < len(self.schedule):
            raise ValueError('Update outside sealed donor schedule')
        self.step = step

    def batch(self, indices):
        if self.step is None:
            raise RuntimeError('The optimizer update must select its donor schedule row')
        condition, actions, pads = super().batch(indices)
        ids = [pool[int(choice)] for pool, choice in zip(self.pools, self.schedule[self.step], strict=True)]
        donors = torch.tensor([int(key[1:]) for key in ids], device=self.device).repeat_interleave(8)
        self.last_donor_ids = ids
        return Condition(replace_g(condition.slots, self.bank_tensor[donors]), condition.state32), actions, pads

