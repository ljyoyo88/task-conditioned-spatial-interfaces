"""Only replace normalized G; independent, precomputed PCG64 donor draws."""
from pathlib import Path
import hashlib
import numpy as np
from .core import read, sha


def replace_g(slots, donor):
    if tuple(slots.shape[-2:]) != (10, 13) or tuple(donor.shape[-2:]) != (8, 13):
        raise ValueError('Expected normalized 10x13 recipient and 8x13 donor')
    out = slots.copy() if isinstance(slots, np.ndarray) else slots.clone()
    out[..., 2:, :] = donor
    return out


def training_schedule(updates, seed=9017):
    # Identical stream to twelve scalar integers(0,6) draws per update.
    return np.random.Generator(np.random.PCG64(seed)).integers(0, 6, size=(updates, 12))


class DonorBank:
    def __init__(self, bundle):
        root = Path(bundle) / 'shuffle'
        self.manifest = read(root / 'donor_manifest.json')
        if sha(root / 'donor_bank.npz') != self.manifest['bank_sha256']:
            raise RuntimeError('Declared donor bank changed')
        self.entries = {row['donor_id']: row for row in self.manifest['entries']}
        self.arrays = {}
        with np.load(root / 'donor_bank.npz', allow_pickle=False) as f:
            for key, row in self.entries.items():
                a = f[row['array_key']].copy()
                if (a.dtype != np.float32 or a.shape != (8, 13) or
                        hashlib.sha256(a.tobytes()).hexdigest() != row['normalized_float32_array_sha256'] or
                        not np.isfinite(a).all() or not np.array_equal(a[:, 12], [1]*5+[0]*3) or a[5:].any()):
                    raise RuntimeError('Invalid declared G: ' + key)
                self.arrays[key] = a
        self.pools = {target: sorted(key for key, row in self.entries.items() if row['target'] == target)
                      for target in {row['target'] for row in self.entries.values()}}
        if len(self.entries) != 12 or any(len(p) != 6 for p in self.pools.values()):
            raise RuntimeError('Expected twelve donors, six per target')

    def require_target(self, donor, target):
        if self.entries[donor]['target'] != target:
            raise RuntimeError('Donor must belong to the requested target pool')


