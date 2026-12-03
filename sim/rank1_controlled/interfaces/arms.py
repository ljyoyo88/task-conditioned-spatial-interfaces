"""The three information arms, applied on top of the shared SG slot packing.

Slots are 10 x 13: two task slots (requested object, destination region) followed by
eight canonical scene slots (other objects and barrier pieces; five valid, three zero).

* ``SG``        keeps the scene slots.
* ``S``         zeroes the eight normalized scene slots, including their validity flag.
* ``SGshuffle`` replaces them with the normalized scene slots of a *different-scene*
                demonstration with the same requested object (a donor), so the input
                keeps realistic scene statistics but carries the wrong geometry.
"""
from __future__ import annotations

import numpy as np

from .slots import prepare

ARMS = ('S', 'SG', 'SGshuffle')
# Seeds of the donor draws used in the thesis runs.
TRAINING_DONOR_SEED = 9017
EVALUATION_DONOR_SEED = 11017


def replace_scene(slots, donor):
    """Swap the eight scene slots of normalized slots (..., 10, 13) for donor (..., 8, 13)."""
    if tuple(slots.shape[-2:]) != (10, 13) or tuple(donor.shape[-2:]) != (8, 13):
        raise ValueError('Expected normalized 10x13 recipient and 8x13 donor')
    out = slots.copy() if isinstance(slots, np.ndarray) else slots.clone()
    out[..., 2:, :] = donor
    return out


def ablate_scene(slots):
    """S arm: zero the eight normalized scene slots."""
    if tuple(slots.shape[-2:]) != (10, 13):
        raise ValueError('Expected normalized 10x13 slots')
    out = slots.copy() if isinstance(slots, np.ndarray) else slots.clone()
    out[..., 2:, :] = 0
    return out


def training_donor_schedule(updates, episodes_per_batch=12, donors_per_target=6, seed=TRAINING_DONOR_SEED):
    """For every update and training episode, the index of its donor within the same-target pool."""
    return np.random.Generator(np.random.PCG64(seed)).integers(
        0, donors_per_target, size=(updates, episodes_per_batch))


class DonorBank:
    """Donor scene slots: the first-anchor normalized scene slots of each training demonstration.

    ``slots_by_key`` maps an episode key to its normalized (anchors, 10, 13) slots;
    ``targets`` maps the same keys to the requested object.
    """

    def __init__(self, slots_by_key, targets):
        self.arrays = {key: np.asarray(slots_by_key[key][0, 2:], np.float32) for key in sorted(slots_by_key)}
        self.targets = dict(targets)
        self.pools = {t: sorted(k for k in self.arrays if self.targets[k] == t) for t in set(self.targets.values())}

    def donor(self, target, index):
        return self.pools[target][index]

    def draw_evaluation_donors(self, targets, seed=EVALUATION_DONOR_SEED):
        """Donor IDs for a sequence of evaluation cases, drawn in order with one PCG64 stream."""
        rng = np.random.Generator(np.random.PCG64(seed))
        return [self.pools[t][int(rng.integers(0, len(self.pools[t])))] for t in targets]


class Conditioner:
    """Packs simulator-derived SG inputs into one arm's model input (normalized slots + 32-D state)."""

    def __init__(self, arm, slot_stats, native_stats, bank=None):
        if arm not in ARMS:
            raise ValueError(f'Unknown arm {arm!r}')
        if arm == 'SGshuffle' and bank is None:
            raise ValueError('SGshuffle needs a DonorBank')
        self.arm, self.stats, self.native, self.bank = arm, slot_stats, native_stats, bank
        self.donor = None

    def set_donor(self, donor_id, target):
        if self.arm == 'SGshuffle':
            if self.bank.targets[donor_id] != target:
                raise ValueError('Donor must come from the requested object\'s pool')
            self.donor = donor_id

    def pack(self, inputs):
        packed = prepare(inputs, self.stats, self.native, arm='S' if self.arm == 'S' else 'SG')
        if self.arm == 'SGshuffle':
            if self.donor is None:
                raise ValueError('Call set_donor() before packing SGshuffle inputs')
            packed['slots'] = replace_scene(packed['slots'], self.bank.arrays[self.donor])
        return packed
