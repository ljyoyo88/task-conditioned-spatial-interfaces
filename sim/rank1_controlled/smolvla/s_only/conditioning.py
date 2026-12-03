"""S-only information boundary, after the unchanged shared normalization."""
import numpy as np
from ...interfaces.slots import prepare as shared_prepare, canonical_scene


def ablate_slots(slots):
    if tuple(slots.shape[-2:]) != (10, 13):
        raise ValueError('Expected normalized 10 x 13 slots')
    out = slots.copy() if isinstance(slots, np.ndarray) else slots.clone()
    out[..., 2:, :] = 0
    return out


def prepare(inputs, stats, native):
    return shared_prepare(inputs, stats, native, arm='S')


def changed_geometry(inputs):
    """Fixed finite G perturbation for an invariance check; never a training arm."""
    changed = {k: np.asarray(v).copy() for k, v in inputs.items()}
    valid = changed['scene_slots'][:5].copy()
    valid[:, :3] += np.array([.17, -.11, .09])
    valid[:, 9:12] *= 1.1
    changed['scene_slots'] = canonical_scene(valid)
    return changed
