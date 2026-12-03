"""SG slot interface: 2 task slots + 8 canonical scene slots (10 x 13) and 8-D proprio.

Only the adapter binds names to roles. The receiver gets three numeric arrays.
This schema deliberately does not reuse BC's 109D history-augmented feature.
"""
from __future__ import annotations

import numpy as np

OBJECTS = ('alphabet_soup_1', 'cream_cheese_1', 'basket_1', 'milk_1', 'salad_dressing_1')
FIXTURES = ('transport_barrier_left', 'transport_barrier_right')
BASE = np.array([-.6, 0., 0.])
KEYS = {'task_slots', 'scene_slots', 'raw_proprio'}
SCALED = np.array([0, 1, 2, 9, 10, 11])


def array(value, shape):
    x = np.asarray(value, dtype=np.float64)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f'Expected finite {shape}, got {x.shape}')
    return x


def rotation(value):
    r = np.asarray(value, dtype=np.float64).reshape(3, 3)
    if not np.isfinite(r).all() or not np.allclose(r.T @ r, np.eye(3), atol=1e-7, rtol=0):
        raise ValueError('Invalid rotation matrix')
    if not np.isclose(np.linalg.det(r), 1., atol=1e-7, rtol=0):
        raise ValueError('Rotation must be right handed')
    return r


def slot(position, r, local_center, extent):
    r = rotation(r)
    extent = array(extent, (3,))
    if np.any(extent <= 0):
        raise ValueError('Extents must be positive full local lengths')
    return np.r_[array(position, (3,)) + r @ array(local_center, (3,)) - BASE,
                 r[:, :2].T.reshape(6), extent, 1.]


def canonical_scene(slots):
    """Lexicographic numeric content order; exact ties have identical rows.

    No quantization, IDs, temporal tracking or original list index is returned.
    Near ties may exchange positions; this is not a continuity guarantee.
    """
    x = np.asarray(slots, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 13 or len(x) > 8 or not np.isfinite(x).all():
        raise ValueError('At most eight finite 13D scene slots; never truncate')
    if not np.all(x[:, 12] == 1):
        raise ValueError('Pass only valid slots to canonical_scene')
    x = x.copy()
    x[x == 0] = 0.  # Canonical positive zero, including tie keys.
    order = sorted(range(len(x)), key=lambda i: tuple(x[i]))
    out = np.zeros((8, 13), dtype=np.float64)
    out[:len(x)] = x[order]
    return out


def extract(snapshot, poses, raw_proprio, target, object_order=OBJECTS):
    """Current poses only; snapshot supplies rigid local geometry/calibration.

    The snapshot's initial basket pose is used ONLY to recover the rigid
    destination-site transform; its current pose always comes from poses[t].
    """
    if target not in OBJECTS[:2] or tuple(sorted(object_order)) != tuple(sorted(OBJECTS)):
        raise ValueError('Unexpected object inventory or role binding')
    invariant = snapshot['invariant']
    np.testing.assert_allclose(invariant['robot_base_position'], BASE, atol=1e-12, rtol=0)
    np.testing.assert_allclose(rotation(invariant['robot_base_rotation']), np.eye(3), atol=1e-12, rtol=0)
    poses = array(poses, (5, 12))
    by_name = dict(zip(object_order, poses, strict=True))
    objects = snapshot['objects']

    def object_slot(name):
        box = objects[name]['collision']
        pose = by_name[name]
        return slot(pose[:3], pose[3:], box['local_center'], box['extent'])

    initial_basket = objects['basket_1']
    r0 = rotation(initial_basket['world_rotation'])
    p0 = array(initial_basket['root_world_position'], (3,))
    dest = invariant['destination_region']
    local = r0.T @ (array(dest['world_center'], (3,)) - p0)
    local_r = r0.T @ rotation(dest['world_rotation'])
    basket = by_name['basket_1']
    rb = rotation(basket[3:])
    destination = slot(basket[:3] + rb @ local, rb @ local_r, np.zeros(3),
                       array(dest['local_half_size'], (3,)) * 2)
    # Names stay adapter-side; canonical_scene removes list/identity ordering.
    g = [object_slot(n) for n in OBJECTS if n not in (target, 'basket_1')]
    fixtures = snapshot['fixtures']
    if sorted(b['name'] for b in fixtures) != sorted(FIXTURES):
        raise ValueError('Schema v1 requires exactly the two fixed barriers')
    g += [slot(b['center'], b['rotation'], np.zeros(3), array(b['half_size'], (3,)) * 2)
          for b in fixtures]
    result = {'task_slots': np.stack([object_slot(target), destination]),
              'scene_slots': canonical_scene(g), 'raw_proprio': array(raw_proprio, (8,)).copy()}
    validate(result)
    return result


def validate(inputs):
    if set(inputs) != KEYS:
        raise ValueError(f'Receiver accepts only {sorted(KEYS)}')
    task = array(inputs['task_slots'], (2, 13))
    scene = array(inputs['scene_slots'], (8, 13))
    array(inputs['raw_proprio'], (8,))
    if not np.all(task[:, 12] == 1) or not np.array_equal(scene[:, 12], [1]*5 + [0]*3):
        raise ValueError('Schema v1 requires two task and five valid scene slots')
    if np.any(scene[5:] != 0):
        raise ValueError('Invalid slots must be all zero')
    for row in np.concatenate([task, scene[:5]]):
        u, v = row[3:6], row[6:9]
        rotation(np.column_stack([u, v, np.cross(u, v)]))
        if np.any(row[9:12] <= 0):
            raise ValueError('Nonpositive extent')
    if not np.array_equal(scene, canonical_scene(scene[:5])):
        raise ValueError('Scene slots must use content order')


def fit_slot_normalization(episodes):
    """Equal episode weight; within each episode equal anchors and valid slots.

    Callers must enforce train membership. Rotations and validity are identity.
    """
    means, squares = [], []
    for episode in episodes:
        for item in episode:
            validate(item)
        x = np.concatenate([np.concatenate([d['task_slots'], d['scene_slots'][:5]]) for d in episode])
        means.append(x.mean(0))
        squares.append((x*x).mean(0))
    mean, std = np.zeros(13), np.ones(13)
    m = np.mean(means, axis=0)
    var = np.maximum(np.mean(squares, axis=0) - m*m, 0.)
    mean[SCALED] = m[SCALED]
    std[SCALED] = np.sqrt(var[SCALED]).clip(.01)
    return {'mean': mean.astype(np.float32).tolist(), 'std': std.astype(np.float32).tolist(),
            'scope': '12 layout_000000 training episodes; equal episode/anchor/valid-slot weights',
            'scaled_channels': SCALED.tolist(), 'std_floor_m': .01}


def prepare(inputs, stats, native, arm='SG'):
    """The same deterministic packer is required at training and each replan."""
    validate(inputs)
    if arm not in ('SG', 'S'):
        raise ValueError('No shuffle donor rule has been frozen for this one-family pilot')
    slots = np.concatenate([inputs['task_slots'], inputs['scene_slots']]).astype(np.float32)
    valid = slots[:, 12] == 1
    mean = np.asarray(stats['mean'], np.float32)
    std = np.asarray(stats['std'], np.float32)
    if mean.shape != (13,) or std.shape != (13,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError('Invalid slot statistics')
    slots = (slots - mean) / std
    slots[~valid] = 0  # Do not turn padding into normalized pseudo-geometry.
    if arm == 'S':
        slots[2:] = 0  # Including validity, AFTER normalization, identical masks.
    p = inputs['raw_proprio'].astype(np.float32)
    state = np.zeros(32, dtype=np.float32)
    state[:8] = (p - np.asarray(native['state_mean'], np.float32)) / (
        np.asarray(native['state_std'], np.float32) + np.float32(native['normalizer_epsilon']))
    return {'slots': slots, 'state32': state}


class GeometryAdapter:
    def __init__(self, snapshot, target):
        self.snapshot, self.target = snapshot, target

    def from_record(self, poses, proprio, order=OBJECTS):
        return extract(self.snapshot, poses, proprio, self.target, order)

    def from_runtime(self, runtime):
        from ..scene.runtime import raw_proprio
        sim, domain = runtime.env.sim, runtime.domain
        # Current body transforms only. No scorer frame, contact, qvel, phase or history.
        poses = np.stack([np.r_[sim.data.body_xpos[domain.obj_body_id[n]],
                                    sim.data.body_xmat[domain.obj_body_id[n]]] for n in OBJECTS])
        return self.from_record(poses, raw_proprio(runtime))
