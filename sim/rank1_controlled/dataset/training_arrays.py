"""Convert recorded demonstrations into the policy training arrays.

For every demonstration, a decision anchor is placed every ``stride`` control steps.
At each anchor the SG slots are extracted from the recorded object poses and the
next ``horizon`` teacher actions become the label (padded at the episode end).
Slot normalization statistics are fitted on these training episodes only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..common import read_json, write_json
from ..interfaces.slots import extract, fit_slot_normalization, prepare


def episode_items(trajectory, snapshot, target, stride=10, horizon=10):
    """SG inputs, action chunks and padding masks at each anchor of one recorded episode."""
    import h5py
    with h5py.File(trajectory, 'r') as f:
        actions = f['actions'][:]
        proprio = f['observations/raw_proprio'][:]
        poses = f['evaluator/object_poses'][:]
        order = json.loads(f.attrs['object_order_evaluator_only'])
    steps = len(actions)
    if len(proprio) != steps+1 or len(poses) != steps+1:
        raise ValueError(f'{trajectory}: expected T actions and T+1 observations')
    anchors = np.arange(0, steps, stride)
    items, labels, pads = [], [], []
    for t in anchors:
        items.append(extract(snapshot, poses[t], proprio[t], target, order))
        n = min(horizon, steps-t)
        y, pad = np.zeros((horizon, 7), np.float32), np.ones(horizon, bool)
        y[:n], pad[:n] = actions[t:t+n], False
        labels.append(y)
        pads.append(pad)
    return items, np.asarray(labels), np.asarray(pads), anchors, steps


def build(episodes, native, out, stride=10, horizon=10):
    """Write ``train_interface.npz`` and ``manifest.json`` for a list of training episodes.

    Each episode is a dict with ``key``, ``trajectory`` (HDF5 path), ``snapshot`` (initial
    snapshot JSON path) and ``target``; any other fields are kept in the manifest.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, items_per_episode, arrays = [], [], {}
    for episode in episodes:
        items, labels, pads, anchors, steps = episode_items(
            episode['trajectory'], read_json(episode['snapshot']), episode['target'], stride, horizon)
        items_per_episode.append(items)
        arrays[episode['key']+'_action'] = labels
        arrays[episode['key']+'_action_is_pad'] = pads
        arrays[episode['key']+'_anchor_t'] = anchors
        rows.append({k: v for k, v in episode.items() if k not in ('trajectory', 'snapshot')}
                    | {'anchors': len(anchors), 'steps': steps})
    stats = fit_slot_normalization(items_per_episode)
    for row, items in zip(rows, items_per_episode, strict=True):
        packed = [prepare(x, stats, native) for x in items]
        arrays[row['key']+'_slots'] = np.stack([p['slots'] for p in packed])
        arrays[row['key']+'_state32'] = np.stack([p['state32'] for p in packed])
    np.savez_compressed(out/'train_interface.npz', **arrays)
    write_json(out/'manifest.json', {'episodes': rows, 'slot_normalization': stats,
                                     'anchor_stride': stride, 'action_horizon': horizon})
    return rows, stats
