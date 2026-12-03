"""Behaviour-cloning training for the S / SG / SGshuffle arms (deterministic CPU recipe).

Each update samples ``anchors_per_episode`` decision anchors from every training
demonstration (12 x 8 = 96 for the thesis data), predicts the next 10 actions and
minimises the padding-masked MSE in normalized action space.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from ..common import read_json
from ..interfaces.arms import ARMS, DonorBank, replace_scene, training_donor_schedule
from .model import SlotTransformer, masked_mse


def configure(threads=4):
    """Deterministic CPU execution, as used for every BC model in the thesis."""
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # Already fixed by an earlier call in this process.
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)


class TrainingSet:
    """Interface arrays of the training demonstrations (see ``dataset.training_arrays``)."""

    def __init__(self, data_dir, native):
        data_dir = Path(data_dir)
        self.rows = read_json(data_dir/'manifest.json')['episodes']
        with np.load(data_dir/'train_interface.npz') as f:
            values = {name: np.concatenate([f[r['key']+'_'+name] for r in self.rows])
                      for name in ('slots', 'state32', 'action', 'action_is_pad')}
            self.slots_by_key = {r['key']: f[r['key']+'_slots'] for r in self.rows}
        self.lengths = torch.tensor([r['anchors'] for r in self.rows])
        self.offsets = torch.cat([torch.zeros(1, dtype=torch.long), self.lengths.cumsum(0)[:-1]])
        self.slots = torch.from_numpy(values['slots'])
        self.state = torch.from_numpy(values['state32'])
        self.pads = torch.from_numpy(values['action_is_pad'])
        mean = torch.tensor(native['action_mean'], dtype=torch.float32)
        std = torch.tensor(native['action_std'], dtype=torch.float32)
        self.actions = (torch.from_numpy(values['action'])-mean)/(std+native['normalizer_epsilon'])
        if self.slots.shape[1:] != (10, 13) or self.state.shape[1:] != (32,):
            raise ValueError('Unexpected interface array shapes')

    def donor_bank(self):
        return DonorBank(self.slots_by_key, {r['key']: r['target'] for r in self.rows})

    def indices(self, generator, per_episode):
        within = (torch.rand((len(self.rows), per_episode), generator=generator)*self.lengths[:, None]).long()
        return (within+self.offsets[:, None]).reshape(-1)


class ArmBatches:
    """Applies one arm's input transform to sampled training batches."""

    def __init__(self, data, arm, updates, per_episode):
        if arm not in ARMS:
            raise ValueError(f'Unknown arm {arm!r}')
        self.data, self.arm, self.per_episode = data, arm, per_episode
        if arm == 'SGshuffle':
            bank = data.donor_bank()
            keys = [r['key'] for r in data.rows]
            self.bank_tensor = torch.from_numpy(np.stack([bank.arrays[k] for k in keys]))
            # Per training episode: row positions of its same-target donor pool.
            self.pools = np.array([[keys.index(k) for k in bank.pools[r['target']]] for r in data.rows])
            self.schedule = training_donor_schedule(updates, len(keys), self.pools.shape[1])

    def batch(self, idx, step):
        d = self.data
        slots, state, actions, pads = d.slots[idx], d.state[idx], d.actions[idx], d.pads[idx]
        if self.arm == 'S':
            slots = slots.clone()
            slots[:, 2:] = 0
        elif self.arm == 'SGshuffle':
            donors = self.pools[np.arange(len(d.rows)), self.schedule[step]]
            slots = replace_scene(slots, self.bank_tensor[torch.from_numpy(donors).repeat_interleave(self.per_episode)])
        return slots, state, actions, pads


def learning_rate(step, c):
    warm = min(1., step/c['warmup_updates'])
    decay = .5*(1+math.cos(math.pi*max(0, step-c['warmup_updates'])/(c['updates']-c['warmup_updates'])))
    return warm*(c['min_lr']+(c['peak_lr']-c['min_lr'])*decay)


def train(config, arm, seed, out, updates=None, log=print):
    """Train one model and write ``final.pt`` and ``metrics.jsonl`` to ``out``.

    ``updates`` may shorten a run (e.g. for smoke tests) without changing the
    learning-rate schedule, which always follows ``config['training']['updates']``.
    """
    c = config['training']
    native = read_json(config['native_normalization'])
    data = TrainingSet(config['data'], native)
    total = c['updates'] if updates is None else updates
    batches = ArmBatches(data, arm, c['updates'], c['anchors_per_episode'])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    model = SlotTransformer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['peak_lr'], betas=tuple(c['betas']),
                                  weight_decay=c['weight_decay'])
    generator = torch.Generator().manual_seed(c['sampler_seed_offset']+seed)
    started = time.monotonic()
    with (out/'metrics.jsonl').open('x') as metrics:
        for step in range(1, total+1):
            lr = learning_rate(step, c)
            for group in optimizer.param_groups:
                group['lr'] = lr
            model.train()
            optimizer.zero_grad(set_to_none=True)
            slots, state, actions, pads = batches.batch(data.indices(generator, c['anchors_per_episode']), step-1)
            loss = masked_mse(model(slots, state), actions, pads).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), c['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % c['log_every'] == 0 or step == total:
                row = {'arm': arm, 'seed': seed, 'update': step, 'loss': float(loss.detach()), 'lr': lr,
                       'gradient_norm': float(norm), 'seconds': time.monotonic()-started}
                metrics.write(json.dumps(row)+'\n')
                log(json.dumps(row))
    torch.save({'arm': arm, 'seed': seed, 'step': total, 'model': model.state_dict()}, out/'final.pt')
    return model
