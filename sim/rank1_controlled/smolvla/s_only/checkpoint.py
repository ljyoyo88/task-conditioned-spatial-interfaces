"""Two atomic checkpoint slots, complete optimizer/RNG/budget restoration."""
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from .core import read, sha, atomic_json


def cpu_tree(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list): return [cpu_tree(v) for v in value]
    if isinstance(value, tuple): return tuple(cpu_tree(v) for v in value)
    return value


def rng_state(generator):
    n = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [n[0], n[1].tolist(), n[2], n[3], n[4]],
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'sampler': generator.get_state()}


def restore_rng(state, generator):
    random.setstate(state['python'])
    n = state['numpy']; np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'])
    if state['cuda']: torch.cuda.set_rng_state_all(state['cuda'])
    generator.set_state(state['sampler'])


def valid_slots(directory, binding):
    valid = []
    for index in (0, 1):
        path = Path(directory)/f'slot{index}.pt'
        meta = path.with_suffix('.json')
        if path.exists() and meta.exists():
            m = read(meta)
            if m['binding'] == binding and sha(path) == m['sha256']:
                valid.append((m['sequence'], path, m))
    return sorted(valid, key=lambda row: row[0])


def save(directory, model, optimizer, generator, *, step, wall_seconds, binding, microbatch, sequence):
    tick = time.monotonic()
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    path = directory/f'slot{sequence%2}.pt'
    payload = {'model': cpu_tree(model.state_dict()), 'optimizer': cpu_tree(optimizer.state_dict()),
               'rng': rng_state(generator), 'step': step, 'wall_seconds': wall_seconds,
               'binding': binding, 'microbatch': microbatch, 'sequence': sequence}
    temporary = path.with_suffix('.pt.pending')
    with temporary.open('wb') as f:
        torch.save(payload, f); f.flush(); os.fsync(f.fileno())
    temporary.replace(path)
    meta = {'step': step, 'sequence': sequence, 'binding': binding, 'sha256': sha(path),
            'microbatch': microbatch, 'wall_seconds': wall_seconds,
            'save_seconds': time.monotonic()-tick}
    atomic_json(path.with_suffix('.json'), meta)
    return meta


def load_latest(directory, model, optimizer, generator, binding):
    choices = valid_slots(directory, binding)
    if not choices: raise RuntimeError('No intact checkpoint for this preparation')
    _, path, meta = choices[-1]
    payload = torch.load(path, map_location='cpu', weights_only=True)
    assert payload['binding'] == binding
    model.load_state_dict(payload['model'], strict=True)
    optimizer.load_state_dict(payload['optimizer'])
    restore_rng(payload['rng'], generator)
    return payload, meta
