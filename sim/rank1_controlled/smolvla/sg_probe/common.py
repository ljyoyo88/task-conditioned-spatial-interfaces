"""Experiment accounting and diagnostics; no model loading or execution on import."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

PACKAGE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.pending')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def save_torch(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.pending')
    torch.save(value, temporary)
    temporary.replace(path)
    return sha(path)


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu(v) for v in value)
    return value


def same_bits(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    # expand(1) can have stride 0 while is_contiguous() is True. An explicit
    # flat allocation makes dtype-reinterpretation valid for that native time tensor.
    a = torch.empty(actual.numel(), dtype=actual.dtype, device=actual.device).copy_(actual.reshape(-1))
    b = torch.empty(expected.numel(), dtype=expected.dtype, device=expected.device).copy_(expected.reshape(-1))
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


class BudgetExpired(RuntimeError):
    pass


class Budget:
    def __init__(self, started, seconds=1800, clock=time.monotonic):
        self.started, self.seconds, self.clock = started, seconds, clock
        self.stop_requested = False

    @property
    def elapsed(self):
        return self.clock() - self.started

    @property
    def remaining(self):
        return self.seconds - self.elapsed

    def check(self, reserve=0):
        if self.stop_requested or self.remaining <= reserve:
            raise BudgetExpired('Stop requested or the single-run wall budget is exhausted')


def tensor_stats(tensor):
    if tensor is None:
        return {'present': False, 'finite': None, 'nonzero': False, 'l2': None, 'max_abs': None}
    value = tensor.detach().float()
    finite = bool(torch.isfinite(value).all())
    return {'present': True, 'finite': finite, 'nonzero': bool(value.count_nonzero()),
            'l2': float(torch.linalg.vector_norm(value.double())) if finite else None,
            'max_abs': float(value.abs().max()) if finite and value.numel() else None}


def parameter_hash(named):
    digest = hashlib.sha256()
    for name, tensor in named:
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class Checks:
    """Persist a failed comparison and its complete small tensor evidence before raising."""
    def __init__(self, out, budget, *, collect_cross_path=False):
        self.out, self.budget = Path(out), budget
        self.collect_cross_path = collect_cross_path
        self.rows = []

    def compare(self, name, actual, expected, *, atol=0., rtol=0., cross_path=False, evidence=None,
                numerical_budget=None):
        if numerical_budget is not None and not cross_path:
            raise ValueError('A cross-path numerical budget cannot relax a same-path comparison')
        self.budget.check()
        actual, expected = cpu(actual), cpu(expected)
        shape_ok = actual.shape == expected.shape
        dtype_ok = actual.dtype == expected.dtype
        finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
        exact = same_bits(actual, expected)
        passed = shape_ok and dtype_ok and finite and (
            exact if atol == rtol == 0 else torch.allclose(actual, expected, atol=atol, rtol=rtol))
        delta = (actual.double() - expected.double()).abs() if shape_ok else None
        row = {'name': name, 'pass': bool(passed), 'exact': exact, 'atol': atol, 'rtol': rtol,
               'comparison_kind': 'cross_path' if cross_path else 'equivalence',
               'actual_shape': list(actual.shape), 'expected_shape': list(expected.shape),
               'actual_dtype': str(actual.dtype), 'expected_dtype': str(expected.dtype),
               'finite': finite, 'max_abs_error': float(delta.max()) if shape_ok and finite else None}
        if cross_path and shape_ok and finite:
            allowed = atol + rtol * expected.double().abs()
            violations = delta > allowed
            reference_norm = float(torch.linalg.vector_norm(expected.double()))
            row.update(num_elements=actual.numel(), exceeded_elements=int(violations.sum()),
                       rms_error=float(delta.square().mean().sqrt()),
                       relative_l2_error=float(torch.linalg.vector_norm(delta))/reference_norm if reference_norm else None,
                       max_excess=float((delta-allowed).clamp_min(0).max()),
                       first_exceeded_indices=violations.nonzero()[:16].tolist())
            if numerical_budget is not None:
                reference_max = float(expected.double().abs().max())
                reference_rms = float(expected.double().square().mean().sqrt())
                max_limit = numerical_budget['absolute_floor'] + numerical_budget['max_scaled_error'] * max(1., reference_max)
                rms_limit = numerical_budget['absolute_floor'] + numerical_budget['relative_rms_error'] * reference_rms
                legacy_pass = bool(passed)
                passed = dtype_ok and row['max_abs_error'] <= max_limit and row['rms_error'] <= rms_limit
                row.update(pass_under_original_tolerance=legacy_pass,
                           numerical_budget=numerical_budget, reference_max_abs=reference_max,
                           reference_rms=reference_rms, max_abs_limit=max_limit, rms_limit=rms_limit,
                           **{'pass': bool(passed)})
        self.rows.append(row)
        if not passed:
            # Only the separate zero-update audit may collect numerical disagreements.
            # Shape/dtype/nonfinite failures and all same-path failures remain fatal.
            deferred = self.collect_cross_path and cross_path and shape_ok and dtype_ok and finite
            filename = f'cross_path_mismatch_{len(self.rows):04d}.pt' if deferred else 'failed_comparison.pt'
            row.update(deferred_for_diagnosis=bool(deferred), evidence_file=filename)
            save_torch(self.out/filename, {'name': name, 'actual': actual, 'expected': expected,
                                         'comparison': row, 'replay': cpu(evidence)})
            atomic_json(self.out/'G0_comparisons.json', self.rows)
            if not deferred:
                raise AssertionError(f'G0 comparison failed: {name}; max error={row["max_abs_error"]}')
        return row

    def require(self, name, predicate, **details):
        self.budget.check()
        row = {'name': name, 'pass': bool(predicate), **details}
        self.rows.append(row)
        if not predicate:
            atomic_json(self.out/'G0_comparisons.json', self.rows)
            raise AssertionError(f'G0 check failed: {name}')

    def flush(self):
        atomic_json(self.out/'G0_comparisons.json', self.rows)


def rng_state(device):
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'cpu': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state(device) if torch.device(device).type == 'cuda' else None}


class NativeNoiseStream:
    """Both native samplers' streams; Beta time consumes CPU RNG even on CUDA."""
    def __init__(self, seed, device):
        self.device = torch.device(device)
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(seed)
            self.state = {'cpu': torch.get_rng_state(),
                          'cuda': torch.cuda.get_rng_state(self.device) if devices else None}

    @contextmanager
    def activate(self):
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(self.state['cpu'])
            if devices:
                torch.cuda.set_rng_state(self.state['cuda'], self.device)
            try:
                yield
            finally:
                self.state = {'cpu': torch.get_rng_state(),
                              'cuda': torch.cuda.get_rng_state(self.device) if devices else None}

    def draw(self, flow, batch=24, *, include_time=True):
        with self.activate():
            noise = flow.sample_noise((batch, 10, 32), self.device)
            timestep = flow.sample_time(batch, self.device) if include_time else None
        return noise, timestep


def learning_rate(step, config):
    # Exactly the first 1,000 steps of 002's 12,000-step schedule.
    if step < config['warmup_updates']:
        return config['learning_rate'] * (step + 1) / config['warmup_updates']
    fraction = (step - config['warmup_updates']) / (12000 - config['warmup_updates'])
    return config['final_learning_rate'] + .5 * (config['learning_rate'] - config['final_learning_rate']) * (
        1 + math.cos(math.pi * fraction))


def loss_summary(losses, pads, cells):
    """Equal anchor/draw weighting, matching masked_loss, including short final chunks."""
    # losses: draws, anchors, time, 32 channels
    valid = (~pads).to(losses.dtype)
    per_channel = (losses[..., :7] * valid[None, :, :, None]).sum(2) / valid.sum(1)[None, :, None]
    per_anchor = per_channel.mean((0, 2))
    return {'overall': float(per_anchor.mean()), 'per_channel': per_channel.mean((0, 1)).tolist(),
            'per_anchor': per_anchor.tolist(),
            'per_cell': {cell: float(per_anchor[[i for i, c in enumerate(cells) if c == cell]].mean())
                         for cell in dict.fromkeys(cells)}}


def overfit_gate(initial, final, config, completed, endpoint_complete):
    # Numerically null denominators are reported, never turned into a PASS.
    floor = 1e-12
    ratios = {'overall': None if initial['overall'] <= floor else final['overall']/initial['overall'],
              'per_cell': {k: None if v <= floor else final['per_cell'][k]/v
                           for k, v in initial['per_cell'].items()}}
    complete = completed == config['max_optimizer_updates'] and endpoint_complete
    meaningful = ratios['overall'] is not None and all(v is not None for v in ratios['per_cell'].values())
    passed = complete and meaningful and ratios['overall'] <= config['loss_ratio_gate_overall'] and all(
        v <= config['loss_ratio_gate_each_cell'] for v in ratios['per_cell'].values())
    return {'status': 'PASS' if passed else ('INCOMPLETE' if not complete else 'NOT_MET'),
            'ratios': ratios, 'ratio_zero_floor': floor, 'initial': initial, 'final': final}
