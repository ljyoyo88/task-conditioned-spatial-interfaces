"""Disposable qualification on the actual A100: zero policy steps, four updates."""
from pathlib import Path
import time
import numpy as np
import torch

from .core import PACKAGE, atomic_json, bindings, config, phase_budget, read, verify


def hardware(c):
    props = torch.cuda.get_device_properties(0)
    return {'name': props.name, 'total_memory_bytes': props.total_memory,
            'free_memory_bytes': torch.cuda.mem_get_info()[0]}


def simulator_versions():
    import importlib.metadata
    expected = read(PACKAGE/'simulator-lock.json')['packages']
    actual = {k: importlib.metadata.version(k) for k in expected}
    if actual != expected:
        raise RuntimeError(f'Simulator versions differ from the existing pinned runtime: {actual}')
    return actual


def numeric_parity(runtime, data):
    from lerobot.processor.normalize_processor import NormalizerProcessorStep
    steps = [s for s in runtime.pre.steps if isinstance(s, NormalizerProcessorStep)]
    if len(steps) != 1:
        raise RuntimeError('Expected the pinned single native normalizer')
    normalizer = steps[0]
    with np.load(runtime.bundle/'data/train_raw_state.npz', allow_pickle=False) as f:
        state = torch.from_numpy(f['state'].copy()).to(runtime.device)
    expected_state = normalizer._normalize_observation({'observation.state': state}, inverse=False)['observation.state']
    expected_action = normalizer._normalize_action(data.values['action'], inverse=False)
    torch.testing.assert_close(data.values['state32'][:, :8], expected_state, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(data.actions32[..., :7], expected_action, atol=1e-6, rtol=1e-5)
    if data.actions32[..., 7:].count_nonzero() or data.values['state32'][:, 8:].count_nonzero():
        raise RuntimeError('Native padding must stay zero')
    return {'anchors': 475, 'state_and_action_native_parity': True, 'padding_zero': True}


def live_parity(bundle, runtime, budget, out):
    from .evaluate import open_scene
    from .adapter import GeometryAdapter
    from .conditioning import prepare, ablate_slots
    case = read(bundle/'evaluation_plan.json')[0]
    atomic_json(out/'scene_ledger.json', {'startup_attempts': 1, 'policy_steps': 0, 'case': case})
    env = None
    try:
        budget.check()
        env, snap, _ = open_scene(bundle, case)
        atomic_json(out/'simulator_runtime.json', env.fingerprint())
        inputs = GeometryAdapter(snap, case['target']).from_runtime(env)
        with np.load(bundle/'data/preflight_initial.npz', allow_pickle=False) as f:
            for k, value in inputs.items():
                np.testing.assert_allclose(value, f[k], atol=1e-9, rtol=0)
        packed = prepare(inputs, runtime.stats, runtime.contract)
        with np.load(bundle/'data/train_interface.npz', allow_pickle=False) as f:
            for k, value in packed.items():
                expected = f['e000_'+k][0].copy()
                if k == 'slots':
                    expected = ablate_slots(expected)
                np.testing.assert_allclose(value, expected, atol=1e-6, rtol=1e-5)
        a, debug = runtime.predict(inputs)
        runtime.reset()
        b, repeat = runtime.predict(inputs)
        if a.tobytes() != b.tobytes() or debug != repeat:
            raise RuntimeError('Reset must reproduce the initial live numeric prediction')
        atomic_json(out/'live_parity.json', {'status': 'PASS', 'startup_attempts': 1, 'policy_steps': 0,
                                            'input_keys': sorted(inputs), 'exact_prediction_repeat': True})
    finally:
        if env is not None:
            env.close()


def execute(bundle, out, started):
    from .runtime import Receiver, configure
    from .data import TrainingData
    from .engine import update, optimizer_for
    from .checkpoint import save, load_latest
    from ..sg_probe.common import parameter_hash
    from ..sg_probe.gates import make_banks, g0, g1
    bundle, out = Path(bundle), Path(out)
    c, binding = config(), bindings(bundle)
    budget = phase_budget(started, c['max_preflight_seconds'])
    verify(bundle); configure()
    gpu = hardware(c)
    load_started = time.monotonic()
    runtime = Receiver(bundle, out, c, budget)
    banks = make_banks(runtime)
    runtime.initialize_encoder()
    setup_seconds = time.monotonic()-load_started
    initial = parameter_hash(runtime.model.named_parameters())
    frozen = runtime.frozen_hash()
    print('Preflight: G0/G1, unchanged probe003 policy and original weights', flush=True)
    qualification = {'G0': g0(runtime, banks), 'G1': g1(runtime, banks)}
    data = TrainingData(bundle, runtime.device)
    parity = numeric_parity(runtime, data)
    live_parity(bundle, runtime, budget, out)
    from .checks import information_checks
    information = information_checks(runtime, data)
    optimizer = optimizer_for(runtime)
    generator = torch.Generator().manual_seed(c['sampler_seed'])
    rows = []
    for step in range(c['max_preflight_updates']):
        atomic_json(out/'ledger.json', {'active': True, 'updates_started': step+1,
                                       'completed_updates': step, 'formal_updates': 0})
        tick = time.monotonic()
        row = update(runtime, data, optimizer, generator, step, audit=step in (0, 3))
        rows.append({'seconds': time.monotonic()-tick, **row})
        atomic_json(out/'ledger.json', {'active': False, 'updates_started': step+1,
                                       'completed_updates': step+1, 'formal_updates': 0})
    meta = save(out/'discarded_checkpoints', runtime.model, optimizer, generator, step=4,
                wall_seconds=budget.elapsed, binding=binding, microbatch=96, sequence=0)
    trained_hash = parameter_hash(runtime.model.named_parameters())
    payload, _ = load_latest(out/'discarded_checkpoints', runtime.model, optimizer, generator, binding)
    if trained_hash != parameter_hash(runtime.model.named_parameters()) or payload['step'] != 4:
        raise RuntimeError('Full checkpoint reload changed parameters')
    if runtime.frozen_hash() != frozen:
        raise RuntimeError('Preflight modified frozen parameters')
    # Include optimizer allocation, final full checkpoint and all scheduled saves.
    update_seconds = max(r['seconds'] for r in rows[1:])
    save_seconds = meta['save_seconds']
    saves = max(c['max_updates']/c['checkpoint_every_updates'],
                c['max_training_seconds']/c['checkpoint_every_seconds'])+3
    estimated = (setup_seconds + c['max_updates']*update_seconds + saves*save_seconds
                 + c['save_reserve_seconds'])*c['throughput_margin']
    result = {'status': 'PASS' if estimated <= c['max_training_seconds'] else 'THROUGHPUT_GATE_FAILED',
              'binding': binding, 'hardware': gpu, 'qualification': qualification,
              'numeric_parity': parity, 'information_boundary': information,
              'input_arm': 'S', 'batch_size': 96, 'discarded_updates': len(rows),
              'formal_updates': 0, 'initial_parameter_hash': initial, 'frozen_hash': frozen,
              'update_seconds': update_seconds, 'checkpoint_seconds': save_seconds,
              'estimated_training_seconds_with_margin': estimated, 'elapsed_seconds': budget.elapsed,
              'measurements': rows, 'warm_start_allowed': False,
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved()}
    budget.check()
    atomic_json(out/'result.json', result)
    return result
