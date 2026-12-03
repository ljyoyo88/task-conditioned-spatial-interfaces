"""Bounded formal fit; only a fully committed pause permits explicit resume."""
import json
import os
from pathlib import Path
import time

from .core import atomic_json, bindings, config, phase_budget, read, sha, verify


def resume_state(out, binding, c, resume):
    path = out/'ledger.json'
    if not path.exists():
        if resume:
            raise RuntimeError('No training ledger to resume')
        return {'binding': binding, 'updates': 0, 'wall_seconds': 0., 'launches': 0,
                'active': False, 'status': 'NEW', 'sequence': -1}
    ledger = read(path)
    if (not resume or ledger['binding'] != binding or ledger['active'] or
            ledger['status'] != 'PAUSED' or ledger['launches'] >= c['max_training_launches'] or
            ledger['wall_seconds'] >= c['max_training_seconds']):
        raise RuntimeError('Resume requires the same bundle, a clean PAUSED ledger and unspent launch/time budget')
    return ledger


def execute(bundle, out, started, *, resume=False):
    import torch
    from safetensors.torch import save_file
    from .checkpoint import save, load_latest
    from .data import TrainingData
    from .engine import update, optimizer_for, encoder_snapshot, encoder_change
    from .runtime import Receiver, configure
    bundle, out = Path(bundle), Path(out)
    c, binding = config(), bindings(bundle)
    verify(bundle)
    ready = read(bundle/'run/preflight/result.json')
    if ready['status'] != 'PASS':
        raise RuntimeError('Passing, matching preflight required before a formal launch')
    ledger = resume_state(out, binding, c, resume)
    prior_wall = ledger['wall_seconds']
    budget = phase_budget(started, c['max_training_seconds'], prior_wall)
    ledger.update(active=True, status='RUNNING', launches=ledger['launches']+1)
    atomic_json(out/'ledger.json', ledger)
    launch = out/f"launch_{ledger['launches']:02d}"
    launch.mkdir()
    runtime = None
    try:
        configure()
        runtime = Receiver(bundle, launch, c, budget)
        runtime.initialize_encoder()
        frozen = runtime.frozen_hash()
        initial_encoder = encoder_snapshot(runtime)
        data = TrainingData(bundle, runtime.device)
        optimizer = optimizer_for(runtime)
        generator = torch.Generator().manual_seed(c['sampler_seed'])
        step, sequence = ledger['updates'], ledger['sequence']
        if resume:
            payload, meta = load_latest(out/'checkpoints', runtime.model, optimizer, generator, binding)
            if (payload['step'] != step or payload['sequence'] != sequence or payload['microbatch'] != 96 or
                    payload['wall_seconds'] > prior_wall or meta['step'] != step):
                raise RuntimeError('Checkpoint must match the last accounted update; replaying spent updates is forbidden')
            del payload
        last_save = time.monotonic()
        save_cost = ready['checkpoint_seconds']

        def commit():
            nonlocal sequence, last_save, save_cost
            sequence += 1
            meta = save(out/'checkpoints', runtime.model, optimizer, generator, step=step,
                        wall_seconds=budget.elapsed, binding=binding, microbatch=96, sequence=sequence)
            save_cost = max(save_cost, meta['save_seconds'])
            last_save = time.monotonic()
            ledger.update(sequence=sequence, updates=step, wall_seconds=budget.elapsed)
            atomic_json(out/'ledger.json', ledger)
            return meta

        if not resume:
            commit()
        status = 'RUNNING'
        update_seconds = ready['update_seconds']
        with (out/'updates.jsonl').open('a' if resume else 'x') as log:
            while step < c['max_updates']:
                reserve = max(c['save_reserve_seconds'], 3*save_cost) + 2*update_seconds
                if budget.stop_requested or (out/'STOP_REQUESTED').exists():
                    status = 'PAUSED'; break
                if budget.remaining <= reserve:
                    status = 'TIME_CAPPED'; break
                tick = time.monotonic()
                # An interruption inside an update stays active/FAILED and cannot be replayed.
                row = update(runtime, data, optimizer, generator, step,
                             audit=step in (0, c['max_updates']-1))
                step += 1
                update_seconds = max(update_seconds, time.monotonic()-tick)
                ledger.update(updates=step, wall_seconds=budget.elapsed, last_loss=row['loss'],
                              learning_rate=row['learning_rate'])
                log.write(json.dumps({'update': step, 'elapsed_seconds': budget.elapsed, **row}, allow_nan=False)+'\n')
                log.flush(); os.fsync(log.fileno())
                atomic_json(out/'ledger.json', ledger)
                if step in (1, c['max_updates']):
                    if runtime.frozen_hash() != frozen:
                        raise RuntimeError('Frozen text/vision parameters changed')
                if step % c['checkpoint_every_updates'] == 0 or time.monotonic()-last_save >= c['checkpoint_every_seconds']:
                    commit()
                if step % 50 == 0 or step == 1:
                    print(f"Training {step}/{c['max_updates']}: loss={row['loss']:.6g}, elapsed={budget.elapsed:.1f}s", flush=True)
        commit()
        changed = encoder_change(runtime, initial_encoder)
        if step and (not all(v['finite'] for v in changed.values()) or not any(v['nonzero'] for v in changed.values())):
            raise RuntimeError('Encoder did not learn finite parameter changes')
        if runtime.frozen_hash() != frozen:
            raise RuntimeError('Frozen parameter hash mismatch at training end')
        result = {'status': status, 'updates': step, 'launches': ledger['launches'], 'binding': binding,
                  'last_training_loss': ledger.get('last_loss'),
                  'frozen_hash': frozen, 'encoder_change': changed, 'automatic_resume': False,
                  'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved()}
        if step == c['max_updates']:
            final = out/'final.safetensors'
            save_file({k: v.detach().cpu().contiguous().clone() for k, v in runtime.model.state_dict().items()}, str(final)+'.pending')
            Path(str(final)+'.pending').replace(final)
            result.update(status='COMPLETE', checkpoint_sha256=sha(final), checkpoint_saved=True)
        result['elapsed_seconds'] = budget.elapsed
        if budget.remaining <= 0:
            result['status'] = 'TIME_CAPPED'
        ledger.update(active=False, status=result['status'], wall_seconds=budget.elapsed)
        atomic_json(out/'ledger.json', ledger)
        atomic_json(out/'result.json', result)
        return result
    except BaseException as exc:
        # The active flag deliberately remains true: an arbitrary failed update is not a clean pause.
        ledger.update(status='FAILED', wall_seconds=budget.elapsed, error=repr(exc))
        atomic_json(out/'ledger.json', ledger)
        raise
