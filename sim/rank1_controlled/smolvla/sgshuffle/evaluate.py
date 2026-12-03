"""Twelve paired configurations plus one exact repeat; fixed per-case donor."""
import json
from pathlib import Path
import time
import h5py
import numpy as np

from .core import atomic_json, bindings, config, phase_budget, read, sha, verify
from .adapter import GeometryAdapter


def exact(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
        raise AssertionError('Saved input/action/state does not reproduce bitwise')


def open_scene(bundle, case):
    from ...scene.runtime import BarrierRuntime
    construction = read(bundle/'evaluation_construction.json')
    state = next(s for s in construction['states'] if s['state_id'] == case['state_id'])
    env = BarrierRuntime(bundle/'scene/scene.bddl', construction['runtime_config'], state['boxes'], render=True)
    try:
        initial = np.load(bundle/'scene/states'/state['state_id']/'sim_state.npy', allow_pickle=False)
        env.restore(initial, state['reset_seed'])
        np.testing.assert_allclose(env.state(), initial, atol=1e-12, rtol=0)
        snap = env.snapshot()
        reference = read(bundle/'scene/states'/state['state_id']/'snapshot.json')
        def numbers(value):
            if isinstance(value, dict):
                return [n for k in sorted(value) for n in numbers(value[k])]
            if isinstance(value, list):
                return [n for v in value for n in numbers(v)]
            return [float(value)] if isinstance(value, (int, float)) and not isinstance(value, bool) else []
        np.testing.assert_allclose(numbers(snap['invariant']), numbers(reference['invariant']), atol=1e-9, rtol=0)
        return env, {**snap, 'fixtures': env.boxes()}, construction
    except BaseException:
        env.close()
        raise


def review_episode(out, policy, budget, score_config):
    from ...scoring.events import PlacementScorer
    result = read(out/'result.json')
    decisions = [json.loads(s) for s in (out/'decisions.jsonl').read_text().splitlines()]
    frames = [json.loads(s) for s in (out/'evaluator.jsonl').read_text().splitlines()]
    adapter = GeometryAdapter(read(out/'initial_snapshot.json'), result['target'])
    policy.set_case(result)
    policy.reset()
    with h5py.File(out/'trajectory.h5', 'r') as f:
        T = len(f['actions'])
        if len(frames) != T+1 or [d['step'] for d in decisions] != list(range(0, T, 10)):
            raise RuntimeError('Broken T+1/replan alignment')
        for group in ('observations', 'evaluator'):
            if any(len(v) != T+1 for v in f[group].values()):
                raise RuntimeError('Observation/evaluator trajectory length mismatch')
        order = json.loads(f.attrs['object_order_evaluator_only'])
        for d in decisions:
            budget.check()
            t = d['step']
            inputs = adapter.from_record(f['evaluator/object_poses'][t], f['observations/raw_proprio'][t], order)
            for key, value in inputs.items():
                exact(value, np.asarray(d['inputs'][key], dtype=value.dtype))
            command, debug = policy.predict(inputs)
            exact(command[:min(10, T-t)], f['actions'][t:t+10])
            if debug != d['prediction']:
                raise RuntimeError('Saved numeric prefix/noise/raw/normalized chunk replay mismatch')
        scorer = PlacementScorer(result['target'], frames[0]['measurements'], score_config)
        for t, frame in enumerate(frames[1:], 1):
            scorer.update(t, frame['measurements'])
        if scorer.result(result['transport']) != result['score']:
            raise RuntimeError('Frozen score replay mismatch')
    atomic_json(out/'review.json', {'status': 'PASS', 'decisions_reconstructed': len(decisions),
        'actions_reconstructed': T, 'T_plus_1_valid': True, 'score_reconstructed': True,
        'sha256': {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'review.json'}})


def repeat_exact(first, second):
    with h5py.File(first/'trajectory.h5', 'r') as a, h5py.File(second/'trajectory.h5', 'r') as b:
        def keys(f):
            found = []
            f.visititems(lambda k, v: found.append(k) if isinstance(v, h5py.Dataset) else None)
            return found
        if keys(a) != keys(b):
            raise RuntimeError('Fresh repeat changed recorded fields')
        for key in keys(a):
            exact(a[key][:], b[key][:])
    for filename in ('decisions.jsonl', 'evaluator.jsonl'):
        if first.joinpath(filename).read_bytes() != second.joinpath(filename).read_bytes():
            raise RuntimeError(f'Fresh repeat differs: {filename}')
    if read(first/'result.json')['score'] != read(second/'result.json')['score']:
        raise RuntimeError('Fresh repeat score changed')


def execute_case(bundle, directory, case, policy, ledger, budget, score_config):
    from ...scene.runtime import SubstepMonitor
    from ...dataset.collect import Recorder
    from ...scoring.base import advance
    from ...scoring.events import PlacementScorer
    from ...scoring.measurements import Measurements
    from .metrics import episode_metrics
    c = config()
    out = directory/'episodes'/case['episode_id']
    if out.exists():
        raise RuntimeError('Episode already spent; no retry/overwrite')
    env = monitor = writer = None
    tick = time.monotonic(); steps = 0
    try:
        budget.check()
        env, snapshot, construction = open_scene(bundle, case)
        measure = Measurements(env, snapshot, score_config)
        frame = measure.frame(); scorer = PlacementScorer(case['target'], frame, score_config)
        monitor = SubstepMonitor(env, case['target'], construction['config'])
        adapter = GeometryAdapter(snapshot, case['target'])
        policy.set_case(case)
        policy.reset()
        writer = Recorder(out, env, {**case, 'seed': c['base_seed'], 'collection_eligible': False})
        atomic_json(out/'initial_snapshot.json', snapshot)
        atomic_json(out/'simulator_runtime.json', env.fingerprint())
        writer.observation(0, frame, measure)
        status = 'TIMEOUT'; queue = np.empty((0, 7))
        with (out/'decisions.jsonl').open('x') as decisions:
            for t in range(c['max_episode_steps']):
                budget.check()
                if ledger['policy_steps'] >= c['max_policy_steps']:
                    raise RuntimeError('Evaluation control-step cap reached')
                if len(queue) == 0:
                    inputs = adapter.from_runtime(env)
                    queue, debug = policy.predict(inputs)
                    if queue.shape != (10, 7) or not np.isfinite(queue).all():
                        raise RuntimeError('Invalid action queue')
                    decisions.write(json.dumps({'step': t, 'inputs': {k: v.tolist() for k, v in inputs.items()},
                                                'prediction': debug}, allow_nan=False)+'\n')
                    decisions.flush()
                action, queue = queue[0].copy(), queue[1:]
                budget.check()
                # Charge before stepping, so an exception cannot create a free simulator action.
                ledger['policy_steps'] += 1
                atomic_json(directory/'ledger.json', ledger)
                writer.action(action); monitor.control_step = t+1
                advance(env, action); steps = t+1
                monitor.sample(); frame = measure.frame(); event = scorer.update(steps, frame)
                writer.observation(steps, frame, measure, 'learned')
                if steps % 50 == 0:
                    writer.h5.flush(); writer.frames.flush()
                if event['released_success']:
                    status = 'RELEASED'; break
        transport = monitor.result(); score = scorer.result(transport)
        writer.close(); writer = None
        result = {**case, 'status': status, 'steps': steps, 'score': score, 'transport': transport,
                  'clean_success': bool(score['clean_success']), 'wall_seconds': time.monotonic()-tick}
        atomic_json(out/'result.json', result)
        review_episode(out, policy, budget, score_config)
        atomic_json(out/'stage_metrics.json', episode_metrics(out, score_config))
        budget.check()
        return result
    except BaseException as exc:
        atomic_json(out/'FAILED.json', {'error': repr(exc), 'steps': steps, 'startup_slot_consumed': True})
        raise
    finally:
        if writer is not None:
            writer.close()
        if monitor is not None:
            monitor.close()
        if env is not None:
            env.close()


def execute(bundle, out, started):
    from .runtime import Receiver, configure
    bundle, out = Path(bundle), Path(out)
    c = config(); verify(bundle)
    budget = phase_budget(started, c['max_evaluation_seconds'])
    ledger = {'active': True, 'startup_attempts': 0, 'policy_steps': 0, 'completed': [],
              'binding': bindings(bundle), 'automatic_retry': False}
    if (out/'ledger.json').exists():
        raise RuntimeError('Evaluation already spent; retries are not authorized by this protocol')
    atomic_json(out/'ledger.json', ledger)
    try:
        configure()
        policy = Receiver(bundle, out, c, budget)
        policy.initialize_encoder(); policy.load_final(bundle/'run/training')
        score_config = read(bundle/'rank1_controlled/configs/scoring_v2.json')
        plan = read(bundle/'evaluation_plan.json')
        if (len(plan) != 13 or [r['kind'] for r in plan] != ['seen']*12+['repeat'] or
                any(r['arm'] != 'SGshuffle' for r in plan)):
            raise RuntimeError('Only the sealed twelve a0/a1 cases and one repeat are allowed')
        repeat_passed = False
        for case in plan:
            budget.check()
            if ledger['startup_attempts'] >= c['max_startup_attempts']:
                raise RuntimeError('Evaluation startup cap reached')
            ledger['startup_attempts'] += 1
            atomic_json(out/'ledger.json', ledger)
            result = execute_case(bundle, out, case, policy, ledger, budget, score_config)
            ledger['completed'].append(result)
            atomic_json(out/'ledger.json', ledger)
            if case['kind'] == 'repeat':
                first = next(r for r in ledger['completed'] if r['kind'] == 'seen' and
                             r['state_id'] == case['state_id'] and r['target'] == case['target'])
                repeat_exact(out/'episodes'/first['episode_id'], out/'episodes'/case['episode_id'])
                repeat_passed = True
            print(f"{case['episode_id']}: clean_success={result['clean_success']}, steps={result['steps']}", flush=True)
        seen = [r for r in ledger['completed'] if r['kind'] == 'seen']
        result = {'status': 'COMPLETE', 'arm': 'SGshuffle',
                  'seen': {'successes': sum(r['clean_success'] for r in seen), 'trials': len(seen)},
                  'fresh_repeat_exact': repeat_passed,
                  'capability_gate_passed': len(seen) == 12 and all(r['clean_success'] for r in seen) and repeat_passed,
                  'transfer': {'evaluated': False, 'trials': 0},
                  'startup_attempts': ledger['startup_attempts'], 'policy_steps': ledger['policy_steps'],
                  'scope': 'Single-seed within-family target-conditioned independent initial-G control on twelve trained configurations; one fixed evaluation donor schedule',
                  'checkpoint_sha256': read(bundle/'run/training/result.json')['checkpoint_sha256'],
                  'binding': bindings(bundle)}
        result['assignments'] = {a: {'successes': sum(r['clean_success'] for r in seen if '_'+a+'_' in r['state_id']),
                                      'trials': sum('_'+a+'_' in r['state_id'] for r in seen)} for a in ('a0', 'a1')}
        from .pairing import compare_seen
        atomic_json(out/'paired_comparison.json', compare_seen(bundle, out, seen))
        budget.check()
        result['elapsed_seconds'] = budget.elapsed
        atomic_json(out/'result.json', result)
        ledger['active'] = False
        return result
    finally:
        ledger['wall_seconds'] = budget.elapsed
        atomic_json(out/'ledger.json', ledger)
