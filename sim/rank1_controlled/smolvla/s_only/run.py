"""Explicit split phases: preflight cannot implicitly start formal training."""
import argparse
import fcntl
from pathlib import Path
import sys
import time
from .core import atomic_json, bindings, config, read, verify
from ..sg_positive.run import supervise


def worker(args):
    import traceback
    out = args.bundle/'run'/args.worker
    try:
        if args.worker == 'preflight':
            from .preflight import execute
        elif args.worker == 'training':
            from .train import execute
        else:
            from .evaluate import execute
        kwargs = {'resume': args.resume} if args.worker == 'training' else {}
        result = execute(args.bundle, out, args.started, **kwargs)
        print(__import__('json').dumps(result, indent=2), flush=True)
        return 0
    except BaseException as exc:
        result = {'status': 'FAILED', 'stage': args.worker, 'error': repr(exc),
                  'traceback': traceback.format_exc(), 'automatic_retry': False,
                  'elapsed_this_launch_seconds': time.monotonic()-args.started}
        atomic_json(out/('resume_failure.json' if args.resume else 'result.json'), result)
        print(__import__('json').dumps(result, indent=2), flush=True)
        return 1


def run_phases(bundle, phases, *, resume=False):
    root = bundle/'run'; c = config()
    with (bundle/'experiment.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if phases == ['preflight']:
            if resume:
                raise RuntimeError('Preflight never resumes')
            root.mkdir(exist_ok=False)
        elif resume:
            from .train import resume_state
            resume_state(root/'training', bindings(bundle), c, True)
            if read(root/'result.json')['status'] != 'PAUSED':
                raise RuntimeError('Only clean PAUSED formal training may resume')
            stop = root/'training/STOP_REQUESTED'
            if stop.exists():
                stop.unlink()
        else:
            ready = read(root/'preflight/result.json')
            if (read(root/'result.json')['status'] != 'PREFLIGHT_PASS_TRAINING_NOT_STARTED' or
                    ready['status'] != 'PASS' or
                    (root/'training').exists() or (root/'evaluation').exists()):
                raise RuntimeError('Training requires an untouched, matching, passing preflight')
        phase = phases[0]; log = None
        try:
            for phase in phases:
                out = root/phase; is_resume = resume and phase == 'training'
                if not is_resume:
                    out.mkdir(exist_ok=False)
                ledger = read(out/'ledger.json') if is_resume else {}
                launch = ledger.get('launches', 0)+1
                log = out/f'console_{launch:02d}.log'
                started = time.monotonic()
                atomic_json(root/'result.json', {'status': 'RUNNING', 'arm': 'S_only', 'stage': phase,
                    'console': str(log), 'training_authorized_this_invocation': phases != ['preflight'],
                    'automatic_retry': False})
                command = [sys.executable, '-u', '-B', '-m', 'rank1_controlled.smolvla.s_only.run',
                           '--bundle', str(bundle), '--execute', '--worker', phase, '--started', str(started)]
                if is_resume:
                    command.append('--resume')
                print(f'{phase} started. Progress: {log}', flush=True)
                code = supervise(command, log, c[f'max_{phase}_seconds']-ledger.get('wall_seconds', 0.))
                result = read(out/'result.json') if (out/'result.json').exists() else {'status': 'FAILED'}
                if code or result['status'] not in ('PASS', 'COMPLETE'):
                    status = 'FAILED' if code else result['status']
                    atomic_json(root/'result.json', {'status': status, 'arm': 'S_only', 'stage': phase,
                        'phase_result': result, 'console': str(log), 'automatic_retry': False})
                    return 75 if status == 'PAUSED' else 1
            if phases == ['preflight']:
                result = {'status': 'PREFLIGHT_PASS_TRAINING_NOT_STARTED', 'arm': 'S_only',
                    'preflight_status': 'PASS', 'discarded_preflight_updates': result['discarded_updates'],
                    'formal_training_updates': 0, 'evaluation_policy_steps': 0,
                    'training_authorized_this_invocation': False, 'automatic_continuation': False,
                    'preflight_elapsed_seconds': result['elapsed_seconds'],
                    'update_seconds': result['update_seconds'],
                    'estimated_training_seconds_with_margin': result['estimated_training_seconds_with_margin'],
                    'information_boundary': result['information_boundary'],
                    'paired_sg_initialization_exact': result['paired_sg_initialization_exact']}
                atomic_json(root/'preflight_only_result.json', result)
            else:
                result = {'status': 'COMPLETE', 'arm': 'S_only', 'training': read(root/'training/result.json'),
                          'evaluation': read(root/'evaluation/result.json'), 'automatic_retry': False,
                          'formal_warm_start_from_probe_or_SG': False}
            atomic_json(root/'result.json', result)
            print(__import__('json').dumps(result, indent=2), flush=True)
            return 0
        except BaseException as exc:
            atomic_json(root/'result.json', {'status': 'FAILED', 'stage': phase, 'error': repr(exc),
                                            'automatic_retry': False, 'console': str(log)})
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--preflight-only', action='store_true')
    group.add_argument('--continue-after-preflight', action='store_true')
    group.add_argument('--resume', action='store_true')
    p.add_argument('--worker', choices=('preflight', 'training', 'evaluation'), help=argparse.SUPPRESS)
    p.add_argument('--started', type=float, help=argparse.SUPPRESS)
    args = p.parse_args(); args.bundle = args.bundle.resolve()
    if args.worker:
        if not args.execute or args.started is None:
            p.error('Workers require explicit timed execution')
        return worker(args)
    verify(args.bundle)
    modes = args.preflight_only or args.continue_after_preflight or args.resume
    if not args.execute:
        if modes:
            p.error('Phase flags require --execute')
        path = args.bundle/'run/result.json'
        print(__import__('json').dumps(read(path) if path.exists() else
              {'status': 'PREPARED', 'formal_training_updates': 0, 'automatic_continuation': False}, indent=2))
        return 0
    if not modes:
        p.error('Choose --preflight-only or an explicitly authorized later training/resume phase')
    return run_phases(args.bundle, ['preflight'] if args.preflight_only else ['training', 'evaluation'], resume=args.resume)


if __name__ == '__main__':
    sys.exit(main())
