"""Explicit one-command experiment driver with independent process wall caps."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def supervise(command, log, seconds, *, clock=time.monotonic):
    start = clock()
    with log.open('x') as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                if clock()-start >= seconds:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise TimeoutError(f'Phase wall cap reached ({seconds:.1f}s); no automatic retry')
                time.sleep(.25)
            return process.returncode
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL); process.wait()
            raise


def worker(args):
    import traceback
    from .core import atomic_json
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
        print(json.dumps(result, indent=2), flush=True)
        return 0
    except BaseException as exc:
        result = {'status': 'FAILED', 'stage': args.worker, 'error': repr(exc),
                  'traceback': traceback.format_exc(), 'automatic_retry': False,
                  'elapsed_this_launch_seconds': time.monotonic()-args.started}
        # Do not replace a prior training result when recording a failed resume.
        atomic_json(out/('resume_failure.json' if args.resume else 'result.json'), result)
        print(json.dumps(result, indent=2), flush=True)
        return 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--execute', action='store_true', help='Run disposable preflight, formal training and stage-1 evaluation')
    p.add_argument('--resume', action='store_true', help='Explicitly continue a clean PAUSED training ledger; never a failure')
    p.add_argument('--worker', choices=('preflight', 'training', 'evaluation'), help=argparse.SUPPRESS)
    p.add_argument('--started', type=float, help=argparse.SUPPRESS)
    args = p.parse_args(); args.bundle = args.bundle.resolve()
    if args.worker:
        if not args.execute or args.started is None:
            p.error('Workers require an explicit timed execution')
        return worker(args)
    from .core import atomic_json, config, read, verify
    verify(args.bundle)
    root = args.bundle/'run'; c = config()
    if not args.execute:
        print(json.dumps(read(root/'result.json') if (root/'result.json').exists() else
              {'status': 'PREPARED', 'note': 'Add --execute to run; this command consumed no launch'}, indent=2))
        return 0
    with (args.bundle/'experiment.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            from .train import resume_state
            from .core import bindings
            ledger = resume_state(root/'training', bindings(args.bundle), c, True)
            if read(root/'result.json')['status'] != 'PAUSED':
                raise RuntimeError('Only a clean PAUSED experiment may resume')
            phases = ['training', 'evaluation']
            stop = root/'training/STOP_REQUESTED'
            if stop.exists():
                stop.unlink()  # --resume explicitly acknowledges the prior pause request.
        else:
            root.mkdir(exist_ok=False)
            phases = ['preflight', 'training', 'evaluation']
        try:
            for phase in phases:
                out = root/phase
                is_resume = args.resume and phase == 'training'
                if not is_resume:
                    out.mkdir(exist_ok=False)
                maximum = c[f'max_{phase}_seconds']
                already = read(out/'ledger.json')['wall_seconds'] if is_resume else 0.
                launch = read(out/'ledger.json')['launches']+1 if is_resume else 1
                log = out/f'console_{launch:02d}.log'
                started = time.monotonic()
                atomic_json(root/'result.json', {'status': 'RUNNING', 'stage': phase,
                            'console': str(log), 'automatic_retry': False, 'arm': c['arm']})
                command = [sys.executable, '-u', '-B', '-m', 'rank1_controlled.smolvla.sg_positive.run',
                           '--bundle', str(args.bundle), '--execute', '--worker', phase, '--started', str(started)]
                if is_resume:
                    command.append('--resume')
                print(f'{phase} started. Progress: {log}', flush=True)
                code = supervise(command, log, maximum-already)
                result = read(out/'result.json') if (out/'result.json').exists() else {'status': 'FAILED'}
                if code or result['status'] not in ('PASS', 'COMPLETE'):
                    state = result['status'] if not code else 'FAILED'
                    atomic_json(root/'result.json', {'status': state, 'stage': phase, 'phase_result': result,
                                'console': str(log), 'automatic_retry': False})
                    return 75 if state == 'PAUSED' else 1
            result = {'status': 'COMPLETE', 'arm': c['arm'],
                      'training': read(root/'training/result.json'), 'evaluation': read(root/'evaluation/result.json'),
                      'formal_warm_start_from_probe': False, 'automatic_retry': False}
            atomic_json(root/'result.json', result)
            print(json.dumps(result, indent=2), flush=True)
            return 0
        except BaseException as exc:
            atomic_json(root/'result.json', {'status': 'FAILED', 'stage': phase, 'error': repr(exc),
                                            'automatic_retry': False, 'console': str(log)})
            raise


if __name__ == '__main__':
    sys.exit(main())
