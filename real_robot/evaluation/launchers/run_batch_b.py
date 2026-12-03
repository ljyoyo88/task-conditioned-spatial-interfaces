"""Frozen batch B launcher. Preview by default; never overwrites a trial."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from real_bc.io_utils import file_sha256, read_json

FROZEN = Path(__file__).resolve().parent


def verify():
    subprocess.run(['sha256sum', '--status', '-c', 'SHA256SUMS'], cwd=FROZEN, check=True)
    binding = read_json(FROZEN / 'batch_b_binding.json')
    for name, digest in binding['external_sha256'].items():
        if file_sha256(name) != digest:
            raise ValueError('Frozen batch B input changed: ' + name)
    if sorted(binding['tight_box_placements']) != sorted(read_json(binding['placement_boxes'])['placements']):
        raise ValueError('Bound tight-box placement inventory changed')
    plan = read_json(binding['plan_path'])
    for arm, item in plan['checkpoints'].items():
        if file_sha256(item['path']) != item['sha256']:
            raise ValueError('Checkpoint changed: ' + arm)
    return binding, plan


def completed(path):
    row = read_json(path / 'trial.json')
    if row.get('status') != 'complete' or row.get('outcome') is None:
        raise ValueError('Unfinished trial; preserve and finish its record: ' + str(path))
    return row


def next_trial(plan, root):
    pending = None
    count = 0
    for row in plan['trials']:
        path = root / row['trial_id']
        if path.exists():
            if pending is not None:
                raise ValueError('Trial order has a gap; do not skip or reorder')
            completed(path)
            count += 1
        elif pending is None:
            pending = row
    return pending, count


def practice_path(binding, arm):
    return Path(binding['practice_root']) / ('trial_001_SG_low' if arm == 'SG' else 'trial_002_S_low')


def check_practices(binding):
    for arm in ('SG', 'S'):
        row = completed(practice_path(binding, arm))
        if (row.get('arm') != arm or row.get('action_filter') != 'fresh_head_ema_0p5'
                or row.get('smoothing_alpha') != 0.5 or row.get('temporal_ensemble')
                or row.get('abort_rad') != 0.25 or row.get('commands', 0) <= 0):
            raise ValueError('Practice has not exercised the frozen batch B controller: ' + arm)
        exit_row = row.get('exit_shutdown') or {}
        if not exit_row.get('open_confirmed') or not exit_row.get('completed'):
            raise ValueError('Practice must confirm open-before-park shutdown: ' + arm)
        if (row.get('z_floor_failures', 0) or 'joint_jump_over_' in str(row.get('stop_reason'))
                or row.get('shutdown_error')):
            raise ValueError('Practice reported a controller/safety failure; review before batch B: ' + arm)
        # Task success is intentionally not a requirement: never select a good
        # practice outcome as a precondition for including formal data.


def command(binding, plan, row, out, practice=False):
    formal = Path(binding['formal_root'])
    argv = [binding['python'], '-B', '-m', 'real_bc.deploy_bc',
            '--checkpoint', plan['checkpoints'][row['arm']]['path'], '--out', str(out), '--go',
            '--condition', row['condition'], '--placement', str(row['placement']), '--pair-id', str(row['pair_id']),
            '--interfaces', str(formal / 'interfaces.json'), '--boxes', str(formal / 'boxes.json'),
            '--target-mesh', binding['target_mesh'], '--obstacle-mesh', binding['obstacle_mesh'],
            '--no-temporal-ensemble', '--fresh-head-smoothing', '--abort-rad', '0.25',
            '--z-floor', '--floor-margin-mm', '5', '--no-grasp-z-floor', '--no-release-stop', '--release-shadow',
            '--release-stop-calibration', str(FROZEN / 'release_shadow_calibration.json'),
            '--perception-gate', str(FROZEN / 'perception_gate_reference.json'),
            '--notes', ('Practice only; excluded from batch B' if practice else 'Batch B; all 30 rerun; batch A retained')
            + '; action_filter=fresh_head_ema_0p5; frozen=' + str(FROZEN)]
    if str(row['placement']) in binding['tight_box_placements']:
        argv += ['--placement-boxes', binding['placement_boxes'],
                 '--placement-boxes-sha256', binding['placement_boxes_sha256']]
    # Practice "1" and none placements have no predeclared tight boxes.
    # Preserve their default-box workflow; never borrow another placement's box.
    return argv


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('practice', 'formal', 'status', 'report'))
    p.add_argument('selection', nargs='?')
    p.add_argument('--go', action='store_true')
    args = p.parse_args(argv)
    binding, plan = verify()
    formal = Path(binding['formal_root'])
    if args.action == 'report':
        for arm in ('SG', 'S'):
            row = completed(practice_path(binding, arm))
            print(json.dumps({k: row.get(k) for k in ('trial_id', 'arm', 'outcome', 'commands', 'stop_reason',
                 'action_filter', 'smoothing_alpha', 'abort_rad', 'z_floor_triggers', 'z_floor_failures', 'exit_shutdown')},
                 ensure_ascii=False, indent=2))
        return
    pending, count = next_trial(plan, formal)
    if args.action == 'status':
        previous = plan['trials'][count - 1] if count else None
        print(json.dumps({'batch': 'B', 'completed': count, 'total': len(plan['trials']), 'next_trial': pending,
              'safe_pair_pause_boundary': previous is None or pending is None or previous['pair_id'] != pending['pair_id']},
              ensure_ascii=False, indent=2))
        return
    if args.action == 'practice':
        if args.selection not in ('S', 'SG'):
            p.error('practice requires S or SG')
        row = {'arm': args.selection, 'condition': 'low', 'placement': '1', 'pair_id': 'practice_head0_low_01'}
        out = practice_path(binding, args.selection)
    else:
        if pending is None or args.selection != pending['trial_id']:
            p.error('Next planned trial is ' + (pending['trial_id'] if pending else 'none; all complete'))
        if args.go:
            check_practices(binding)
        row, out = pending, formal / pending['trial_id']
    if out.exists():
        raise FileExistsError('Never overwrite: ' + str(out))
    cmd = command(binding, plan, row, out, practice=args.action == 'practice')
    print('CUDA_VISIBLE_DEVICES=0 ' + shlex.join(cmd), flush=True)
    if not args.go:
        print('PREVIEW ONLY. Add --go to run this single trial; formal --go checks both practice records.')
        return
    os.chdir(FROZEN)
    os.execvpe(cmd[0], cmd, {**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'PYTHONDONTWRITEBYTECODE': '1'})


if __name__ == '__main__':
    main()
