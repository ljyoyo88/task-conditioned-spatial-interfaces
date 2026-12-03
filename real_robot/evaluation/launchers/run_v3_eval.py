"""Lab-only launcher: two separate practices and the unchanged 30-trial order.

No robot starts without the explicit --go flag. Run from the new frozen copy.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(os.environ.get('REAL_BC_LAB_DIR', '/path/to/lab'))
FROZEN = Path(__file__).resolve().parent
FORMAL = ROOT / 'eval/real_v3_d2_formal_1031'
PRACTICE = ROOT / 'eval/real_v3_d2_practice_1031'
PYTHON = Path(os.environ.get('REAL_BC_ROBOT_PYTHON', '/path/to/envs/robot/bin/python'))


def prepare():
    from real_bc.eval_summary import make_plan
    from real_bc.io_utils import file_sha256, read_json, write_json
    old = ROOT / 'eval/real_v2_formal_1031'
    if FORMAL.exists():
        raise FileExistsError(f'Plan directory already exists: {FORMAL}; do not regenerate it')
    manifest = read_json(FROZEN / 'parent_manifest.json')
    placements = read_json(old / 'placements.json')
    plan = make_plan(placements, manifest['checks'][0]['episodes'], seed=17)
    assert plan['trials'] == read_json(old / 'plan.json')['trials'], 'Pair order differs from predeclared plan'
    checkpoints = {arm: FROZEN / f'models/{arm}_seed17/final_z_floor.pt' for arm in ('S', 'SG')}
    sources = {'interfaces.json':old/'lab_interfaces_gpu0.json', 'boxes.json':ROOT/'real_bc/boxes.json'}
    assets = {'target_mesh':ROOT/'foundationpose_workspace/objects/ice_tea_carton_textured/mesh/ice_tea_carton.obj',
              'obstacle_mesh':ROOT/'foundationpose_workspace/objects/obstacle_wall_textured_270x55x205/mesh/obstacle_wall.obj'}
    for path in [*checkpoints.values(), *sources.values(), *assets.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)
    plan.update(checkpoints={k:{'path':str(p), 'sha256':file_sha256(p)} for k,p in checkpoints.items()},
                frozen_code=str(FROZEN), settings=read_json(FROZEN/'settings.json'))
    FORMAL.mkdir(parents=True, exist_ok=False)
    for name, source in sources.items():
        shutil.copy2(source, FORMAL/name)
    write_json(FORMAL/'placements.json', placements)
    write_json(FORMAL/'plan.json', plan)
    bindings = {str(FORMAL/name):file_sha256(FORMAL/name) for name in (*sources, 'placements.json', 'plan.json')}
    bindings.update({str(p):file_sha256(p) for p in assets.values()})
    write_json(FORMAL/'bindings.json', bindings)
    print(f'Prepared {len(plan["trials"])} trials: {FORMAL}/plan.json')
    print(f'Practices only: {PRACTICE}')
    print('Physical test placements must be distinct from the training and practice locations.')


def verify():
    from real_bc.io_utils import file_sha256, read_json
    subprocess.run(['sha256sum', '--status', '-c', 'SHA256SUMS'], cwd=FROZEN, check=True)
    for path, digest in read_json(FORMAL/'bindings.json').items():
        if file_sha256(path) != digest:
            raise ValueError(f'Frozen evaluation input changed: {path}')
    plan = read_json(FORMAL/'plan.json')
    for row in plan['checkpoints'].values():
        if file_sha256(row['path']) != row['sha256']:
            raise ValueError('Checkpoint changed')
    binding_path = FROZEN/'exit_fix_binding.json'
    if binding_path.is_file():
        binding = read_json(binding_path)
        if file_sha256(FORMAL/'plan.json') != binding['plan_sha256']:
            raise ValueError('Original evaluation plan changed after exit fix')
        if plan['frozen_code'] != binding['parent_frozen']:
            raise ValueError('Exit fix parent does not match original evaluation plan')
        for path, digest in binding['external_sources'].items():
            if file_sha256(path) != digest:
                raise ValueError(f'Exit dependency changed: {path}')
        effective = {}
        for arm, row in plan['checkpoints'].items():
            path = FROZEN/f'models/{arm}_seed17/final_z_floor.pt'
            if file_sha256(path) != row['sha256']:
                raise ValueError('Exit fix must preserve exact checkpoint bytes')
            effective[arm] = {**row, 'path':str(path)}
        plan = {**plan, 'checkpoints':effective, 'frozen_code':str(FROZEN)}
    return plan


def practice_path(arm):
    return PRACTICE / ('trial_001_SG_low' if arm == 'SG' else 'trial_002_S_low')


def command(row, out, plan, practice=False):
    argv = [str(PYTHON), '-m', 'real_bc.deploy_bc',
            '--checkpoint', plan['checkpoints'][row['arm']]['path'], '--out', str(out), '--go',
            '--condition', row['condition'], '--placement', str(row['placement']), '--pair-id', str(row['pair_id']),
            '--interfaces', str(FORMAL/'interfaces.json'), '--boxes', str(FORMAL/'boxes.json'),
            '--target-mesh', str(ROOT/'foundationpose_workspace/objects/ice_tea_carton_textured/mesh/ice_tea_carton.obj'),
            '--obstacle-mesh', str(ROOT/'foundationpose_workspace/objects/obstacle_wall_textured_270x55x205/mesh/obstacle_wall.obj'),
            '--temporal-ensemble', '--ensemble-m', '0.1', '--abort-rad', '0.25',
            '--z-floor', '--floor-margin-mm', '5', '--no-grasp-z-floor',
            '--no-release-stop', '--release-shadow',
            '--release-stop-calibration', str(FROZEN/'release_shadow_calibration.json'),
            '--notes', ('Practice only; excluded by separate directory' if practice else
                        'Formal v3 D2; frozen plan/settings') + f'; deployment={FROZEN}']
    if (FROZEN/'perception_gate_binding.json').is_file():
        argv += ['--perception-gate', str(FROZEN/'perception_gate_reference.json')]
    if row.get('replacement_for'):
        argv += ['--replacement-for', row['replacement_for']]
    return argv


def replacement(selection):
    """An immutable audit authorizes replacements; a policy failure never does."""
    from real_bc.io_utils import file_sha256, read_json
    binding = read_json(FROZEN/'perception_gate_binding.json')
    path = Path(binding['replacement_plan_path'])
    if file_sha256(path) != binding['replacement_plan_sha256']:
        raise ValueError('Replacement plan changed')
    replacements = read_json(path)
    if file_sha256(FORMAL/'plan.json') != replacements['original_plan_sha256']:
        raise ValueError('Original plan changed')
    audit = path.parent/'audit.json'
    if file_sha256(audit) != replacements['audit_sha256']:
        raise ValueError('Perception audit changed')
    out_root = Path(binding['replacement_root'])
    for row in replacements['trials']:
        if file_sha256(row['replacement_for']) != row['source_trial_sha256']:
            raise ValueError('Original trial changed since perception audit')
        out = out_root/row['trial_id']
        if out.exists():
            completed(out)
            continue
        if selection not in (row['trial_id'], row['original_trial_id']):
            raise ValueError(f'Next perception replacement is {row["original_trial_id"]}; preserve original order')
        return row, out
    raise ValueError('All audit-authorized replacements already attempted; no outcome-based retries')


def completed(path):
    from real_bc.io_utils import read_json
    row = read_json(path/'trial.json')
    if row.get('status') != 'complete' or row.get('outcome') is None:
        raise ValueError(f'Unfinished trial record: {path}')
    return row


def report():
    for arm in ('SG', 'S'):
        path = practice_path(arm)
        row = completed(path)
        keys = ('arm', 'outcome', 'stop_reason', 'commands', 'target_symmetry', 'temporal_ensemble',
                'ensemble_m', 'abort_rad', 'global_z_floor_mm', 'grasp_z_floor', 'z_floor_triggers',
                'z_floor_failures', 'release_stop', 'release_shadow_active', 'release_shadow_error',
                'release_shadow_checks', 'release_shadow_first_event', 'obstacle_crossing_success', 'failure_stage',
                'exit_shutdown', 'shutdown_error')
        print(json.dumps({'trial':str(path), **{k:row.get(k) for k in keys}}, ensure_ascii=False, indent=2))


def status(plan):
    """Read-only resume aid: a pause boundary requires a complete S/SG pair."""
    done = []
    for trial in plan['trials']:
        path = FORMAL/trial['trial_id']
        if not path.exists():
            break
        completed(path)
        done.append(trial)
    next_trial = plan['trials'][len(done)] if len(done) < len(plan['trials']) else None
    pair_complete = not done or next_trial is None or done[-1]['pair_id'] != next_trial['pair_id']
    result = {'completed':len(done), 'total':len(plan['trials']), 'safe_pair_pause_boundary':pair_complete,
              'next_trial':next_trial, 'frozen_code':str(FROZEN)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not pair_complete:
        print('Current S/SG pair is incomplete; finish its other arm before a planned overnight pause.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'practice', 'report', 'formal', 'replace', 'summary', 'status'))
    parser.add_argument('selection', nargs='?')
    parser.add_argument('--placement-boxes', type=Path)
    parser.add_argument('--placement-boxes-sha256')
    parser.add_argument('--go', action='store_true', help='actually start the selected single trial')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
        return
    if args.action == 'report':
        report()
        return
    plan = verify()
    if args.action == 'status':
        status(plan)
        return
    if args.action == 'summary':
        subprocess.run([str(PYTHON), '-m', 'real_bc.eval_summary', '--root', str(FORMAL),
                        '--plan', str(FORMAL/'plan.json'), '--out', str(FORMAL/'summary')], cwd=FROZEN, check=True)
        return
    if args.action == 'replace':
        row, out = replacement(args.selection)
    elif args.action == 'practice':
        if args.selection not in ('S', 'SG'):
            parser.error('practice requires SG or S')
        row = {'arm':args.selection, 'condition':'low', 'placement':'1', 'pair_id':'practice_low_01'}
        out = practice_path(args.selection)
    else:
        # Completion means recorded, never a success requirement. Do not select
        # policies or repeat trials until they succeed.
        for arm in ('S', 'SG'):
            completed(practice_path(arm))
        if (FROZEN/'exit_fix_binding.json').is_file():
            from real_bc.exit_safety import EXIT_RULE
            check = completed(practice_path('S')).get('exit_shutdown') or {}
            if check.get('rule') != EXIT_RULE or not check.get('open_confirmed') or not check.get('completed'):
                raise ValueError('S low practice must confirm the new open-before-park exit first; success is not required')
        pending = None
        for trial in plan['trials']:
            path = FORMAL/trial['trial_id']
            if path.exists():
                completed(path)
            elif pending is None:
                pending = trial
        if pending is None:
            parser.error('All 30 trials already recorded')
        if args.selection != pending['trial_id']:
            parser.error(f'Next planned trial is {pending["trial_id"]}; no reruns or reordering')
        row, out = pending, FORMAL/pending['trial_id']
    if out.exists():
        raise FileExistsError(f'Trial directory exists; never overwrite: {out}')
    argv = command(row, out, plan, practice=args.action == 'practice')
    if args.placement_boxes:
        from real_bc.io_utils import file_sha256
        if not args.placement_boxes_sha256 or file_sha256(args.placement_boxes) != args.placement_boxes_sha256:
            raise ValueError('predeclared placement boxes SHA is required and must match')
        argv += ['--placement-boxes', str(args.placement_boxes.resolve()), '--placement-boxes-sha256', args.placement_boxes_sha256]
    print(f'Arm={row["arm"]}, condition={row["condition"]}, placement={row["placement"]}, pair={row["pair_id"]}', flush=True)
    print('CUDA_VISIBLE_DEVICES=0 ' + shlex.join(argv), flush=True)
    if not args.go:
        print('PREVIEW ONLY. Add --go to run this single trial.')
        return
    # Replace the launcher so the deployment process alone owns the terminal
    # and Ctrl-C/shutdown/annotation flow. No parent can exit while it prompts.
    os.chdir(FROZEN)
    os.execvpe(str(PYTHON), argv, {**os.environ, 'CUDA_VISIBLE_DEVICES':'0'})


if __name__ == '__main__':
    main()
