"""Freeze a training-bound gate reference and audit every completed live trial.

Reads original records; writes only a new audit directory and immutable sidecars.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .features import load_vertices, scene_from_perception
from .io_utils import file_sha256, json_sha256, read_json, write_json
from .perception_gate import RULE, angle_deg, assess, utc_now, validate_reference
from .pose_quality import CALIBRATION_RULE, fit_table_plane, frame_metrics, learn_limits, load_obj_triangles
from PIL import Image
from .target_symmetry import D2, canonicalize_perception, rotation_branch


def build_reference(checkpoints, data_root):
    import torch
    reference = {'rule': RULE, 'calibration_rule': CALIBRATION_RULE.copy(), 'target_symmetry': 'd2_camera_v1',
                 'created_at_utc': utc_now(), 'checkpoint_sha256': {}, 'episodes': [], 'meshes': {},
                 'threshold_selection': '36 bound training demos only; extrema plus 3 MAD; calibrated before this pose-gate trial audit; after known trial_011 diagnosis',
                 'training_files_verified': 0}
    saved = None
    for arm, path in checkpoints.items():
        c = torch.load(path, map_location='cpu', weights_only=True)
        if saved is not None:
            if c['dataset_fingerprint'] != saved['dataset_fingerprint'] or c['episodes'] != saved['episodes']:
                raise ValueError('S and SG training bindings disagree')
        if c['config']['arm'] != arm or c['step'] != 120000 or c['config'].get('target_symmetry') != 'd2_camera_v1':
            raise ValueError('unexpected checkpoint contract')
        saved = c
        reference['checkpoint_sha256'][arm] = file_sha256(path)
    if set(checkpoints) != {'S', 'SG'}:
        raise ValueError('both frozen S and SG checkpoints required')
    reference.update(dataset_fingerprint=saved['dataset_fingerprint'], obstacle_vertices_m=saved['obstacle_vertices_m'])
    for ep in saved['episodes']:
        folder = Path(data_root) / Path(ep['path']).name
        for name, expected in ep['sha256'].items():
            if file_sha256(folder / name) != expected:
                raise ValueError('training hash mismatch: ' + str(folder / name))
            reference['training_files_verified'] += 1
        p = canonicalize_perception(read_json(folder / 'perception.json'), 'd2_camera_v1')
        scene = scene_from_perception(p, ep['condition'], saved['obstacle_vertices_m'], 'd2_camera_v1')
        reference['episodes'].append({'episode': folder.name, 'condition': ep['condition'],
                                     'perception_path': str((folder / 'perception.json').resolve()),
                                     'perception_sha256': file_sha256(folder / 'perception.json'),
                                     'T_target': p['T_target'], 'T_target_raw': p['T_target_raw'],
                                     'target_center_m': scene.target[:3].tolist(), 'obstacle': scene.obstacle.tolist(),
                                     'target_local_center_m': p.get('target_local_center_m', [0, 0, 0]),
                                     'raw_branch': rotation_branch(p['T_target_raw']),
                                     'canonical_branch': rotation_branch(p['T_target']),
                                     'canonical_group': p['target_symmetry']['group_element']})
        for frame_name, mesh_name in (('target', 'target'), ('obs_first', 'obstacle')):
            frame = p.get('frames', {}).get(frame_name)
            if not frame:
                continue
            path = Path(frame['mesh_path'])
            digest = file_sha256(path)
            if digest != frame['mesh_sha256']:
                raise ValueError('training mesh hash mismatch')
            vertices, faces = load_obj_triangles(path)
            mesh = {'sha256': digest, 'vertices_m': vertices.tolist(), 'faces': faces.tolist(), 'extents_m': np.ptp(vertices, axis=0).tolist(),
                    'local_center_m': ((vertices.max(0) + vertices.min(0)) / 2).tolist()}
            if mesh_name in reference['meshes'] and reference['meshes'][mesh_name] != mesh:
                raise ValueError('training meshes disagree')
            reference['meshes'][mesh_name] = mesh
    calibrate_training(reference)
    validate_reference(reference)
    training = audit_training(reference)
    if len(training) != 36 or not all(x['gate']['passed'] for x in training):
        raise ValueError('training coverage failed: ' + str([(x['episode'], x['gate']['reasons']) for x in training if not x['gate']['passed']]))
    reference['training_coverage'] = {'passed': 36, 'total': 36}
    return reference


def calibrate_training(reference):
    planes, perceptions = [], []
    for ep in reference['episodes']:
        p = read_json(ep['perception_path'])
        perceptions.append(p)
        frame = p['frames']['target']; info = read_json(frame['camera_info_path'])
        scale = float(info['depth_scale_m_per_unit'])
        with Image.open(frame['depth_path']) as image:
            plane = fit_table_plane(np.asarray(image, dtype=float) * scale, info['K'], scale)
        planes.append({'episode': ep['episode'], **plane})
    normal = np.median([p['normal'] for p in planes], axis=0)
    normal /= np.linalg.norm(normal)
    reference['table_plane'] = {'normal': normal.tolist(),
        'offset_m': float(np.median([p['offset_m'] for p in planes])),
        'source': 'componentwise median of 36 depth-only table planes; fixed camera', 'per_episode': planes}
    rows = []
    for ep, p in zip(reference['episodes'], perceptions):
        row = {'episode': ep['episode'], 'condition': ep['condition'],
               'target': frame_metrics(p['frames']['target'], reference['meshes']['target'], ep['T_target_raw'], reference['table_plane'], target=True)}
        if ep['condition'] != 'none':
            row['obstacle'] = frame_metrics(p['frames']['obs_first'], reference['meshes']['obstacle'], p['T_obs_first'], reference['table_plane'], target=False)
        rows.append(row)
    positions = np.array([ep['target_center_m'] for ep in reference['episodes']])
    rotations = np.array([ep['T_target'] for ep in reference['episodes']])[:, :3, :3]
    geometry = {'position_loo_mm': [], 'rotation_loo_deg': []}
    for i in range(len(positions)):
        geometry['position_loo_mm'].append(float(np.linalg.norm(np.delete(positions, i, axis=0) - positions[i], axis=1).min() * 1000))
        geometry['rotation_loo_deg'].append(float(angle_deg(np.delete(rotations, i, axis=0), rotations[i]).min()))
    for condition in ('low', 'high'):
        gs = np.array([ep['obstacle'] for ep in reference['episodes'] if ep['condition'] == condition])
        geometry[condition] = {'center_loo_mm': [], 'extent_loo_relative': []}
        for i in range(len(gs)):
            others = np.delete(gs, i, axis=0)
            geometry[condition]['center_loo_mm'].append(float(np.linalg.norm(others[:, 1:4] - gs[i, 1:4], axis=1).min() * 1000))
            geometry[condition]['extent_loo_relative'].append(float(np.max(np.abs(others[:, 4:] - gs[i, 4:]) / others[:, 4:], axis=1).min()))
    reference.update(calibration_rows=rows, calibration_geometry=geometry)
    reference['thresholds'] = learn_limits(rows, geometry)


def audit_training(reference):
    rows = []
    poses = np.array([ep['T_target'] for ep in reference['episodes']])
    for i, ep in enumerate(reference['episodes']):
        p = read_json(ep['perception_path'])
        if file_sha256(ep['perception_path']) != ep['perception_sha256']:
            raise ValueError('reference training perception changed')
        others = np.delete(poses[:, :3, :3], i, axis=0)
        angles = angle_deg(others, poses[i, :3, :3])
        raw = np.array(ep['T_target_raw'])[:3, :3]
        orbit = {name: float(angle_deg(others, raw * np.array(signs)[None, :]).min()) for name, signs in D2.items()}
        rows.append({**ep, 'gate': assess(p, ep['condition'], reference),
                     'nearest_other_canonical_rotation_deg': float(angles.min()),
                     'raw_D2_nearest_other_by_group_deg': orbit})
    return rows


def audit_trial(path, reference):
    row = read_json(path)
    if row.get('status') != 'complete' or row.get('dry_run') is not False:
        return None
    p_path = path.parent / 'policy_perception.json'
    if not p_path.exists():
        p_path = path.parent / 'perception.json'
    if p_path.exists():
        verdict = assess(read_json(p_path), row['condition'], reference)
        p_sha = file_sha256(p_path)
    else:
        p_sha = None
        verdict = {'rule': RULE, 'passed': False, 'reasons': ['missing_perception_record'], 'frames': {}}
    result = {key: row.get(key) for key in ('trial_id', 'run_id', 'arm', 'condition', 'placement', 'pair_id', 'seed', 'commands', 'practice_only', 'replacement_for', 'perception_attempts_count', 'perception_retry_count')}
    result.update(trial_path=str(path.resolve()), trial_sha256=file_sha256(path),
                  perception_path=str(p_path.resolve()) if p_sha else None, perception_sha256=p_sha,
                  original_outcome=row.get('outcome'), effective_outcome=row.get('outcome'), gate=verdict)
    # Single correction recorded after post hoc diagnosis. Other outcomes are retained;
    # eligibility is a distinct variable, including for successful trials.
    if path.parent.name == 'trial_011' and path.parent.parent.name == 'real_v3_d2_formal_1031':
        result.update(effective_outcome='perception_failed', outcome_correction_source='correction recorded after post hoc diagnosis',
                      original_failure_stage=row.get('failure_stage'), effective_failure_stage='initialization')
    return result


def audit_all(eval_root, reference, output, *, formal_root=None, plan_path=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError('preserve previous audits; choose a new output directory')
    # Finish all judgments before any outcome-based reporting. assess() never
    # receives an outcome, arm label, control command, reward or success flag.
    training = audit_training(reference)
    if len(training) != 36 or not all(x['gate']['passed'] for x in training):
        raise ValueError('training reference no longer has 36/36 coverage')
    records = [r for p in sorted(Path(eval_root).rglob('trial.json')) if (r := audit_trial(p, reference)) is not None]
    result = {'rule': RULE, 'reference_sha256': json_sha256(reference), 'created_at_utc': utc_now(),
              'thresholds': reference['thresholds'], 'records': records, 'training': training,
              'decision_timing': 'after completed formal none trials and observed low trial_011 failure; retrospective/exploratory amendment',
              'counts': {'completed_live': len(records), 'passed': sum(r['gate']['passed'] for r in records),
                         'failed_or_unverifiable': sum(not r['gate']['passed'] for r in records)}}
    output.mkdir(parents=True)
    write_json(output / 'audit.json', result)
    write_json(output / 'reference.json', reference)
    replacements = []
    if formal_root is not None:
        formal_root = Path(formal_root).resolve()
        plan = read_json(plan_path)
        by_id = {r['trial_id']: r for r in plan['trials']}
        for r in records:
            if Path(r['trial_path']).parent.parent == formal_root and not r['gate']['passed']:
                original = by_id[r['trial_id']]
                replacements.append({**original, 'original_trial_id': r['trial_id'],
                                     'trial_id': r['trial_id'] + '_r01', 'replacement_for': r['trial_path'],
                                     'source_trial_sha256': r['trial_sha256'],
                                     'eligibility_sha256': json_sha256(r['gate'])})
        write_json(output / 'replacement_plan.json', {'rule': RULE, 'original_plan_path': str(Path(plan_path).resolve()),
                   'original_plan_sha256': file_sha256(plan_path), 'audit_sha256': file_sha256(output / 'audit.json'),
                   'trials': replacements, 'selection': 'first perception-qualified execution; never retry a qualified policy failure'})
    notes = output / 'trial_sidecars'
    notes.mkdir()
    for i, r in enumerate(records):
        # Original file bytes never change, including successful-but-ineligible trials.
        write_json(notes / f'{i:03d}_{r["run_id"]}_{r["trial_id"]}.json',
                   {**r, 'recorded_at_utc': result['created_at_utc'], 'audit_sha256': file_sha256(output / 'audit.json')})
    with (output / 'all_completed.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['run', 'trial', 'arm', 'condition', 'original_outcome', 'effective_outcome', 'gate_passed', 'target_pos_mm', 'target_rotation_deg', 'target_iou', 'obstacle_iou', 'reasons'])
        for r in records:
            g = r['gate']; fs = g.get('frames', {})
            writer.writerow([r['run_id'], r['trial_id'], r['arm'], r['condition'], r['original_outcome'], r['effective_outcome'], g['passed'],
                             g.get('target', {}).get('nearest_position_mm'), g.get('target', {}).get('nearest_rotation_deg'),
                             fs.get('target', {}).get('mask_diagnostic', {}).get('iou'), fs.get('obs_first', {}).get('mask_diagnostic', {}).get('iou'), '; '.join(g['reasons'])])
    lines = ['# Perception-gate re-audit', '', 'Added after formal testing began and after the trial_011 failure was observed. '
             'The rule uses only training geometry and perception inputs and audits successful and failed episodes alike; '
             'original records are retained.', '',
             '| run | trial | arm / condition | original outcome | qualified | reasons |', '|---|---|---|---|---|---|']
    for r in records:
        lines.append(f"| {r['run_id']} | {r['trial_id']} | {r['arm']} / {r['condition']} | {r['original_outcome']} | {'yes' if r['gate']['passed'] else 'no'} | {'; '.join(r['gate']['reasons'])} |")
    lines.extend(['', 'Training raw branches: `' + str(dict(Counter(r['raw_branch'] for r in training))) + '`.',
                  'Training canonical branches: `' + str(dict(Counter(r['canonical_branch'] for r in training))) + '`.',
                  f'Training pose gate passed {sum(r["gate"]["passed"] for r in training)}/{len(training)}; thresholds are set '
                  'from the training set only, so this is calibration coverage, not independent validation.',
                  '', 'trial_011 outcome reclassified as perception_failed after diagnosis; original trial.json unchanged.',
                  'Policy comparisons admit episodes by the fixed gate, independent of success or failure; unqualified '
                  'episodes are rerun with the original placement and arm.',
                  'The planned end-to-end result keeps every first attempt; replacement runs and each re-acquisition cost '
                  'are reported separately. A successful replacement never replaces an original failure.'])
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    build = sub.add_parser('build-reference')
    build.add_argument('--S', type=Path, required=True)
    build.add_argument('--SG', type=Path, required=True)
    build.add_argument('--data-root', type=Path, required=True)
    build.add_argument('--out', type=Path, required=True)
    audit = sub.add_parser('audit')
    audit.add_argument('--reference', type=Path, required=True)
    audit.add_argument('--eval-root', type=Path, required=True)
    audit.add_argument('--formal-root', type=Path)
    audit.add_argument('--plan', type=Path)
    audit.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == 'build-reference':
        if args.out.exists():
            raise FileExistsError(args.out)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        ref = build_reference({'S': args.S, 'SG': args.SG}, args.data_root)
        write_json(args.out, ref)
        print({'episodes': len(ref['episodes']), 'hashes_verified': ref['training_files_verified'], 'sha256': file_sha256(args.out)})
    else:
        if bool(args.formal_root) != bool(args.plan):
            parser.error('formal-root and plan must be supplied together')
        result = audit_all(args.eval_root, read_json(args.reference), args.out, formal_root=args.formal_root, plan_path=args.plan)
        print(result['counts'])


if __name__ == '__main__':
    main()
