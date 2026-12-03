"""Read-only phase measurements; never supplied to the actor or used for retries."""
import json
from pathlib import Path
import h5py
import numpy as np
from .core import read
from .adapter import GeometryAdapter
from ...interfaces.slots import BASE


def intervals(mask):
    mask = np.asarray(mask, dtype=bool)
    padded = np.r_[False, mask, False].astype(np.int8)
    return [[int(a), int(b-1)] for a, b in zip(np.where(np.diff(padded) == 1)[0],
                                              np.where(np.diff(padded) == -1)[0])]


def sustained_onset(mask, n=10, start=0):
    return next((a for a, b in intervals(mask) if a >= start and b-a+1 >= n), None)


def footprint_margin(inputs, inset):
    task = inputs['task_slots']
    def geometry(row):
        r = np.column_stack((row[3:6], row[6:9], np.cross(row[3:6], row[6:9])))
        return row[:3]+BASE, r, row[9:12]/2
    p, r, half = geometry(task[0]); center, region_r, region_half = geometry(task[1])
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    corners = p + (signs*half)@r.T
    extent = np.abs(region_r@region_half)
    return float(np.minimum(corners[:, :2]-(center-extent)[:2]-inset,
                            (center+extent)[:2]-inset-corners[:, :2]).min())


def episode_metrics(directory, c):
    from ...scoring.events import PlacementScorer
    from ...scoring.measurements import with_fingerpad_contacts
    directory = Path(directory)
    result = read(directory/'result.json')
    target = result.get('target', result.get('target_scorer_only'))
    frames = [with_fingerpad_contacts(json.loads(s)['measurements'], c)
              for s in (directory/'evaluator.jsonl').read_text().splitlines()]
    scorer = PlacementScorer(target, frames[0], c)
    events = [scorer.update(t, f) for t, f in enumerate(frames[1:], 1)]
    score = scorer.result(result['transport'])
    if 'score' in result and score != result['score']:
        raise RuntimeError('Metric scorer differs from execution scorer')
    with h5py.File(directory/'trajectory.h5', 'r') as f:
        actions = f['actions'][:]; proprio = f['observations/raw_proprio'][:]
        poses = f['evaluator/object_poses'][:]
        order = json.loads(f.attrs['object_order_evaluator_only'])
    T = len(actions)
    if len(frames) != T+1 or len(poses) != T+1 or len(proprio) != T+1:
        raise RuntimeError('Stage metrics require T+1 aligned records')
    adapter = GeometryAdapter(read(directory/'initial_snapshot.json'), target)
    margins = np.asarray([footprint_margin(adapter.from_record(p, s, order),
                          c['placement']['containment_margin_m']) for p, s in zip(poses, proprio)])
    objects = [f['objects'][target] for f in frames]
    if not np.array_equal(margins > 0, [o['footprint_inside'] for o in objects]):
        raise RuntimeError('Reconstructed signed footprint margin disagrees with frozen scorer')
    close = sustained_onset(actions[:, 6] > .5)
    opened = sustained_onset(actions[:, 6] < -.5, start=close+10) if close is not None else None
    root = np.asarray([o['position'] for o in objects])
    distances = np.linalg.norm(proprio[:, :2]-root[:, :2], axis=1)*1000
    lift = (root[:, 2]-root[0, 2])*1000
    bilateral = np.asarray([all(o['fingerpad_contacts'].values()) for o in objects])
    contact = np.asarray([o['gripper_contact'] for o in objects])
    entry = score['raw_placement']['requested_entry_step']
    released = score['raw_placement']['released_step']
    last_contact = np.flatnonzero(contact)
    final = objects[-1]; p = c['placement']
    predicates = {
        'native_in': [o['in_basket'] for o in objects],
        'footprint': (margins > 0).tolist(),
        'no_gripper_contact': (~contact).tolist(),
        'open_gripper': [f['gripper_width'] >= p['open_gripper_width_m'] for f in frames],
        'linear_slow': [o['linear_speed'] <= p['release_linear_speed_m_s'] for o in objects],
        'angular_slow': [o['angular_speed'] <= p['release_angular_speed_rad_s'] for o in objects]}
    window_start = max(0, len(frames)-251)
    release_window = None if released is None else [max(1, released-p['release_steps']+1), released]
    return {'target': target, 'steps': T, 'indexing': 'action t starts from observation t; observations 0..T',
            'close_onset_action': close, 'open_onset_action': opened,
            'eef_target_root_xy_at_close_mm': None if close is None else float(distances[close]),
            'minimum_eef_target_root_xy_before_close_mm': None if close is None else float(distances[:close+1].min()),
            'target_lift_max_mm': float(lift.max()),
            'first_grasp_lift': score['first_grasp_lift'], 'grasp_lift_events': score['grasp_lift_events'],
            'bilateral_contact_intervals_observation': intervals(bilateral),
            'any_gripper_contact_intervals_observation': intervals(contact),
            'last_contact_observation': None if not len(last_contact) else int(last_contact[-1]),
            'entry_observation': entry, 'release_observation': released,
            'contact_at_entry': None if entry is None else bool(contact[entry]),
            'final_footprint_margin_mm': float(margins[-1]*1000),
            'maximum_footprint_margin_mm': float(margins.max()*1000),
            'release_window_observations': release_window,
            'release_window_min_footprint_margin_mm': None if release_window is None else
                float(margins[release_window[0]:release_window[1]+1].min()*1000),
            'final_predicates': {k: bool(v[-1]) for k, v in predicates.items()},
            'final_linear_speed_m_s': final['linear_speed'], 'final_angular_speed_rad_s': final['angular_speed'],
            'final_release_stability': events[-1]['release_stable_now'] if events else False,
            'final_release_streak': events[-1]['release_streak'] if events else 0,
            'last_window_observations': [window_start, T],
            'last_window_predicate_counts': {k: int(sum(v[window_start:])) for k, v in predicates.items()},
            'violations': score['violations'], 'clean_success': score['clean_success'],
            'clean_failure_reasons': score['clean_failure_reasons'],
            'contact_scope': 'Control endpoints, not continuous force-closure certification'}


def comparison_table(bundle, out, seen):
    teachers = read(bundle/'data/teacher_stage_metrics.json')
    rows = []
    for case in seen:
        student = read(out/'episodes'/case['episode_id']/'stage_metrics.json')
        teacher = next(t for t in teachers if t['state_id'] == case['state_id'] and t['target'] == case['target'])
        fields = ('close_onset_action', 'eef_target_root_xy_at_close_mm', 'target_lift_max_mm',
                  'first_grasp_lift', 'entry_observation', 'open_onset_action', 'release_observation',
                  'final_footprint_margin_mm', 'clean_success')
        rows.append({'state_id': case['state_id'], 'target': case['target'],
                     'student': {k: student[k] for k in fields},
                     'teacher': {k: teacher['metrics'][k] for k in fields}})
    return {'alignment': 'Each trajectory at its own sustained command/grasp/entry/release events; no teacher time alignment',
            'rows': rows}
