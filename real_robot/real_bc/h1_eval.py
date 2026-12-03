"""H1 crossing amendment: standalone scoring/reporting, no deployment changes.

Additional annotations are hash-bound sidecars. Never edit original trial logs.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from .eval_summary import summarize, wilson
from .io_utils import file_sha256, read_json

PROTOCOL = 'h1_crossing_after_none_before_low_high_v1'
POSTURES = ('upright', 'on_side', 'inverted', 'other', 'unknown', 'not_applicable')
IDENTITY = ('run_id', 'trial_id', 'arm', 'condition', 'placement', 'seed', 'pair_id')
PLACEMENT_RULE = ('After the carton comes to rest, its bottom-face center lies within the inner '
                  'boundary of the green tape; toppled/inverted placement counts, with posture recorded.')
CROSSING_RULE = ('Carton lifted and carried beyond the obstacle, with no carton/gripper/arm contact '
                 'with the obstacle throughout the task; low/high only. Placement may fail.')


def exclusive_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def annotate(trial_path, output, *, prompt=None):
    prompt = input if prompt is None else prompt
    trial_path, output = Path(trial_path), Path(output)
    if output.exists():
        raise FileExistsError(f'Annotation exists; retain it and use a separate reviewed revision: {output}')
    row = read_json(trial_path)
    if row.get('dry_run') is not False or row.get('status') != 'complete' or row.get('outcome') is None:
        raise ValueError('Only score a completed live trial')
    if row.get('condition') not in ('none', 'low', 'high'):
        raise ValueError('Unexpected condition')
    note = {k:row.get(k) for k in IDENTITY}
    note.update(protocol=PROTOCOL, trial_path=str(trial_path.resolve()),
                trial_sha256=file_sha256(trial_path), status='pending',
                recorded_at_utc=datetime.now(timezone.utc).isoformat(),
                source='operator_observation_or_video', pickup_success=None,
                obstacle_crossing_success=None, placement_in_frame=None,
                placement_posture='unknown', posture_notes='',
                original_outcome=row['outcome'], crossing_definition=CROSSING_RULE,
                placement_definition=PLACEMENT_RULE,
                observation_window='task before automatic exit opening/parking or human repositioning')
    # Save partial answers separately. Final sidecars are exclusive, immutable
    # inputs; interrupted annotations are never silently counted as complete.
    partial = output.with_name(output.name + '.partial')
    if partial.exists():
        raise FileExistsError(f'Partial scoring exists; inspect before retrying: {partial}')

    def save_partial():
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps(note, ensure_ascii=False, indent=2) + '\n')

    def binary(question):
        while True:
            answer = prompt(question + ' [y/n/u=unknown]: ').strip().lower()
            if answer in ('y','n','u'):
                return {'y':True,'n':False,'u':None}[answer]

    save_partial()
    try:
        if row['outcome'] in ('initialization_failed', 'perception_failed'):
            note.update(pickup_success=False, placement_in_frame=False, placement_posture='not_applicable',
                        obstacle_crossing_success=False if row['condition'] != 'none' else None)
        else:
            note['pickup_success'] = binary('Pickup: held and lifted clear of its support (not just gripper closure)')
            save_partial()
            if row['condition'] != 'none':
                while True:
                    note['obstacle_crossing_success'] = binary('H1 crossing: ' + CROSSING_RULE)
                    if note['obstacle_crossing_success'] is True and note['pickup_success'] is not True:
                        print('Crossing success requires confirmed pickup; enter u if observation is uncertain.')
                        continue
                    break
                save_partial()
            note['placement_in_frame'] = binary('Placement: ' + PLACEMENT_RULE)
            save_partial()
            while True:
                posture = prompt('Final resting posture [' + '/'.join(POSTURES) + ']: ').strip().lower()
                if posture in POSTURES and not (note['placement_in_frame'] is True and posture == 'not_applicable'):
                    note['placement_posture'] = posture
                    break
            note['posture_notes'] = prompt('Posture / uncertainty notes (record toppled or inverted orientation): ').strip()
        note['status'] = 'complete'
        if file_sha256(trial_path) != note['trial_sha256']:
            raise ValueError('Trial changed while scoring; original record must be finalized first')
        exclusive_json(output, note)
        partial.unlink()  # all partial answers are now in the completed sidecar
    except (EOFError, KeyboardInterrupt) as exc:
        note.update(status='interrupted', error=type(exc).__name__)
        save_partial()
        print(f'Saved partial answers: {partial}; original trial untouched.')
    return note


def check_sidecar(row, path, note):
    if note.get('protocol') != PROTOCOL or note.get('status') != 'complete':
        raise ValueError('Unrecognized or incomplete H1 annotation')
    if note.get('trial_sha256') != file_sha256(path):
        raise ValueError(f'Original trial changed after scoring: {path}')
    for key in IDENTITY:
        if note.get(key) != row.get(key):
            raise ValueError(f'Sidecar identity mismatch: {key}')
    for key in ('pickup_success','obstacle_crossing_success','placement_in_frame'):
        if note.get(key) is not None and type(note[key]) is not bool:
            raise ValueError(f'{key} must be true, false or null')
    if row['condition'] == 'none' and note.get('obstacle_crossing_success') is not None:
        raise ValueError('none crossing must be null/not applicable')
    if note.get('obstacle_crossing_success') is True and note.get('pickup_success') is not True:
        raise ValueError('Crossing success contradicts unconfirmed pickup')
    if note.get('placement_posture') not in POSTURES:
        raise ValueError('Unknown placement posture')


def binary_summary(values):
    n = len(values)
    k = sum(v is True for v in values)
    unknown = sum(v is None for v in values)
    return {'successes':k, 'attempts':n, 'unknown':unknown,
            'rate':k/n if n and not unknown else None,
            'wilson95':wilson(k,n) if not unknown else [None,None]}


def h1_summary(records, plan=None):
    # Keep original outcome, failure-stage and floor reports alongside the new
    # primary endpoint. Existing outcome labels are never silently rewritten.
    base = summarize(records, plan)
    rows = [r for r in records if r['dry_run'] is False and not r.get('practice_only',False)]
    table = {}
    for condition in ('none','low','high','low_high'):
        table[condition] = {}
        for arm in ('S','SG'):
            selected = [r for r in rows if r['arm'] == arm and
                        (r['condition'] in ('low','high') if condition == 'low_high' else r['condition'] == condition)]
            table[condition][arm] = {
                'crossing':None if condition == 'none' else binary_summary([r.get('h1_crossing') for r in selected]),
                'pickup':binary_summary([r.get('pickup_success') for r in selected]),
                'complete_success':binary_summary([None if r.get('outcome') is None else r['outcome']=='success'
                                                   for r in selected]),
                'placement_in_frame':binary_summary([r.get('placement_in_frame') for r in selected]),
            }
    differences = {}
    for condition, arms in table.items():
        differences[condition] = {}
        for metric in ('crossing','pickup','complete_success'):
            s, sg = arms['S'][metric], arms['SG'][metric]
            differences[condition][metric] = (sg['rate']-s['rate'] if s and sg and
                                              s['rate'] is not None and sg['rate'] is not None else None)
    groups = {}
    for row in rows:
        if row['condition'] == 'none':
            continue
        key = (row['run_id'],row['condition'],str(row['placement']),row['seed'],str(row.get('pair_id','0')))
        pair = groups.setdefault(key,{})
        if row['arm'] in pair:
            raise ValueError('Duplicate arm within a placement pair')
        pair[row['arm']] = row.get('h1_crossing')
    pairs = []
    for key, pair in groups.items():
        s, sg = pair.get('S'), pair.get('SG')
        category = ('unscored_or_unpaired' if s is None or sg is None else
                    'both_crossed' if s and sg else 'S_only_crossed' if s else
                    'SG_only_crossed' if sg else 'neither_crossed')
        pairs.append({**dict(zip(('run_id','condition','placement','seed','pair_id'),key)), 'category':category})
    return {'protocol':PROTOCOL, 'primary_endpoint':'contact_free_obstacle_crossing',
            'primary_conditions':['low','high'], 'primary_pooled_conditions':['low','high'],
            'secondary_endpoints':['complete_success','pickup'],
            'control_condition':'none', 'none_crossing':'not_applicable',
            'crossing_definition':CROSSING_RULE, 'placement_definition':PLACEMENT_RULE,
            'denominator':'all attempted trials in the specified conditions, including initialization failures; '
                          'unknown annotations stay in the denominator and suppress rate/CI until scored',
            'tables':table, 'SG_minus_S':differences, 'paired_crossing':pairs,
            'original_outcome_report':base,
            'interpretation':'none is a descriptive baseline, not a proven upper bound or an equivalence test; '
                             'n=5 per arm/condition and seed 17 limit causal/generalization claims'}


def display(metric):
    if metric is None:
        return 'not applicable'
    k,n,u = metric['successes'],metric['attempts'],metric['unknown']
    if u:
        return f'pending annotation: {u}/{n} unknown ({k} confirmed successes)'
    if not n:
        return 'no episodes yet'
    lo,hi = metric['wilson95']
    return f'{k}/{n} ({100*k/n:.0f}%; 95% CI {100*lo:.1f}–{100*hi:.1f}%)'


def write_report(root, annotations, output, plan=None):
    root, annotations, output = Path(root), Path(annotations), Path(output)
    if not root.is_dir():
        raise FileNotFoundError(root)
    records, sources, notes = [], {}, {}
    for path in sorted(root.glob('trial_*/trial.json')):
        row = read_json(path)
        if row.get('trial_id') != path.parent.name:
            raise ValueError('Trial ID does not match directory')
        sources[str(path.resolve())] = file_sha256(path)
        # Primary H1 scoring uses the amended whole-task contact definition.
        # Do not silently promote earlier crossing annotations to that contract.
        row['h1_crossing'] = None
        note_path = annotations/(row['trial_id']+'.json')
        if note_path.exists():
            note = read_json(note_path); check_sidecar(row,path,note)
            row.update(pickup_success=note['pickup_success'], placement_in_frame=note['placement_in_frame'],
                       placement_posture=note['placement_posture'], h1_crossing=note['obstacle_crossing_success'])
            notes[str(note_path.resolve())] = file_sha256(note_path)
        elif row.get('outcome') in ('initialization_failed', 'perception_failed'):
            row.update(pickup_success=False, placement_in_frame=False,
                       h1_crossing=False if row['condition'] != 'none' else None)
        records.append(row)
    result = h1_summary(records, read_json(plan) if plan else None)
    result.update(source_trial_sha256=sources, annotation_sha256=notes)
    if output.exists():
        raise FileExistsError('Choose a new report directory; preserve prior snapshots')
    output.mkdir(parents=True)
    exclusive_json(output/'summary.json',result)
    lines = ['# H1: no-contact obstacle crossing as the primary metric', '',
             'Amended after some formal none episodes and before low/high began. The original deployment, models and '
             'original outcomes are retained.', '',
             '| Metric | arm | none (baseline capability) | low | high | low+high |',
             '|---|---|---|---|---|---|']
    fields = [('crossing','No-contact crossing (primary)'),('complete_success','Complete success (secondary)'),
              ('pickup','Pickup (secondary)'),('placement_in_frame','Placed in frame (diagnostic)')]
    with (output/'metrics.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['metric','arm','none','low','high','low_high'])
        for metric,label in fields:
            for arm in ('S','SG'):
                cells=[display(result['tables'][c][arm][metric]) for c in ('none','low','high','low_high')]
                writer.writerow([metric,arm,*cells]);lines.append('| '+' | '.join([label,arm,*cells])+' |')
    lines += ['', 'In-frame criterion: once the carton is at rest, the centre of its base lies inside the inner edge '
                  'of the green tape; an upside-down carton also counts, with its posture recorded separately.',
              'Landing positions after the automatic exit (gripper open / return home) or a manual reset are not '
              'credited to the policy as placements.',
              'Complete success keeps the original outcome=success; in-frame annotations never rewrite the original '
              'result. If the definitions disagree, keep the original value and review it separately.',
              'Pickup/complete-success gaps in none are reported alongside low/high crossing gaps; similar none rates '
              'do not imply statistical equivalence, and the none rate is a reference, not a strict upper bound.',
              'Missing annotations are neither counted as failures nor removed from the denominator; while any are '
              'unknown, that rate and its interval are not reported.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    with (output/'paired_crossing.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['run_id','condition','placement','seed','pair_id','category'])
        writer.writeheader();writer.writerows(result['paired_crossing'])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    a=sub.add_parser('annotate');a.add_argument('--trial',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    s=sub.add_parser('summary');s.add_argument('--root',type=Path,required=True)
    s.add_argument('--annotations',type=Path,required=True);s.add_argument('--out',type=Path,required=True)
    s.add_argument('--plan',type=Path)
    args=parser.parse_args()
    if args.action=='annotate':
        annotate(args.trial,args.out)
    else:
        result=write_report(args.root,args.annotations,args.out,args.plan)
        print(f"Saved H1 report: {args.out}; {result['original_outcome_report']['attempts']} attempts")


if __name__=='__main__':
    main()
