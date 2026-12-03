"""Separate first-attempt end-to-end results from perception-qualified policy results."""
import argparse
from pathlib import Path

from .h1_eval import binary_summary, check_sidecar, display
from .io_utils import file_sha256, read_json, write_json
from .perception_gate import RULE, utc_now


def metric_tables(records):
    tables = {}
    for condition in ('none', 'low', 'high', 'low_high'):
        tables[condition] = {}
        for arm in ('S', 'SG'):
            rows = [r for r in records if r['arm'] == arm and (r['condition'] in ('low', 'high') if condition == 'low_high' else r['condition'] == condition)]
            tables[condition][arm] = {
                'complete_success': binary_summary([r['original_outcome'] == 'success' for r in rows]),
                'pickup': binary_summary([r.get('pickup_success') for r in rows]),
                'crossing': None if condition == 'none' else binary_summary([r.get('h1_crossing') for r in rows]),
                'perception_pass': binary_summary([r['gate']['passed'] for r in rows])}
    return tables


def select_attempts(audit, plan, formal_root, annotations=None):
    if audit['rule'] != RULE:
        raise ValueError('unknown gate audit')
    formal_root = Path(formal_root).resolve()
    planned = {x['trial_id']: x for x in plan['trials']}
    originals, replacements = {}, {}
    for record in audit['records']:
        path = Path(record['trial_path'])
        if path.parent.parent == formal_root:
            logical_id = record['trial_id']
            is_replacement = False
        elif record.get('replacement_for'):
            parent = Path(record['replacement_for']['trial_path'])
            if parent.parent.parent != formal_root:
                continue
            logical_id = record['replacement_for']['original_trial_id']
            is_replacement = True
        else:
            continue  # practice runs never enter either formal denominator
        if file_sha256(path) != record['trial_sha256']:
            raise ValueError('trial changed after gate audit')
        row = read_json(path)
        if logical_id not in planned or any(str(record.get(k)) != str(planned[logical_id].get(k)) for k in ('arm', 'condition', 'placement', 'pair_id')):
            raise ValueError('attempt does not match planned arm/condition/placement/pair')
        enriched = {**record, 'logical_trial_id': logical_id, 'pickup_success': None, 'h1_crossing': None}
        if annotations is not None:
            note_path = Path(annotations) / (record['trial_id'] + '.json')
            if note_path.exists():
                note = read_json(note_path); check_sidecar(row, path, note)
                enriched.update(pickup_success=note['pickup_success'], h1_crossing=note['obstacle_crossing_success'])
        if record['original_outcome'] == 'perception_failed' and row.get('commands', 0) == 0:
            enriched.update(pickup_success=False, h1_crossing=False if row['condition'] != 'none' else None)
        if is_replacement:
            enriched['started_at_unix_s'] = row.get('started_at_unix_s', 0)
            replacements.setdefault(logical_id, []).append(enriched)
        else:
            if logical_id in originals:
                raise ValueError('duplicate original trial')
            originals[logical_id] = enriched
    eligible, all_replacements, pending = [], [], []
    for logical_id in planned:
        original = originals.get(logical_id)
        extra = sorted(replacements.get(logical_id, []), key=lambda r: (r['started_at_unix_s'], r['trial_id']))
        all_replacements.extend(extra)
        if original is None:
            if extra:
                raise ValueError('replacement without original')
            pending.append(logical_id)
            continue
        if original['gate']['passed']:
            if extra:
                raise ValueError('replacement of a perception-qualified original is forbidden')
            eligible.append(original)
            continue
        qualified = [x for x in extra if x['gate']['passed']]
        if qualified:
            # Always first eligible execution, regardless of outcome.
            chosen = qualified[0]
            if extra.index(chosen) != len(extra) - 1:
                raise ValueError('additional attempt after a qualified policy result')
            eligible.append(chosen)
        else:
            pending.append(logical_id)
    return list(originals.values()), eligible, all_replacements, pending


def make_report(audit_path, plan_path, formal_root, output, annotations=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    audit, plan = read_json(audit_path), read_json(plan_path)
    original, eligible, replacements, pending = select_attempts(audit, plan, formal_root, annotations)
    result = {'rule': RULE, 'created_at_utc': utc_now(), 'audit_sha256': file_sha256(audit_path),
              'plan_sha256': file_sha256(plan_path), 'amendment_timing': 'post-start; after observing trial_011; conditional comparison is exploratory',
              'original_first_attempt_end_to_end': metric_tables(original),
              'perception_qualified_policy': metric_tables(eligible),
              'all_attempts_including_replacements': metric_tables(original + replacements),
              'counts': {'planned': len(plan['trials']), 'original_attempts': len(original),
                         'qualified_selected': len(eligible), 'replacement_attempts': len(replacements)},
              'capture_cost': {'recorded_scene_attempts': sum(r.get('perception_attempts_count') or 0 for r in original + replacements),
                               'recorded_scene_retries': sum(r.get('perception_retry_count') or 0 for r in original + replacements),
                               'legacy_trials_without_attempt_counter': sum(r.get('perception_attempts_count') is None for r in original + replacements)},
              'selected_policy_trials': [{'logical_trial_id': r['logical_trial_id'], 'path': r['trial_path'], 'sha256': r['trial_sha256']} for r in eligible],
              'pending_qualified_trials': pending,
              'paired_policy_comparison': []}
    paired = {}
    for row in eligible:
        key = (row['condition'], str(row['placement']), str(row['pair_id']))
        paired.setdefault(key, {})[row['arm']] = row
    for key, arms in paired.items():
        result['paired_policy_comparison'].append({'condition': key[0], 'placement': key[1], 'pair_id': key[2],
                  'both_perception_qualified': set(arms) == {'S', 'SG'},
                  'S_crossing': arms.get('S', {}).get('h1_crossing'), 'SG_crossing': arms.get('SG', {}).get('h1_crossing')})
    output.mkdir(parents=True)
    write_json(output / 'summary.json', result)
    lines = ['# Perception-qualified policy comparison and end-to-end results', '',
             'Conditional, exploratory analysis added after formal testing began. First planned attempts, replacement costs '
             'and all attempts are retained; an original failure is never replaced by a successful replacement run.',
             'Crossing uses the whole-task no-contact definition from the H1 sidecar; missing annotations stay unknown '
             'and are not inferred from the outcome.', '',
             '| Analysis | Metric | arm | none | low | high | low+high |', '|---|---|---|---|---|---|---|']
    for key, label in (('original_first_attempt_end_to_end', 'Planned first attempt, end to end'),
                       ('perception_qualified_policy', 'Perception-qualified policy'),
                       ('all_attempts_including_replacements', 'All attempts incl. replacements')):
        for metric in ('crossing', 'pickup', 'complete_success', 'perception_pass'):
            for arm in ('S', 'SG'):
                cells = [display(result[key][c][arm][metric]) for c in ('none', 'low', 'high', 'low_high')]
                lines.append('| ' + ' | '.join([label, metric, arm, *cells]) + ' |')
    lines += ['', 'Missing perception-qualified episodes: ' + ', '.join(pending),
              'Paired comparisons are made only when both S and SG have a perception-qualified episode for the same '
              'placement; no paired difference is computed when one is missing.',
              'Rates over all attempts including replacements depend on the number of attempts; they are a workflow-cost '
              'diagnostic only and do not replace the planned end-to-end denominator.']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('audit', 'plan', 'formal-root', 'out'):
        p.add_argument('--' + arg, type=Path, required=True)
    p.add_argument('--annotations', type=Path)
    a = p.parse_args()
    print(make_report(a.audit, a.plan, a.formal_root, a.out, a.annotations)['counts'])


if __name__ == '__main__':
    main()
