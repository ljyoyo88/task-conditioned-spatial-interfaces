"""Read-only binding to completed SG; no SG weights are loaded or executed."""
from .core import read, sha

ALLOWED_CONFIG_DIFFERENCES = {'name', 'status', 'arm', 'input_arm', 'run_note',
                              'max_preflight_seconds', 'training_authorized'}


def verify_pairing(bundle, c):
    baseline = read(bundle/'pairing/sg_config.json')
    new = read(bundle/'rank1_controlled/smolvla_s_only/config.json')
    for key in set(baseline) | set(new):
        if key not in ALLOWED_CONFIG_DIFFERENCES and baseline.get(key) != new.get(key):
            raise RuntimeError('Unpaired training setting: '+key)
    if c['arm'] != 'S_only' or c['input_arm'] != 'S' or c['max_preflight_updates'] != 4:
        raise RuntimeError('Invalid S-only arm or disposable-update limit')
    result = read(bundle/'pairing/sg_result.json')
    if (result['status'] != 'COMPLETE' or result['training']['updates'] != 12000 or
            not result['evaluation']['capability_gate_passed']):
        raise RuntimeError('Expected the completed, qualified SG reference')
    parent = read(bundle/'pairing/sg_manifest.json')
    for path, expected in parent['files'].items():
        if path.startswith(('data/', 'scene/')) or path in ('evaluation_construction.json',):
            if sha(bundle/path) != expected:
                raise RuntimeError('Paired data or scene changed: '+path)
    plan = read(bundle/'evaluation_plan.json')
    old = read(bundle/'pairing/sg_evaluation_plan.json')
    if len(plan) != len(old) or len(plan) != 7:
        raise RuntimeError('Expected the same seven planned cases')
    for a, b in zip(plan, old, strict=True):
        if (a['arm'] != 'S_only' or a['episode_id'] != b['episode_id'].replace('SG_positive_', 'S_only_', 1) or
                any(a[k] != b[k] for k in b if k not in ('arm', 'episode_id'))):
            raise RuntimeError('Paired evaluation plan changed')
    return {'status': 'PASS', 'paired_sg_manifest_sha256': sha(bundle/'pairing/sg_manifest.json'),
            'same_data_scene_optimizer_budget_seeds': True, 'ablation': 'zero normalized slots[2:10,:]'}


def compare_seen(bundle, out, seen):
    reference = read(bundle/'pairing/sg_seen.json')
    rows = []
    for case in seen:
        sg = next(r for r in reference if r['case']['state_id'] == case['state_id'] and
                  r['case']['target'] == case['target'])
        rows.append({'state_id': case['state_id'], 'target': case['target'],
                     'S_clean_success': case['clean_success'], 'SG_clean_success': sg['case']['clean_success'],
                     'S_steps': case['steps'], 'SG_steps': sg['case']['steps'],
                     'S_metrics': read(out/'episodes'/case['episode_id']/'stage_metrics.json'),
                     'SG_metrics': sg['metrics']})
    return {'rows': rows, 'S_successes': sum(r['S_clean_success'] for r in rows),
            'SG_successes': sum(r['SG_clean_success'] for r in rows), 'paired_trials': len(rows),
            'scope': 'Single-seed paired seen-scene S versus SG; conditional on retained target/destination geometry. No unseen generalization or population-level attribution.'}
