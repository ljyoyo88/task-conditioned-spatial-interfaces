"""Pair original data/settings and bind the sole G intervention before execution."""
from pathlib import Path
import numpy as np
from .core import read, sha
from .conditioning import DonorBank, training_schedule

ALLOWED = {'name', 'status', 'arm', 'run_note', 'training_authorized',
           'max_preflight_seconds', 'max_evaluation_seconds', 'max_startup_attempts',
           'max_policy_steps', 'simulation_allowed', 'training_donor_seed', 'evaluation_donor_seed'}


def verify_pairing(bundle, c):
    bundle = Path(bundle)
    baseline = read(bundle/'pairing/sg_config.json')
    new = read(bundle/'rank1_controlled/smolvla_sgshuffle/config.json')
    for key in set(baseline) | set(new):
        if key not in ALLOWED and baseline.get(key) != new.get(key):
            raise RuntimeError('Unpaired setting: ' + key)
    if c['max_updates'] != 12000 or c['max_preflight_updates'] != 4 or c['arm'] != 'SGshuffle':
        raise RuntimeError('Unexpected training budget or arm')
    original = read(bundle/'pairing/sg_manifest.json')
    for rel, expected in original['files'].items():
        if rel.startswith(('data/', 'scene/', 'rank1_controlled/smolvla_sg_probe/',
                           'rank1_controlled/smolvla_sg_positive/')):
            if sha(bundle/rel) != expected:
                raise RuntimeError('Paired data/scene/backbone/SG source changed: ' + rel)
    donor = DonorBank(bundle)
    for name, expected in donor.manifest['source_files'].items():
        if sha(bundle/'data'/name) != expected:
            raise RuntimeError('Donor source mismatch: ' + name)
    rows = read(bundle/'data/training_manifest.json')['rows']
    assert [r['key'] for r in rows] == [f'e{i:03d}' for i in range(12)]
    with np.load(bundle/'data/train_interface.npz', allow_pickle=False) as f:
        for row in rows:
            np.testing.assert_array_equal(donor.arrays[row['key']], f[row['key']+'_slots'][0, 2:])
    with np.load(bundle/'shuffle/training_donors.npz', allow_pickle=False) as f:
        np.testing.assert_array_equal(f['choices'], training_schedule(c['max_updates'], c['training_donor_seed']))
    plan = read(bundle/'evaluation_plan.json')
    old = read(bundle/'pairing/sg_evaluation_plan.json')
    a1 = read(bundle/'pairing/a1_evaluation_plan.json')['SG']
    refs = old[:6] + a1 + old[6:]
    assert len(plan) == len(refs) == 13
    rng = np.random.Generator(np.random.PCG64(c['evaluation_donor_seed']))
    declared = read(bundle/'shuffle/evaluation_donors_original_a0.json')['mapping']
    for i, (case, ref) in enumerate(zip(plan, refs, strict=True)):
        for key in ('state_id', 'target', 'condition', 'prompt'):
            assert case[key] == ref[key], (key, case)
        assert case['arm'] == 'SGshuffle'
        assert case['kind'] == ('repeat' if i == 12 else 'seen')
        selected = donor.pools[case['target']][int(rng.integers(0, 6))] if i < 12 else plan[0]['donor_id']
        assert case['donor_id'] == selected
        if i < 6:
            assert selected == declared[i]['donor_id']
        if i < 6 or i == 12:
            assert case['episode_id'] == ref['episode_id'].replace('SG_positive_', 'SGshuffle_', 1)
    construction = read(bundle/'evaluation_construction.json')
    original_construction = read(bundle/'pairing/sg_evaluation_construction.json')
    a1_construction = read(bundle/'pairing/a1_evaluation_construction.json')
    assert {k:v for k,v in construction.items() if k != 'states'} == {k:v for k,v in original_construction.items() if k != 'states'}
    assert construction['states'] == original_construction['states'] + a1_construction['states']
    for rel, expected in read(bundle/'pairing/a1_scene_hashes.json').items():
        assert sha(bundle/rel) == expected
    return {'status':'PASS', 'same_training_data_and_model_settings':True,
            'donors_from_original_training_anchor0_only':True, 'original_a0_donors_unchanged':True,
            'training_rng':'Independent PCG64(9017), indexed by optimizer step for exact resume',
            'formal_evaluation_cases':12, 'fresh_repeats':1}


def compare_seen(bundle, out, seen):
    references = read(bundle/'pairing/historical_results.json')
    rows = []
    for case in seen:
        key = case['state_id'] + ':' + case['target']
        rows.append({'state_id':case['state_id'], 'target':case['target'], 'donor_id':case['donor_id'],
                     'donor_state_id':case['donor_state_id'], 'SGshuffle_clean_success':case['clean_success'],
                     'SGshuffle_steps':case['steps'], 'historical':references[key],
                     'SGshuffle_metrics':read(out/'episodes'/case['episode_id']/'stage_metrics.json')})
    return {'rows':rows, 'scope':'Historical S/SG references, not concurrently rerun; single training seed and donor schedule.'}
