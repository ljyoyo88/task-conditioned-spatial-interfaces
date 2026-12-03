import copy
from pathlib import Path

import pytest

from real_bc.io_utils import file_sha256, write_json
from real_bc.perception_gate import RULE
from real_bc.perception_gate_audit import audit_trial
from real_bc.perception_eval_summary import select_attempts
from real_bc.tests.test_perception_gate import fixture


def trial(path, *, trial_id='trial_001', outcome='success', replacement_for=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {'trial_id': trial_id, 'run_id': path.parent.parent.name, 'status': 'complete',
           'dry_run': False, 'arm': 'SG', 'condition': 'none', 'placement': 'test',
           'seed': 17, 'pair_id': '1', 'outcome': outcome, 'commands': 10, 'started_at_unix_s': 1,
           'replacement_for': replacement_for}
    write_json(path, row)
    return row


def test_audit_includes_success_and_failure_without_modifying_originals(fixture, tmp_path):
    p, ref = fixture
    for i, outcome in enumerate(('success', 'wrong_place', 'aborted')):
        path = tmp_path / 'eval' / f'trial_{i:03d}' / 'trial.json'
        trial(path, trial_id=path.parent.name, outcome=outcome)
        write_json(path.parent / 'policy_perception.json', p)
        before = file_sha256(path)
        verdict = audit_trial(path, ref)
        assert verdict['gate']['passed']
        assert verdict['original_outcome'] == outcome
        assert file_sha256(path) == before


def test_trial011_correction_is_a_separate_hash_bound_value(fixture, tmp_path):
    p, ref = fixture
    path = tmp_path / 'real_v3_d2_formal_1031/trial_011/trial.json'
    trial(path, trial_id='trial_011', outcome='initialization_failed')
    before = file_sha256(path)
    result = audit_trial(path, ref)
    assert result['effective_outcome'] == 'perception_failed'
    assert result['original_outcome'] == 'initialization_failed'
    assert result['trial_sha256'] == before == file_sha256(path)
    assert not result['gate']['passed']


def test_qualified_failure_cannot_be_replaced_with_a_success(fixture, tmp_path):
    p, ref = fixture
    formal = tmp_path / 'formal'
    original = formal / 'trial_001/trial.json'
    row = trial(original, outcome='miss_grasp')
    write_json(original.parent / 'policy_perception.json', p)
    record = audit_trial(original, ref)
    plan = {'trials': [{k: row[k] for k in ('trial_id', 'arm', 'condition', 'placement', 'pair_id')}]}
    first, selected, extra, pending = select_attempts({'rule': RULE, 'records': [record]}, plan, formal)
    assert selected[0]['original_outcome'] == 'miss_grasp' and not pending
    replacement = tmp_path / 'replacements/trial_001_r01/trial.json'
    trial(replacement, trial_id='trial_001_r01', replacement_for={'trial_path': str(original), 'original_trial_id': 'trial_001'})
    write_json(replacement.parent / 'policy_perception.json', p)
    second = audit_trial(replacement, ref)
    with pytest.raises(ValueError, match='qualified original'):
        select_attempts({'rule': RULE, 'records': [record, second]}, plan, formal)


def test_original_end_to_end_failure_remains_when_replacement_succeeds(fixture, tmp_path):
    p, ref = fixture
    formal = tmp_path / 'formal'; original = formal / 'trial_001/trial.json'
    row = trial(original, outcome='initialization_failed')
    record = audit_trial(original, ref)  # no perception: fails closed
    plan = {'trials': [{k: row[k] for k in ('trial_id', 'arm', 'condition', 'placement', 'pair_id')}]}
    replacement = tmp_path / 'replacements/trial_001_r01/trial.json'
    trial(replacement, trial_id='trial_001_r01', replacement_for={'trial_path': str(original), 'original_trial_id': 'trial_001'})
    write_json(replacement.parent / 'policy_perception.json', p)
    second = audit_trial(replacement, ref)
    first, selected, extra, pending = select_attempts({'rule': RULE, 'records': [record, second]}, plan, formal)
    assert first[0]['original_outcome'] == 'initialization_failed'
    assert selected[0]['original_outcome'] == 'success' and len(extra) == 1 and not pending
    original.write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        select_attempts({'rule': RULE, 'records': [record, second]}, plan, formal)
