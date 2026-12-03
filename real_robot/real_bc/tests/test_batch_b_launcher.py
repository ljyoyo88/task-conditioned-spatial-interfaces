from pathlib import Path

import pytest

import run_batch_b as launcher
from real_bc.io_utils import write_json


def test_order_and_existing_trials_are_never_overwritten(tmp_path):
    plan = {'trials': [{'trial_id': 'trial_001', 'pair_id': 0}, {'trial_id': 'trial_002', 'pair_id': 0}]}
    assert launcher.next_trial(plan, tmp_path) == (plan['trials'][0], 0)
    (tmp_path / 'trial_001').mkdir()
    write_json(tmp_path / 'trial_001/trial.json', {'status': 'complete', 'outcome': 'miss_grasp'})
    assert launcher.next_trial(plan, tmp_path) == (plan['trials'][1], 1)


def test_task_failure_does_not_block_practice_completion(tmp_path):
    binding = {'practice_root': str(tmp_path)}
    for arm in ('S', 'SG'):
        launcher.practice_path(binding, arm).mkdir()
        write_json(launcher.practice_path(binding, arm) / 'trial.json',
                   {'status': 'complete', 'outcome': 'miss_grasp', 'arm': arm,
                    'action_filter': 'fresh_head_ema_0p5', 'smoothing_alpha': 0.5,
                    'temporal_ensemble': False, 'abort_rad': 0.25, 'commands': 5,
                    'exit_shutdown': {'open_confirmed': True, 'completed': True}})
    launcher.check_practices(binding)
    p = launcher.practice_path(binding, 'S') / 'trial.json'
    row = launcher.completed(p.parent)
    row['stop_reason'] = 'fresh_head_raw_joint_jump_over_0.25_rad'
    write_json(p, row)
    with pytest.raises(ValueError, match='controller/safety'):
        launcher.check_practices(binding)


@pytest.mark.parametrize('arm', ['S', 'SG'])
def test_batch_b_uses_same_filter_thresholds_and_frozen_boxes(arm):
    binding = {'python': 'python', 'formal_root': '/new_batch_B', 'target_mesh': 'target.obj',
               'obstacle_mesh': 'obstacle.obj', 'placement_boxes': 'tight.json', 'placement_boxes_sha256': 'abc',
               'tight_box_placements': ['test_low_01', 'test_high_01']}
    plan = {'checkpoints': {arm: {'path': arm + '.pt'}}}
    row = {'arm': arm, 'condition': 'low', 'placement': 'test_low_01', 'pair_id': 5}
    args = launcher.command(binding, plan, row, Path('/new_batch_B/trial_011'))
    assert '--no-temporal-ensemble' in args and '--fresh-head-smoothing' in args
    assert args[args.index('--abort-rad') + 1] == '0.25'
    assert args[args.index('--placement-boxes-sha256') + 1] == 'abc'
    assert '--no-grasp-z-floor' in args and '--no-release-stop' in args


def test_practice_does_not_look_up_formal_only_calibration():
    binding = {'python': 'python', 'formal_root': '/new_batch_B', 'target_mesh': 'target.obj',
               'obstacle_mesh': 'obstacle.obj', 'placement_boxes': 'formal_only.json', 'placement_boxes_sha256': 'abc',
               'tight_box_placements': ['test_low_01', 'test_high_01']}
    plan = {'checkpoints': {'SG': {'path': 'SG.pt'}}}
    row = {'arm': 'SG', 'condition': 'low', 'placement': '1', 'pair_id': 'practice'}
    args = launcher.command(binding, plan, row, Path('/practice/trial'), practice=True)
    assert '--placement-boxes' not in args and '--placement-boxes-sha256' not in args
    assert '--boxes' in args and '--perception-gate' in args
    assert '--fresh-head-smoothing' in args and '--no-temporal-ensemble' in args


def test_none_uses_original_default_boxes_without_borrowing_low_box():
    binding = {'python': 'python', 'formal_root': '/new_batch_B', 'target_mesh': 'target.obj',
               'obstacle_mesh': 'obstacle.obj', 'placement_boxes': 'formal_only.json', 'placement_boxes_sha256': 'abc',
               'tight_box_placements': ['test_low_01', 'test_high_01']}
    plan = {'checkpoints': {'S': {'path': 'S.pt'}}}
    row = {'arm': 'S', 'condition': 'none', 'placement': 'test_none_01', 'pair_id': 0}
    args = launcher.command(binding, plan, row, Path('/batch_B/trial_001'))
    assert '--placement-boxes' not in args and '--placement-boxes-sha256' not in args
    assert '--boxes' in args and '--perception-gate' in args
