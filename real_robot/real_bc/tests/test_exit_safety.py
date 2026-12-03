"""Actual lab shutdown helpers with a simulated follower, never live hardware."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from real_bc.deploy_bc import run_trial
from real_bc.exit_safety import DeploymentSafety, EXIT_OPEN_M
from real_bc.io_utils import file_sha256
from real_bc.lab_interfaces import load_script
from real_bc.tests.test_lab_adapters import RawRobot
from real_bc.tests.test_real_pipeline import FakeClock, FakePolicy
from real_bc.tests.lab_scripts import LAB_SCRIPTS_REASON

SOURCE = Path(os.environ.get('REAL_BC_EXIT_TEST_SAFETY_PATH',
              str(Path(__file__).resolve().parents[1] / 'reference_lab/piper_safety.py')))
pytestmark = pytest.mark.skipif(not SOURCE.is_file(), reason=LAB_SCRIPTS_REASON)


def setup(monkeypatch, *, stuck=False, opening=.03, raw_target=False):
    lab = load_script(SOURCE, 'exit_test_lab_safety')
    clock = FakeClock()
    monkeypatch.setattr(lab, 'time', SimpleNamespace(time=clock, sleep=clock.sleep))
    robot = RawRobot(lab, stuck=stuck)
    robot.q[6] = opening
    robot.connect()
    target = [.01] * 6 + [0.0]
    if raw_target:
        target = (np.asarray(target) * np.array([lab.JOINT_FACTOR] * 6 + [lab.GRIP_FACTOR])).tolist()
    robot.follower_arm.safe_disable_position = target
    final_targets = []

    def safe_disconnect():
        # Reproduce the real driver's final write, which caused the second
        # potential close even after a successful opening/ramp.
        final_targets.append(np.array(robot.follower_arm.safe_disable_position))
        robot.send_action(robot.follower_arm.safe_disable_position)

    robot.follower_arm.safe_disconnect = safe_disconnect
    return robot, DeploymentSafety(lab), clock, final_targets


@pytest.mark.parametrize('raw_target', [False, True])
@pytest.mark.parametrize('opening', [.03, .075])
def test_open_confirmed_before_park_and_final_disconnect_never_closes(monkeypatch, opening, raw_target):
    before = file_sha256(SOURCE)
    robot, safety, clock, final_targets = setup(monkeypatch, opening=opening, raw_target=raw_target)
    original = robot.follower_arm.safe_disable_position
    events = []
    safety.shutdown_with_log(robot, record=events.append, clock=clock, sleep=clock.sleep)
    open_rows = [e for e in events if e['phase'] == 'exit_open']
    assert len(open_rows) >= 3
    for e in open_rows:
        np.testing.assert_allclose(e['command'][:6], [.1] * 6, atol=1e-8)
    gripper = np.array([opening] + [e['command'][6] for e in open_rows])
    assert np.min(np.diff(gripper)) >= -1e-8
    assert np.max(np.diff(gripper)) <= .00300001
    assert open_rows[-1]['consecutive'] == 3
    confirmation = next(e for e in events if e['phase'] == 'exit_open_confirmed')
    assert confirmation['confirmed_opening_m'] >= .069 - 1e-8
    assert confirmation['park_target'][6] >= max(.07, opening)
    assert final_targets[0][6] >= max(.07, opening)
    assert all(q[6] >= max(.07, opening) - 1e-8 for q in robot.sent[len(open_rows):])
    assert robot.disabled and not robot.connected
    assert robot.follower_arm.safe_disable_position is original
    assert safety.exit_report['completed'] and file_sha256(SOURCE) == before


@pytest.mark.parametrize('failure', ['stuck', 'nan', 'send_error', 'ctrl_c'])
def test_failed_open_never_parks_disables_or_falls_back(monkeypatch, failure):
    robot, safety, clock, final_targets = setup(monkeypatch, stuck=failure == 'stuck')
    original = robot.follower_arm.safe_disable_position
    if failure == 'nan':
        robot.q[6] = np.nan
    if failure in ('send_error', 'ctrl_c'):
        def fail(command):
            raise (KeyboardInterrupt() if failure == 'ctrl_c' else OSError('send failed'))
        robot.send_action = fail
    events = []
    with pytest.raises((TimeoutError, ValueError, OSError, KeyboardInterrupt)):
        safety.shutdown_with_log(robot, record=events.append, clock=clock, sleep=clock.sleep)
    assert not safety.exit_report['open_confirmed'] and not safety.exit_report['park_started']
    assert not final_targets and not robot.disabled and not robot.is_connected
    assert robot.follower_arm.safe_disable_position is original
    assert events[-1]['phase'] == 'exit_failed'
    for cmd in robot.sent:
        np.testing.assert_allclose(cmd[:6], [.1] * 6, atol=1e-8)
    assert clock() < 11


def test_delayed_feedback_requires_measured_open_not_just_command(monkeypatch):
    robot, safety, clock, final_targets = setup(monkeypatch, stuck=True)
    send = robot.send_action

    def delayed(command):
        send(command)
        if len(robot.sent) >= 22:
            robot.q = np.array(command)

    robot.send_action = delayed
    events = []
    safety.shutdown_with_log(robot, record=events.append, clock=clock, sleep=clock.sleep)
    rows = [e for e in events if e['phase'] == 'exit_open']
    assert len(rows) >= 24  # target sent earlier; feedback still required
    assert all(e['consecutive'] == 0 for e in rows[:21])
    assert final_targets and safety.exit_report['completed']


def test_failed_park_never_calls_final_disconnect(monkeypatch):
    robot, safety, clock, final_targets = setup(monkeypatch)
    monkeypatch.setattr(safety.lab, 'ramp_follower_to', lambda *args, **kwargs: False)
    with pytest.raises(RuntimeError, match='park_not_confirmed'):
        safety.shutdown_with_log(robot, clock=clock, sleep=clock.sleep)
    assert safety.exit_report['open_confirmed'] and not safety.exit_report['completed']
    assert not final_targets and not robot.disabled and not robot.is_connected


def test_dry_run_with_actual_exit_adapter_sends_nothing(tmp_path, monkeypatch):
    robot, safety, clock, final_targets = setup(monkeypatch)
    # The generic dry-run disconnect is simulated, not LeRobot's implementation.
    robot.disconnect = lambda: setattr(robot, 'is_connected', False)
    row = run_trial(FakePolicy(), robot, safety,
        {'qc': {'perception_failed':False, 'obstacle_bumped':False}}, tmp_path,
        {'condition':'low'}, go=False, steps=1, outcome='aborted', clock=clock, sleep=clock.sleep)
    assert row['dry_run'] and not robot.sent and not final_targets and safety.exit_report is None


@pytest.mark.parametrize('arm', ['S', 'SG'])
@pytest.mark.parametrize('stop', ['enter', 'finish', 'ctrl_c', 'prediction_error', 'normal_end'])
def test_every_live_exit_opens_and_logs_without_changing_policy_commands(tmp_path, monkeypatch, arm, stop):
    robot, safety, clock, final_targets = setup(monkeypatch)
    # run_trial is responsible for connecting.
    robot.is_connected = False
    policy = FakePolicy(command=np.array([.1] * 6 + [.03]))
    policy.config.arm = arm
    policy.checkpoint['common_start_state'] = [.1] * 6 + [.03]
    predictions = []
    def predict(state):
        predictions.append(state.copy())
        if len(predictions) == 3 and stop == 'ctrl_c':
            raise KeyboardInterrupt
        if len(predictions) == 3 and stop == 'prediction_error':
            raise ValueError('prediction failed')
        return np.repeat(policy.command[None], policy.config.horizon, axis=0)
    policy.predict_chunk = predict
    def abort():
        if len(predictions) == 2 and stop in ('enter', 'finish'):
            return 'finish' if stop == 'finish' else True
        return False
    def outcome():
        assert robot.disabled and safety.exit_report['open_confirmed']
        return 'miss_grasp'
    row = run_trial(policy, robot, safety,
        {'qc': {'perception_failed':False, 'obstacle_bumped':False}}, tmp_path,
        {'condition':'low'}, go=True, steps=4, abort=abort, outcome=outcome,
        clock=clock, sleep=clock.sleep)
    events = [json.loads(line) for line in (tmp_path/'control.jsonl').read_text().splitlines()]
    controls = [e for e in events if e['phase'] == 'control']
    for e in controls:
        np.testing.assert_allclose(e['command'], policy.command, atol=1e-7)
    first_exit = next(i for i,e in enumerate(events) if e['phase'] == 'exit_open_start')
    assert not any(e['phase'] == 'control' for e in events[first_exit:])
    assert row['commands'] == {'normal_end':4, 'enter':1, 'finish':1,
                               'ctrl_c':2, 'prediction_error':2}[stop]
    assert row['exit_shutdown']['completed'] and row['exit_shutdown']['open_confirmed']
    assert row['outcome'] == ('miss_grasp' if stop in ('finish','normal_end') else 'aborted')
    assert final_targets[0][6] >= EXIT_OPEN_M
