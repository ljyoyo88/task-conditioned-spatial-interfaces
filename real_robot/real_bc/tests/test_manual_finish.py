import io
import json

import numpy as np
import pytest

from real_bc import deploy_bc
from real_bc.tests.test_real_pipeline import FakeClock, FakePolicy, MockRobot, TrackingSafety
from real_bc.tests.test_release_stop import LinearFK, make_audit, state


@pytest.mark.parametrize('arm', ['S', 'SG'])
@pytest.mark.parametrize('during_prediction', [False, True])
@pytest.mark.parametrize('label', ['success', 'wrong_place'])
def test_manual_finish_sends_no_extra_command_then_shutdown_then_operator_label(
        tmp_path, arm, during_prediction, label):
    policy, robot, safety, clock = FakePolicy(), MockRobot(state(.07)), TrackingSafety(), FakeClock()
    policy.config.arm = arm
    policy.checkpoint.update(common_start_state=state(.07).tolist(), min_flange_z_mm=200,
                             z_floor_calibration={'min_flange_z_mm':200, 'fk':LinearFK.metadata})
    report, _, _, _ = make_audit(labels=False)
    ready = [False]
    predictions = []

    def predict(q):
        predictions.append(q.copy())
        if during_prediction and len(predictions) == 3:
            ready[0] = True
        return np.repeat(q[None], policy.config.horizon, axis=0)

    def abort():
        if ready[0] or (not during_prediction and len(robot.sent) == 3):
            return 'finish'
        return False

    answers = []
    def outcome():
        assert safety.shutdowns == 1 and not robot.connected
        assert len(robot.sent) == 3  # ramp + 2 sends, never the pending third command
        answers.append(label)
        return label

    policy.predict_chunk = predict
    row = deploy_bc.run_trial(policy, robot, safety,
        {'qc':{'perception_failed':False, 'obstacle_bumped':False}}, tmp_path,
        {'condition':'low'}, go=True, steps=10, clock=clock, sleep=clock.sleep,
        abort=abort, outcome=outcome, fk=LinearFK(), release_shadow=True,
        release_stop=False, release_stop_calibration=report['calibration'])
    assert row['stop_reason'] == 'operator_finished' and row['outcome'] == label
    assert row['commands'] == row['release_shadow_checks'] == 2 and answers == [label]
    assert len(predictions) == (3 if during_prediction else 2)
    assert not row['release_stop'] and not row['release_stop_triggered']
    logs = [json.loads(line) for line in (tmp_path/'control.jsonl').read_text().splitlines()]
    event = next(r for r in logs if r['phase'] == 'operator_stop')
    assert event['step'] == 2 and event['commands'] == 2 and event['elapsed_s'] >= 0
    assert event['reason'] == 'operator_finished'


@pytest.mark.parametrize('text,expected', [('f\n','finish'), ('F\n','finish'), ('\n',True), ('x\n',True), ('',False)])
def test_terminal_finish_and_abort_are_distinct(monkeypatch, text, expected):
    stream = io.StringIO(text)
    monkeypatch.setattr(stream, 'isatty', lambda: True)
    monkeypatch.setattr(deploy_bc.sys, 'stdin', stream)
    monkeypatch.setattr(deploy_bc.select, 'select', lambda *args: ([stream], [], []))
    assert deploy_bc.EnterAbort()() == expected


@pytest.mark.parametrize('failure', ['unsafe_prediction', 'timeout'])
def test_finish_cannot_override_safety_abort_or_hard_timeout(tmp_path, failure):
    policy, robot, safety, clock = FakePolicy(), MockRobot(state(.07)), TrackingSafety(), FakeClock()
    policy.checkpoint.update(common_start_state=state(.07).tolist(), time_limit_s=.05,
                             min_flange_z_mm=200, z_floor_calibration={'min_flange_z_mm':200, 'fk':LinearFK.metadata})
    requested = [False]
    def predict(q):
        requested[0] = True
        chunk = np.repeat(q[None], policy.config.horizon, axis=0)
        if failure == 'unsafe_prediction':
            chunk[:, 0] += 1
        else:
            clock.sleep(.1)
        return chunk
    def forbidden_outcome():
        raise AssertionError('Forced abort/timeout must not ask for a replacement outcome')
    policy.predict_chunk = predict
    row = deploy_bc.run_trial(policy, robot, safety,
        {'qc':{'perception_failed':False,'obstacle_bumped':False}}, tmp_path,
        {'condition':'low'}, go=True, steps=5, clock=clock, sleep=clock.sleep, fk=LinearFK(),
        abort=lambda: 'finish' if requested[0] else False, outcome=forbidden_outcome)
    assert row['outcome'] == ('aborted' if failure == 'unsafe_prediction' else 'timeout')
    assert row['commands'] == 0 and len(robot.sent) == 1 and safety.shutdowns == 1
