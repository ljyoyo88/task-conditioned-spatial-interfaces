"""Run the original lab loop with fake CAN; never connect hardware."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from real_bc.exit_safety import DeploymentSafety
from real_bc.lab_interfaces import load_script
from real_bc.nearest_replay_adapter import ReplayAdapter, run_lab_replay
from real_bc.retrieval_preflight import MockClock, MockRobot
from real_bc.tests.test_retrieval_r import dataset, FK, LAB
from real_bc.z_floor import ZFloorGuard
from real_bc.tests.lab_scripts import requires_lab_scripts

pytestmark = requires_lab_scripts


def simulate(dataset, mode, *, wait=True):
    c, _, root = dataset
    episode = root/'ep_002_high'
    with np.load(episode/'lowdim.npz') as data:
        trajectory = data['action'].copy()
    if mode == 'native_error':
        trajectory[5, 0] = .6
        np.savez(episode/'lowdim.npz', action=trajectory, state=trajectory)
    clock = MockClock()
    lab = load_script(LAB/'piper_safety.py', '_wait_test_lab')
    lab.time = SimpleNamespace(time=clock, sleep=clock.sleep)
    robot = MockRobot(lab, c['common_start_state'])
    safety = DeploymentSafety(lab)
    events, prompts = [], []

    def prompt(message):
        assert '[exit wait]' in message
        assert safety.exit_report is None and not robot.disabled
        assert not any(e['phase'].startswith('exit_open') for e in events)
        assert adapter.index == (3 if mode == 'finish' else len(trajectory))
        before = [q.copy() for q in robot.sent]
        clock.sleep(8)
        np.testing.assert_array_equal(robot.sent, before)
        prompts.append(message)
        if mode == 'ctrl_c':
            raise KeyboardInterrupt()
        if mode == 'eof':
            raise EOFError()
        return 'not ready' if len(prompts) == 1 else ''

    def abort():
        if adapter.phase == 'playback' and adapter.index == 3:
            return 'finish' if mode == 'finish' else mode == 'abort'
        return False

    adapter = ReplayAdapter(robot, safety, trajectory[0], trajectory, 0, 30,
        ZFloorGuard(155, FK(), 5, grasp_floor_enabled=False), record=events.append,
        abort=abort, clock=clock, sleep=clock.sleep, emit=lambda _:None,
        park_prompt=prompt if wait else None)
    error = None
    try:
        run_lab_replay(LAB/'replay_demo.py', episode, adapter, prompt=lambda _:'')
    except BaseException as exc:
        error = exc
    # A second close (including enclosing finally) cannot send again.
    count = len(robot.sent)
    adapter.close()
    assert len(robot.sent) == count
    return adapter, robot, safety, events, prompts, error


@pytest.mark.parametrize('mode', ['normal', 'finish'])
def test_wait_before_any_shutdown_command_and_only_empty_enter_confirms(dataset, mode):
    adapter, robot, safety, events, prompts, error = simulate(dataset, mode)
    assert len(prompts) == 2 and adapter.exit_wait_report['confirmed']
    assert adapter.exit_wait_report['elapsed_s'] == pytest.approx(16)
    phases = [e['phase'] for e in events]
    assert phases.index('exit_wait_start') < phases.index('exit_wait_confirmed') < phases.index('exit_open_start')
    assert safety.exit_report['completed'] and robot.disabled and robot.q[6] >= .069
    assert (error is None) == (mode == 'normal')


@pytest.mark.parametrize('mode', ['ctrl_c', 'eof'])
def test_cancelled_wait_never_parks_or_disables_through_finally(dataset, mode):
    adapter, robot, safety, events, prompts, error = simulate(dataset, mode)
    assert isinstance(error, KeyboardInterrupt if mode == 'ctrl_c' else EOFError)
    assert safety.exit_report is None and not robot.disabled
    assert not robot.is_connected  # destructor neutralized; physical motors unchanged
    assert adapter.stop_reason == 'exit_clearance_not_confirmed'
    assert not adapter.exit_wait_report['confirmed']
    assert events[-1]['phase'] == 'exit_wait_cancelled'
    assert not any(e['phase'].startswith('exit_open') for e in events)


@pytest.mark.parametrize('mode', ['abort', 'native_error'])
def test_abort_keeps_immediate_open_exit(dataset, mode):
    adapter, robot, safety, events, prompts, error = simulate(dataset, mode)
    assert error is not None and not prompts and adapter.exit_wait_report is None
    assert safety.exit_report['completed'] and robot.disabled and robot.q[6] >= .069


def test_wait_does_not_change_any_playback_command(dataset):
    waited = simulate(dataset, 'normal')
    previous = simulate(dataset, 'normal', wait=False)
    for field in ('raw_command', 'lab_command', 'command'):
        np.testing.assert_array_equal(
            [e[field] for e in waited[3] if e['phase'] == 'control'],
            [e[field] for e in previous[3] if e['phase'] == 'control'])


def test_new_release_uses_unchanged_existing_plan(tmp_path, monkeypatch):
    import run_batch_r as launcher
    root = tmp_path/'new_release'; root.mkdir()
    plan = {'batch':'R', 'frozen_code':'/original/release', 'bindings':{},
            'trials':[{'arm':'SG'} for _ in range(10)]}
    (root/'plan_R.json').write_text(json.dumps(plan))
    manifest = {'files':{}, 'frozen_code':str(root), 'plan_frozen_code':'/original/release'}
    (root/'release_manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr(launcher, 'HERE', root)
    assert launcher.verify()[0] == plan
    dependency=tmp_path/'bound_checkpoint';dependency.write_text('original')
    manifest['execution_bindings']={str(dependency):launcher.sha(dependency)}
    (root/'release_manifest.json').write_text(json.dumps(manifest))
    assert launcher.verify()[0] == plan
    dependency.write_text('changed')
    with pytest.raises(ValueError, match='execution input'):
        launcher.verify()
    manifest['frozen_code'] = '/wrong/release'
    (root/'release_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='directory'):
        launcher.verify()
