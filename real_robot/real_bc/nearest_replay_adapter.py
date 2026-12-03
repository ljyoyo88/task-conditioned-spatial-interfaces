"""Execute the unchanged lab replay main with explicit deployment adapters.

The lab owns its sample loop. This module supplies one robot, the common-start
ramp, command safeguards, logging, keyboard stop and open-before-park exit.
"""
import importlib.util
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from .deploy_bc import limit_command
from .features import finite_array
from .io_utils import file_sha256

LAB_REPLAY_SHA = '3fbd036bf9036ab1d6c4549878071d0461b1f4d4c2acbf596bba2f4805fe48dd'


class ReplayStopped(RuntimeError):
    pass


class ReplayAdapter:
    def __init__(self, robot, safety, common, trajectory, alignment_frames, hz, guard,
                 *, record, abort=lambda: False, shadow=None, clock=time.monotonic,
                 sleep=time.sleep, emit=print, start_kind='checkpoint_common_start',
                 park_prompt=None):
        self.robot, self.safety = robot, safety
        self.common = finite_array(common, (7,), 'common start')
        self.trajectory, self.alignment_frames = np.asarray(trajectory), alignment_frames
        self.hz, self.guard, self.shadow = hz, guard, shadow
        self.record, self.abort, self.clock, self.sleep, self.emit = record, abort, clock, sleep, emit
        self.phase = 'before_connect'
        self.connected_attempted = False
        self.exit_attempted = False
        self.previous = self.common.copy()
        self.index = 0
        self.floor_triggers = 0
        self.stop_reason = None
        self.started = None
        self.start_kind = start_kind
        self.park_prompt = park_prompt
        self.exit_wait_report = None

    def __getattr__(self, name):
        return getattr(self.robot, name)

    @property
    def is_connected(self):
        return self.robot.is_connected

    @is_connected.setter
    def is_connected(self, value):
        self.robot.is_connected = value

    def check_stop(self):
        request = self.abort()
        if request:
            self.stop_reason = 'operator_finished' if request == 'finish' else 'operator_abort'
            raise ReplayStopped(self.stop_reason)

    def read(self):
        state = finite_array(self.safety.read_state(self.robot), (7,), 'replay measured state')
        if not self.safety.state_is_sane(state):
            raise ValueError('replay_state_not_sane')
        return state

    def connect(self):
        self.connected_attempted = True
        self.phase = 'state_wait'
        self.robot.connect()
        started, consecutive = self.clock(), 0
        while consecutive < 5:
            self.check_stop()
            if self.clock() - started > 10:
                raise TimeoutError('state_never_sane_for_five_reads')
            state = self.safety.read_state(self.robot)
            sane = bool(self.safety.state_is_sane(state))
            consecutive = consecutive + 1 if sane else 0
            self.record({'phase': 'state_wait', 'sane': sane, 'consecutive': consecutive,
                         'state': np.asarray(state).tolist() if sane else None})
            self.sleep(min(.1, 1/self.hz))
        if not self.safety.state_is_sane(self.common):
            raise ValueError('common_start_pose_is_unsafe')
        self.phase = 'start_alignment'
        reached = self.safety.ramp_follower_to(self, self.common, fps=self.hz)
        state = self.read()
        self.record({'phase': 'start_ramp', 'reached': bool(reached), 'fps': self.hz,
                     'start_kind':self.start_kind,
                     'target': self.common.tolist(), 'state': state.tolist()})
        if (not reached or np.max(np.abs(state[:6]-self.common[:6])) > np.deg2rad(1)
                or abs(state[6]-self.common[6]) > .001+1e-9):
            raise RuntimeError('start_ramp_failed_or_timed_out')
        self.check_stop()
        self.previous = self.common.copy()
        self.phase = 'lab_start_hold'

    def send_action(self, command):
        command = finite_array(command, (7,), 'lab replay command')
        if self.phase == 'exit':
            return self.robot.send_action(torch.tensor(command, dtype=torch.float32))
        self.check_stop()
        if self.phase != 'playback':
            result = self.robot.send_action(torch.tensor(command, dtype=torch.float32))
            self.record({'phase': self.phase, 'command': command.tolist()})
            return result
        if self.index >= len(self.trajectory):
            raise ValueError('Lab replay sent extra trajectory commands')
        raw = self.trajectory[self.index]
        state = self.read()
        self.guard.observe(state)
        # Native replay checks against its unprojected last command. Retain that
        # check, and also enforce the frozen abort against our actual final send.
        limit_command(raw, self.previous, .25)
        requested = limit_command(command, self.previous, .25)
        final, diagnostic = self.guard.project(requested, self.previous)
        if not self.safety.state_is_sane(final):
            raise ValueError('projected_replay_command_not_sane')
        self.floor_triggers += int(diagnostic['triggered'])
        elapsed = self.clock() - self.started
        if self.shadow:
            shadow_event = self.shadow.observe(state, step=self.index, elapsed_s=elapsed,
                                               monotonic_s=self.clock(), unix_s=time.time())
            if shadow_event:
                self.record({'phase': 'release_shadow', **shadow_event})
        self.check_stop()
        wire = torch.tensor(final, dtype=torch.float32)
        self.robot.send_action(wire)
        self.record({'phase': 'control', 'step': self.index, 'elapsed_s': elapsed,
                     'segment': 'alignment' if self.index < self.alignment_frames else 'demonstration',
                     'demo_frame': self.index-self.alignment_frames,
                     'state': state.tolist(), 'raw_command': raw.tolist(), 'lab_command': command.tolist(),
                     'previous_command': self.previous.tolist(), 'command': wire.tolist(),
                     'z_floor': diagnostic, 'sent': True})
        self.previous = wire.numpy().astype(np.float64)
        self.index += 1

    def begin_playback(self):
        self.phase = 'playback'
        self.started = self.clock()
        self.emit('Running replay: f + Enter = finish; Enter or Ctrl-C = abort; exit opens gripper before parking.')

    def checked_sleep(self, seconds):
        self.check_stop()
        self.sleep(seconds)

    def close(self):
        if not self.connected_attempted or self.exit_attempted:
            return
        self.exit_attempted = True
        finished = (self.stop_reason == 'operator_finished' or
                    (self.index == len(self.trajectory) and self.stop_reason is None
                     and sys.exc_info()[0] is None))
        if finished and self.park_prompt is not None:
            # The servo retains its last target. Do not send any new command,
            # open the gripper, or park while the operator clears the obstacle.
            self.phase = 'exit_wait'
            started = self.clock()
            report = self.exit_wait_report = {
                'rule': 'operator_clear_obstacle_before_shutdown_v1',
                'reason': self.stop_reason or 'demonstration_completed',
                'confirmed': False, 'last_command': self.previous.tolist(),
                'started_monotonic_s': started,
            }
            self.record({'phase': 'exit_wait_start', **report})
            try:
                while self.park_prompt(
                    '[exit wait] Replay stopped; holding last target. Clear the obstacle, '
                    'then press Enter to OPEN gripper and PARK: ').strip():
                    self.emit('[exit wait] Waiting for an empty Enter; no return motion yet.')
                report.update(confirmed=True, elapsed_s=self.clock()-started,
                              confirmed_monotonic_s=self.clock())
                self.record({'phase': 'exit_wait_confirmed', **report})
            except BaseException as exc:
                # EOF/Ctrl-C is not permission to return. Prevent destructor
                # disconnect and the enclosing finally from bypassing the wait.
                self.stop_reason = 'exit_clearance_not_confirmed'
                report.update(error=type(exc).__name__+': '+str(exc), elapsed_s=self.clock()-started)
                self.safety.neutralize_del(self.robot)
                self.record({'phase': 'exit_wait_cancelled', **report})
                self.emit('[exit wait] Not confirmed; no automatic park or disable. Arm remains holding.')
                raise
        self.phase = 'exit'
        self.safety.shutdown_with_log(self, record=self.record, clock=self.clock,
                                      sleep=self.sleep, fps=self.hz, emit=self.emit)


def run_lab_replay(path, episode_path, adapter, *, prompt=input):
    """Invoke the audited lab main; no real LeRobot import through the lab script.

    Caller supplies a real robot only AFTER live confirmation, or a mock. The
    original lab dry-run is never invoked because it still connects hardware.
    """
    path = Path(path)
    if file_sha256(path) != LAB_REPLAY_SHA:
        raise ValueError('Unaudited replay_demo.py; refuse live execution')
    shim = ModuleType('piper_safety')
    shim.read_state = lambda robot: adapter.safety.read_state(adapter.robot)
    shim.state_is_sane = adapter.safety.state_is_sane
    shim.shutdown = lambda robot: adapter.close()
    shim.neutralize_del = lambda robot: adapter.safety.neutralize_del(adapter.robot)
    factory = ModuleType('lerobot.common.robot_devices.robots.utils')

    def make_robot(name, *, inference_time, cameras):
        if name != 'piper' or inference_time is not True or cameras != {}:
            raise ValueError('Unexpected lab robot factory arguments')
        return adapter

    factory.make_robot = make_robot
    argv = [str(path), str(episode_path), '--go', '--use', 'action', '--slow', '1',
            '--fps', repr(float(adapter.hz)), '--ramp_s', '0',
            '--max_dq', '.05', '--max_dg', '.005', '--abort_dq', '.25']

    def start_prompt(message):
        answer = prompt(message)
        adapter.begin_playback()
        return answer

    with patch.dict(sys.modules, {'piper_safety': shim,
                                 'lerobot.common.robot_devices.robots.utils': factory}), patch.object(sys, 'argv', argv):
        spec = importlib.util.spec_from_file_location('_audited_lab_nn_replay', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.time = SimpleNamespace(sleep=adapter.checked_sleep)
        module.input = start_prompt
        try:
            module.main()
            adapter.stop_reason = 'demonstration_completed'
        except BaseException as exc:
            if adapter.stop_reason is None:
                adapter.stop_reason = type(exc).__name__ + ': ' + str(exc)
            raise
        finally:
            # Lab's connect/state-wait occurs outside its try/finally. Cover it.
            adapter.close()
