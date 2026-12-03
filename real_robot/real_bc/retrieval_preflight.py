"""CPU-only exact lab replay loop with fake CAN, before any live construction."""
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .exit_safety import DeploymentSafety
from .io_utils import file_sha256
from .lab_interfaces import load_script
from .nearest_replay_adapter import ReplayAdapter, run_lab_replay
from .z_floor import ZFloorGuard


def source_trajectory(selection):
    path=Path(selection['episode_path'])/'lowdim.npz'
    if file_sha256(path)!=selection['source_sha256']['lowdim.npz']:
        raise ValueError('Selected source trajectory hash changed')
    with np.load(path,allow_pickle=False) as data:
        action=np.asarray(data['action'],dtype=float)
        first_state=np.asarray(data['state'][0],dtype=float)
    if action.ndim!=2 or action.shape[1]!=7 or not len(action) or not np.isfinite(action).all():
        raise ValueError('Invalid selected source action')
    return action, dict(source_column='action', source_data='derived follower next-state targets',
        source_path=str(path),source_sha256=file_sha256(path), source_frames=len(action),
        source_start_index=0, source_stop_index_exclusive=len(action),
        source_first_action=action[0].tolist(),source_first_measured_state=first_state.tolist(),
        start_action_vs_measured_max_joint_deg=float(np.degrees(np.abs(action[0,:6]-first_state[:6]).max())),
        start_action_vs_measured_gripper_mm=float(abs(action[0,6]-first_state[6])*1000),
        translation_applied=False, rotation_applied=False, trimmed=False, alignment_prepended=False,
        start_rule='feedback_ramp_to_selected_action0; separate from source playback')


class MockClock:
    def __init__(self):self.now=0.
    def __call__(self):return self.now
    def sleep(self,seconds):self.now+=seconds


class MockRobot:
    """Never imports LeRobot/SDK CAN classes. Feedback follows commands exactly."""
    def __init__(self,lab,start):
        self.lab=lab; self.q=np.array(start,dtype=float); self.is_connected=False
        self.disabled=False;self.sent=[]
        self.follower_arm=SimpleNamespace(safe_disable_position=[0.]*6+[.00001],
            safe_disconnect=self.safe_disconnect,connect=self.disable)
    def connect(self):self.is_connected=True
    def disable(self,*,enable):
        if enable is not False:raise ValueError('mock disable only')
        self.disabled=True
    def safe_disconnect(self):
        if self.follower_arm.safe_disable_position[6]<.069:
            raise RuntimeError('Closed-gripper park reached mock driver')
        self.send_action(self.follower_arm.safe_disable_position)
    def send_action(self,q):
        self.q=np.asarray(q,dtype=float).copy();self.sent.append(self.q.copy())
    def capture_observation(self):
        return {'observation.state':self.q*np.array([self.lab.JOINT_FACTOR]*6+[self.lab.GRIP_FACTOR])}


def check_trajectory(selection, checkpoint, replay_script, safety_script, *, fk=None):
    trajectory, info=source_trajectory(selection)
    clock=MockClock()
    lab=load_script(Path(safety_script),'_retrieval_mock_safety')
    lab.time=SimpleNamespace(time=clock,sleep=clock.sleep)
    robot=MockRobot(lab,checkpoint['common_start_state'])
    safety=DeploymentSafety(lab)
    guard=ZFloorGuard.from_checkpoint(checkpoint,fk,margin_mm=5,grasp_floor_enabled=False)
    controls=[]
    adapter=ReplayAdapter(robot,safety,trajectory[0],trajectory,0,checkpoint['control_hz'],guard,
        record=lambda e:controls.append(e) if e['phase']=='control' else None,
        clock=clock,sleep=clock.sleep,emit=lambda _:None,start_kind='selected_episode_action0')
    error=None
    with contextlib.redirect_stdout(io.StringIO()):
        try:run_lab_replay(replay_script,selection['episode_path'],adapter,prompt=lambda _:'')
        except (Exception,SystemExit) as exc:error=type(exc).__name__+': '+str(exc)
    exit_report=safety.exit_report or {}
    return dict(rule='exact_lab_loop_mock_preflight_v1',episode=selection.get('episode'),
        passed=error is None and adapter.index==len(trajectory) and bool(exit_report.get('completed')),
        error=error,checked_frames=adapter.index,source_frames=len(trajectory),
        failed_source_frame=adapter.index if error else None,source_sha256=info['source_sha256'],
        max_final_joint_step_rad=max((float(np.max(np.abs(np.array(e['command'])[:6]-np.array(e['previous_command'])[:6]))) for e in controls),default=0.),
        floor_triggers=adapter.floor_triggers,exit_open_confirmed=exit_report.get('open_confirmed',False),
        exit_completed=exit_report.get('completed',False), mock_feedback='instantaneous',
        scope='command-loop precheck only; does not certify real tracking or collision safety',
        source=info)
