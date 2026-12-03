import builtins
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from real_bc.config import TrainConfig
from real_bc.exit_safety import DeploymentSafety
from real_bc.io_utils import file_sha256, write_json
from real_bc.lab_interfaces import load_script
from real_bc.nearest_demo import geometry_vector, NearestDemoIndex, prepare_trajectory
from real_bc.nearest_replay_adapter import ReplayAdapter, ReplayStopped, run_lab_replay
from real_bc.tests.test_lab_adapters import RawRobot
from real_bc.tests.test_real_pipeline import FakeClock
from real_bc.z_floor import ZFloorGuard
from real_bc.tests.lab_scripts import requires_lab_scripts

LAB = Path(__file__).resolve().parents[1]/'reference_lab'


@pytest.fixture
def dataset(tmp_path):
    stats={k:{'mean':[0]*n,'std':[1]*n} for k,n in [('target',9),('obstacle',7),('state',7),('action',7)]}
    vertices=np.array([[x,y,z] for x in [-.1,.1] for y in [-.02,.02] for z in [-.05,.05]])
    common=np.array([0]*6+[.07],float)
    c={'config':asdict(TrainConfig()),'normalization':stats,'obstacle_vertices_m':vertices.tolist(),
       'common_start_state':common.tolist(),'episodes':[],'control_hz':30.0}
    perceptions={}
    for i,cond in enumerate(['none','low','high']):
        folder=tmp_path/f'ep_00{i}_{cond}';folder.mkdir()
        target=np.eye(4);target[2,3]=.8
        obstacle=np.eye(4);obstacle[2,3]=.8+i*.2
        p={'T_target':target.tolist(),'T_obs_first':obstacle.tolist(),'qc':{'perception_failed':False,'obstacle_bumped':False}}
        perceptions[cond]=p
        write_json(folder/'perception.json',p);write_json(folder/'meta.json',{'condition':cond})
        actions=np.repeat(common[None],20,axis=0);actions[:,0]=np.linspace(.03,.12,20)
        np.savez(folder/'lowdim.npz',action=actions,state=actions)
        c['episodes'].append({'path':str(folder),'condition':cond,
           'sha256':{n:file_sha256(folder/n) for n in ['meta.json','perception.json','lowdim.npz']},
           'trimming':{'start_index':2,'stop_index_exclusive':18}})
    return c,perceptions,tmp_path


def test_all_conditions_searched_s_ignores_g_sg_uses_presence(dataset):
    c,p,root=dataset;index=NearestDemoIndex(c,root)
    s=index.select(p['high'],'high','S');sg=index.select(p['high'],'high','SG')
    assert s['candidate_count']==sg['candidate_count']==3
    assert s['selected_condition']=='none' and sg['selected_condition']=='high'
    np.testing.assert_array_equal(geometry_vector(p['none'],'none',c,'SG')[9:],0)
    np.testing.assert_array_equal(geometry_vector(p['high'],'high',c,'S')[9:],0)
    assert s['distance']==sg['distance']==0
    assert index.select(p['none'],'none','SG')['selected_condition']=='none'


def test_hashes_ties_and_alignment_preserve_follower_actions(dataset):
    c,p,root=dataset;index=NearestDemoIndex(c,root)
    selected=index.select(p['high'],'high','S')
    traj,meta=prepare_trajectory(selected,c['common_start_state'])
    np.testing.assert_array_equal(traj[0],c['common_start_state'])
    with np.load(Path(selected['episode_path'])/'lowdim.npz') as source:
        np.testing.assert_array_equal(traj[meta['alignment_frames']:],source['action'])
    assert meta['spatial_transform']=='none' and not meta['hand_eye_retargeting']
    assert np.max(np.abs(np.diff(traj[:meta['alignment_frames']+1,:6],axis=0)))<=.02000001
    (Path(selected['episode_path'])/'meta.json').write_text('{}')
    with pytest.raises(ValueError,match='changed'):NearestDemoIndex(c,root)


def test_draft_plan_cannot_load_checkpoint_or_create_output(tmp_path,monkeypatch):
    from real_bc import nearest_demo_replay as runtime
    monkeypatch.setattr(runtime.torch,'load',lambda *a,**k:pytest.fail('checkpoint loaded'))
    output=tmp_path/'must_not_exist'
    with pytest.raises(RuntimeError,match='Offline-only draft'):
        runtime.execute_live({'execution_ready':False},{},output)
    assert not output.exists()


class FK:
    metadata={}
    def z(self,q):return 210+100*q[1]


def replay_setup(tmp_path,monkeypatch,trajectory,*,floor=150,abort=lambda:False):
    lab=load_script(LAB/'piper_safety.py','nn_test_safety')
    clock=FakeClock();monkeypatch.setattr(lab,'time',SimpleNamespace(time=clock,sleep=clock.sleep))
    robot=RawRobot(lab);robot.follower_arm.safe_disable_position=[0]*7
    common=np.array([0]*6+[.07]);robot.q=common.copy()
    events=[];guard=ZFloorGuard(floor+5,FK(),5,grasp_floor_enabled=False)
    adapter=ReplayAdapter(robot,DeploymentSafety(lab),common,trajectory,1,30,guard,
                          record=events.append,abort=abort,clock=clock,sleep=clock.sleep,emit=lambda s:None)
    ep=tmp_path/'selected';ep.mkdir();np.savez(ep/'lowdim.npz',action=trajectory)
    return adapter,events,ep


@requires_lab_scripts
def test_actual_lab_main_common_reset_sequence_clamp_and_open_exit(tmp_path,monkeypatch):
    trajectory=np.repeat(np.array([[0]*6+[.07]],float),12,axis=0)
    trajectory[:,0]=np.arange(12)*.02;trajectory[4:,6]=.03
    adapter,events,ep=replay_setup(tmp_path,monkeypatch,trajectory)
    digest=file_sha256(LAB/'replay_demo.py')
    run_lab_replay(LAB/'replay_demo.py',ep,adapter,prompt=lambda _: '')
    controls=[e for e in events if e['phase']=='control']
    assert len(controls)==len(trajectory)==adapter.index
    assert len([e for e in events if e['phase']=='state_wait'])==5
    ramp=next(e for e in events if e['phase']=='start_ramp')
    np.testing.assert_array_equal(ramp['target'],adapter.common)
    commands=np.array([e['command'] for e in controls])
    assert np.max(np.abs(np.diff(commands[:,:6],axis=0)))<=.05000001
    assert np.max(np.abs(np.diff(commands[:,6])))<=.00500001
    assert adapter.safety.exit_report['open_confirmed'] and adapter.safety.exit_report['completed']
    assert adapter.robot.disabled and adapter.robot.q[6]>=.069
    assert file_sha256(LAB/'replay_demo.py')==digest


@requires_lab_scripts
@pytest.mark.parametrize('stop',['enter','finish','ctrl_c','native_abort'])
def test_every_stop_opens_before_park(tmp_path,monkeypatch,stop):
    trajectory=np.repeat(np.array([[0]*6+[.03]],float),8,axis=0)
    if stop=='native_abort':trajectory[3,0]=.4
    adapter,events,ep=replay_setup(tmp_path,monkeypatch,trajectory)
    def abort():
        if adapter.phase=='playback' and adapter.index==3 and stop!='native_abort':
            if stop=='ctrl_c':raise KeyboardInterrupt
            return 'finish' if stop=='finish' else True
        return False
    adapter.abort=abort
    with pytest.raises((ReplayStopped,KeyboardInterrupt,RuntimeError)):
        run_lab_replay(LAB/'replay_demo.py',ep,adapter,prompt=lambda _: '')
    assert adapter.index==3
    assert adapter.safety.exit_report['open_confirmed'] and adapter.safety.exit_report['completed']
    assert adapter.robot.q[6]>=.069 and adapter.robot.disabled


@requires_lab_scripts
def test_actual_floor_projection_and_final_abort(tmp_path,monkeypatch):
    trajectory=np.repeat(np.array([[0]*6+[.07]],float),8,axis=0)
    trajectory[:,1]=-np.arange(8)*.02
    adapter,events,ep=replay_setup(tmp_path,monkeypatch,trajectory,floor=205)
    run_lab_replay(LAB/'replay_demo.py',ep,adapter,prompt=lambda _: '')
    controls=[e for e in events if e['phase']=='control']
    assert adapter.floor_triggers>0
    assert all(FK().z(e['command'])>=205-1e-5 for e in controls)
    assert all(np.max(np.abs(np.array(e['command'][:6])-e['previous_command'][:6]))<=.05000001 for e in controls)


@pytest.mark.parametrize('failure',['gate','decline'])
def test_gate_failure_or_declined_scene_never_constructs_robot(dataset,tmp_path,monkeypatch,failure):
    from real_bc import nearest_demo_replay as runtime
    from real_bc.perception_gate import PerceptionFailed
    c,p,root=dataset
    monkeypatch.setattr(runtime.torch,'load',lambda *a,**k:c)
    monkeypatch.setattr(runtime.ZFloorGuard,'from_checkpoint',lambda *a,**k:SimpleNamespace(fk=FK()))
    monkeypatch.setattr(runtime,'bind_reference',lambda *a:{})
    monkeypatch.setattr(runtime,'ReleaseShadow',lambda *a:SimpleNamespace())
    gate=tmp_path/'gate.json';gate.write_text('{}')
    plan={'checkpoint':'unused','data_root':root,'perception_gate':gate,
          'release_shadow_calibration':gate,'placement_boxes_sha256':'bound','replay_demo':LAB/'replay_demo.py'}
    row={'trial_id':'nn_001','arm':'SG','condition':'high','placement':'test_high_01','pair_id':'0'}
    def acquire(*a,**k):
        if failure=='gate':raise PerceptionFailed('fixed gate rejection')
        return p['high'],{'attempts':[{}],'retry_count':0,'accepted_attempt':1}
    monkeypatch.setattr(runtime,'qualified_scene',acquire)
    monkeypatch.setattr(runtime,'load_live_robot',lambda *a:pytest.fail('robot constructed'))
    result=runtime.execute_live(plan,row,tmp_path/'trial',prompt=lambda _: 'n')
    assert result['commands']==0
    assert result['outcome']==('perception_failed' if failure=='gate' else 'initialization_failed')
