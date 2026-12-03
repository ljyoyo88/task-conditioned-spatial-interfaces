from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import numpy as np
import pytest

from real_bc.config import TrainConfig
from real_bc.io_utils import file_sha256,write_json
from real_bc.nearest_demo import NearestDemoIndex
from real_bc.retrieval_preflight import source_trajectory,check_trajectory
from real_bc.z_floor import ZFloorGuard
from real_bc.tests.lab_scripts import requires_lab_scripts

LAB=Path(__file__).resolve().parents[1]/'reference_lab'


class FK:
    metadata={}
    def z(self,q):return 210+100*q[1]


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


def test_full_source_no_trim_no_transform(dataset):
    c,p,root=dataset
    selected=NearestDemoIndex(c,root).select(p['high'],'high','SG')
    trajectory,info=source_trajectory(selected)
    with np.load(Path(selected['episode_path'])/'lowdim.npz') as data:
        np.testing.assert_array_equal(trajectory,data['action'])
    assert len(trajectory)==20 and not info['trimmed'] and not info['alignment_prepended']
    assert not info['translation_applied'] and not info['rotation_applied']


@requires_lab_scripts
@pytest.mark.parametrize('bad',[False,True])
def test_real_lab_loop_precheck_and_open_park(dataset,monkeypatch,bad):
    c,p,root=dataset
    selected=NearestDemoIndex(c,root).select(p['high'],'high','SG')
    if bad:
        path=Path(selected['episode_path'])/'lowdim.npz'
        with np.load(path) as data:a=data['action'].copy();s=data['state'].copy()
        a[5,0]=.6;np.savez(path,action=a,state=s)
        selected['source_sha256']['lowdim.npz']=file_sha256(path)
    monkeypatch.setattr(ZFloorGuard,'from_checkpoint',lambda *a,**k:ZFloorGuard(155,FK(),5,grasp_floor_enabled=False))
    before={name:file_sha256(LAB/name) for name in ['piper_safety.py','replay_demo.py']}
    result=check_trajectory(selected,c,LAB/'replay_demo.py',LAB/'piper_safety.py')
    assert result['passed'] is not bad
    assert result['exit_completed'] and result['exit_open_confirmed']
    assert result['checked_frames']==(5 if bad else 20)
    assert result['max_final_joint_step_rad']<=.050001
    assert before=={name:file_sha256(LAB/name) for name in before}


@requires_lab_scripts
def test_runtime_records_selection_position_delta_and_rejects_before_robot(dataset,tmp_path,monkeypatch):
    from real_bc import retrieval_replay as runtime
    c,p,root=dataset
    monkeypatch.setattr(runtime.torch,'load',lambda *a,**k:c)
    monkeypatch.setattr(runtime.ZFloorGuard,'from_checkpoint',lambda *a,**k:SimpleNamespace(fk=FK()))
    monkeypatch.setattr(runtime,'bind_reference',lambda *a:{})
    monkeypatch.setattr(runtime,'ReleaseShadow',lambda *a:SimpleNamespace())
    gate=tmp_path/'gate.json';gate.write_text('{}')
    interfaces=tmp_path/'interfaces.json';interfaces.write_text('{"piper_safety_path":"unused"}')
    plan={'batch':'R','execution_ready':True,'checkpoint':'unused','data_root':root,
          'perception_gate':gate,'release_shadow_calibration':gate,'interfaces':interfaces,
          'placement_boxes_sha256':'bound','replay_demo':LAB/'replay_demo.py'}
    row={'trial_id':'trial_001','arm':'SG','condition':'high','placement':'test_high_01','pair_id':'R_01'}
    pp=dict(p['high']);T=np.array(pp['T_target']);T[0,3]=.002;pp['T_target']=T.tolist()
    monkeypatch.setattr(runtime,'qualified_scene',lambda *a,**k:(pp,{'attempts':[{}],'retry_count':0,'accepted_attempt':1}))
    monkeypatch.setattr(runtime,'check_trajectory',lambda *a,**k:{'passed':False,'error':'known unsafe jump'})
    monkeypatch.setattr(runtime,'load_live_robot',lambda *a:pytest.fail('robot constructed'))
    result=runtime.execute_live(plan,row,tmp_path/'trial',prompt=lambda _:'n')
    assert result['commands']==0 and result['outcome']=='initialization_failed'
    assert result['initialization_failure_kind']=='trajectory_preflight_failed'
    assert result['selected_condition']=='high' and result['nearest_distance']>0
    np.testing.assert_allclose(result['target_position_difference_mm'],[2,0,0],atol=1e-6)
    assert result['target_position_distance_mm']==pytest.approx(2)


def test_s_cannot_be_launched(tmp_path):
    from real_bc.retrieval_replay import execute_live
    with pytest.raises(RuntimeError,match='only'):
        execute_live({'batch':'R','execution_ready':True},{'arm':'S'},tmp_path/'never')
    assert not (tmp_path/'never').exists()


@pytest.mark.parametrize('batch,arm,condition', [('R','SG','high'),
    ('R_extension_1101','S','low'),('R_extension_1101','SG','none')])
@requires_lab_scripts
def test_live_wrapper_full_mock_no_offset_and_open_exit(dataset,tmp_path,monkeypatch,batch,arm,condition):
    import json
    from real_bc import retrieval_replay as runtime
    from real_bc.exit_safety import DeploymentSafety
    from real_bc.lab_interfaces import load_script
    from real_bc.nearest_replay_adapter import ReplayAdapter
    from real_bc.retrieval_preflight import MockClock,MockRobot
    c,p,root=dataset
    clock=MockClock();lab=load_script(LAB/'piper_safety.py','r_full_mock_safety')
    lab.time=SimpleNamespace(time=clock,sleep=clock.sleep)
    robot=MockRobot(lab,c['common_start_state']);safety=DeploymentSafety(lab)
    monkeypatch.setattr(runtime.torch,'load',lambda *a,**k:c)
    monkeypatch.setattr(runtime.ZFloorGuard,'from_checkpoint',lambda *a,**k:ZFloorGuard(155,FK(),5,grasp_floor_enabled=False))
    monkeypatch.setattr(runtime,'bind_reference',lambda *a:{})
    shadow=SimpleNamespace(observe=lambda *a,**k:None,first_event=None,error=None)
    monkeypatch.setattr(runtime,'ReleaseShadow',lambda *a:shadow)
    monkeypatch.setattr(runtime,'ReplayAdapter',lambda *a,**k:ReplayAdapter(*a,**k,clock=clock,sleep=clock.sleep,emit=lambda _:None))
    monkeypatch.setattr(runtime,'load_live_robot',lambda *a:(robot,safety))
    monkeypatch.setattr(runtime,'EnterAbort',lambda:lambda:False)
    monkeypatch.setattr(runtime,'prompt_outcome',lambda:'success')
    monkeypatch.setattr(runtime,'annotate_trial',lambda *a,**k:None)
    monkeypatch.setattr(runtime,'qualified_scene',lambda *a,**k:(p[condition],{'attempts':[{}],'retry_count':0,'accepted_attempt':1}))
    gate=tmp_path/'gate.json';gate.write_text('{}')
    interfaces=tmp_path/'interfaces.json';interfaces.write_text(json.dumps({'piper_safety_path':str(LAB/'piper_safety.py')}))
    plan={'batch':batch,'execution_ready':True,'checkpoint':'unused','data_root':root,
          'perception_gate':gate,'release_shadow_calibration':gate,'interfaces':interfaces,
          'placement_boxes_sha256':'bound','replay_demo':LAB/'replay_demo.py'}
    row={'trial_id':'trial_001','arm':arm,'condition':condition,'placement':f'test_{condition}_01','pair_id':'R_01'}
    plan['trials']=[row]
    out=tmp_path/'trial'
    prompts=[]
    def prompt(message):
        prompts.append(message)
        return '' if '[exit wait]' in message else 'y'
    result=runtime.execute_live(plan,row,out,prompt=prompt)
    assert result['commands']==20 and result['trajectory_preflight']['passed']
    assert result['exit_shutdown']['open_confirmed'] and result['exit_shutdown']['completed']
    assert result['exit_wait']['confirmed']
    assert robot.disabled and robot.q[6]>=.069
    events=[json.loads(line) for line in (out/'control.jsonl').read_text().splitlines()]
    controls=[e for e in events if e['phase']=='control']
    with np.load(root/result['selected_episode']/'lowdim.npz') as data:
        np.testing.assert_array_equal([e['raw_command'] for e in controls],data['action'])
        start=next(e for e in events if e['phase']=='start_ramp')
        np.testing.assert_array_equal(start['target'],data['action'][0])
    assert start['start_kind']=='selected_episode_action0'
    assert all(e['segment']=='demonstration' for e in controls)
    assert result['target_position_distance_mm']==0
    assert result['arm']==arm and result['batch']==batch
    if condition=='none':
        assert result['obstacle_crossing_no_contact'] is None
        assert not result['obstacle_crossing_applicable']
        assert not any('carried past obstacle' in m for m in prompts)
    if arm=='S':
        selected=json.loads((out/'nearest_demo.json').read_text())
        assert selected['selected_condition']=='none'  # All conditions remain candidates.
        np.testing.assert_array_equal(selected['query_vector'][9:],0)


def test_launcher_pending_keeps_failed_attempt_and_prevents_gap(tmp_path):
    import json
    from run_batch_r import next_trial
    rows=[{'trial_id':f'trial_00{i}','placement':f'test_high_0{i}'} for i in (1,2,3)]
    plan={'output_root':str(tmp_path),'trials':rows}
    out=tmp_path/'trial_001';out.mkdir()
    (out/'trial.json').write_text(json.dumps({'status':'complete','outcome':'initialization_failed','commands':0}))
    done,pending=next_trial(plan)
    assert len(done)==1 and pending==rows[1]
    out=tmp_path/'trial_003';out.mkdir()
    (out/'trial.json').write_text(json.dumps({'status':'complete','outcome':'aborted'}))
    with pytest.raises(ValueError,match='gap'):next_trial(plan)
