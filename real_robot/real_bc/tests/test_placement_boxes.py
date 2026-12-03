import copy
from pathlib import Path

import pytest
from PIL import Image

from real_bc.calibrate_placement_boxes import declare, picker
from real_bc.io_utils import file_sha256, read_json, write_json
from real_bc.placement_boxes import load_placement_box, rerun_target
from real_bc.perception_gate import acquire_qualified_scene, PerceptionFailed
from real_bc.tests.test_perception_gate import fixture


def test_declarations_are_shared_immutable_and_bind_calibration_image(fixture,tmp_path):
    p,ref=fixture; image=Path(p['frames']['target']['rgb_path'])
    boxes=tmp_path/'boxes.json';write_json(boxes,{'target':[0,0,200,200],'obstacle_low':[1,2,3,4]})
    path=tmp_path/'placements.json'
    declare(image,'1',[66,72,134,128],boxes,path)
    loaded=load_placement_box(path,'1',boxes)
    assert loaded['target']==[66,72,134,128]
    assert read_json(path)['shared_arms']==['S','SG']
    with pytest.raises(FileExistsError): declare(image,'1',[60,70,140,130],boxes,path)
    with pytest.raises(ValueError,match='already declared'):
        declare(image,'1',[60,70,140,130],boxes,tmp_path/'new.json',path)
    image.write_bytes(b'changed')
    with pytest.raises(ValueError,match='image changed'):load_placement_box(path,'1',boxes)


def test_picker_coordinates_use_original_resolution(fixture,tmp_path):
    p,_=fixture; out=tmp_path/'picker.html'
    result=picker(Path(p['frames']['target']['rgb_path']),out)
    assert result['image_size']==[200,200]
    assert 'c.width/r.width' in out.read_text() and '--box ' in out.read_text()


def test_fallback_reuses_capture_and_obstacle_but_only_changes_target_box(fixture,tmp_path):
    p,_=fixture;old=p['frames']['target'];old.update(name='target',mesh_path='mesh.obj',pose=p['T_target'])
    obstacle={'original':'unchanged','pose':p['T_target'],'qc':{'failures':[]}}
    p['frames']['obs_first']=obstacle
    before=copy.deepcopy(p);calls=[]
    class Processor:
        def make_mask(self,name,rgb,depth,info,box,output):
            calls.append((name,rgb,depth,info,box))
            return {**copy.deepcopy(old),'qc':{'failures':['mask_over_90_percent_of_box']},'box':box}
        def register(self,record,mesh):
            assert record['qc']['failures']==[]
            assert record['original_mask_qc']['failures']==['mask_over_90_percent_of_box']
            return record
    result=rerun_target(p,Processor(),{'target':[60,70,140,130],'image_size':[200,200]},tmp_path/'tight','low',None,.01)
    assert result['frames']['obs_first']==obstacle
    assert result['box_source']=='placement_tight'
    assert calls==[('target',old['rgb_path'],old['depth_path'],old['camera_info_path'],[60,70,140,130])]
    assert p==before


@pytest.mark.parametrize('arm',['S','SG'])
def test_manual_reject_activates_once_and_preserves_both_attempts(fixture,tmp_path,arm):
    p,ref=fixture; switched=[];calls=[]
    def capture(directory):
        q=copy.deepcopy(p);q['box_source']='placement_tight' if switched else 'default';q['arm']=arm
        calls.append(q['box_source']);write_json(directory/'perception.json',q);return q
    def review(q,verdict):return q['box_source']=='placement_tight'
    def fallback(q):switched.append(True);return True
    q,h=acquire_qualified_scene(capture,ref,tmp_path/arm,'none',review=review,activate_fallback=fallback)
    assert calls==['default','placement_tight'] and len(switched)==1
    assert h['accepted_attempt']==2 and q['box_source']=='placement_tight'
    assert h['attempts'][0]['gate']['reasons']==['manual_overlay_rejected']
    assert h['attempts'][1]['manual_overlay_approved']
    assert all((Path(x['directory'])/'perception.json').exists() for x in h['attempts'])


def test_default_pass_never_uses_tight_and_rejected_tight_never_runs_policy(fixture,tmp_path):
    p,ref=fixture
    def forbidden(*a):raise AssertionError('fallback must not be used')
    _,h=acquire_qualified_scene(lambda d:p,ref,tmp_path/'pass','none',review=lambda *a:True,activate_fallback=forbidden)
    assert len(h['attempts'])==1
    p['box_source']='placement_tight'
    with pytest.raises(PerceptionFailed,match='no further'):
        acquire_qualified_scene(lambda d:p,ref,tmp_path/'reject','none',review=lambda *a:False,activate_fallback=lambda p:False)


@pytest.mark.parametrize('arm',['S','SG'])
@pytest.mark.parametrize('accept_tight',[False,True])
def test_live_cli_fallback_gates_actual_mock_robot(fixture,tmp_path,monkeypatch,arm,accept_tight):
    from contextlib import nullcontext
    from real_bc import deploy_bc
    from real_bc.tests.test_real_pipeline import FakePolicy, FakeClock, TrackingSafety
    p,ref=fixture
    p['frames']['target'].update(name='target',pose=p['T_target'],mesh_path='mesh.obj')
    boxes=tmp_path/'boxes.json';write_json(boxes,{'target':[0,0,200,200]})
    tight=tmp_path/'tight.json'
    declare(Path(p['frames']['target']['rgb_path']),'1',[65,71,135,129],boxes,tight)
    gate=tmp_path/'ref.json';write_json(gate,ref)
    interfaces=tmp_path/'interfaces.json';write_json(interfaces,{})
    policy=FakePolicy();policy.config.arm=arm;policy.config.obstacle_bump_threshold_m=.01;policy.vertices=None
    monkeypatch.setattr(deploy_bc,'Policy',lambda _:policy)
    monkeypatch.setattr(deploy_bc,'bind_reference',lambda *a:ref)
    monkeypatch.setattr(deploy_bc,'CommandBackend',lambda _:nullcontext(None))
    operations=[]
    def capture(*a,**k):operations.append('capture');return copy.deepcopy(p)
    monkeypatch.setattr(deploy_bc,'initialize_scene',capture)
    class Processor:
        def make_mask(self,name,rgb,depth,info,box,output):
            operations.append('tight_mask');assert box==[65,71,135,129]
            record=copy.deepcopy(p['frames']['target']);record['box']=box
            Path(output).mkdir(parents=True,exist_ok=True)
            for key in ('mask_overlay_path','registration_overlay_path'):
                path=Path(output)/(key+'.png');Image.new('RGB',(200,200)).save(path);record[key]=str(path)
            return record
        def register(self,record,mesh):operations.append('tight_fp');return record
    monkeypatch.setattr(deploy_bc,'PerceptionProcessor',lambda _:Processor())
    robot,safety,clock=deploy_bc.MockRobot([0]*7),TrackingSafety(),FakeClock()
    def construct(*a):
        assert operations==['capture','review','tight_mask','tight_fp','review']
        operations.append('robot');return robot,safety
    monkeypatch.setattr(deploy_bc,'load_live_robot',construct)
    def prompt(question):
        if question.startswith('Accept SAM'):
            operations.append('review')
            return 'y' if operations.count('review')==2 and accept_tight else 'n'
        return 'y'
    monkeypatch.setattr('builtins.input',prompt)
    monkeypatch.setattr(deploy_bc,'EnterAbort',lambda:lambda:False)
    monkeypatch.setattr(deploy_bc,'prompt_outcome',lambda:'miss_grasp')
    monkeypatch.setattr(deploy_bc,'annotate_trial',lambda row,path:row)
    actual=deploy_bc.run_trial
    monkeypatch.setattr(deploy_bc,'run_trial',lambda *a,**k:actual(*a,**k,clock=clock,sleep=clock.sleep))
    out=tmp_path/'trial'
    deploy_bc.main(['--go','--checkpoint','unused','--out',str(out),'--condition','none','--placement','1',
        '--interfaces',str(interfaces),'--boxes',str(boxes),'--target-mesh','mesh.obj','--obstacle-mesh','mesh.obj',
        '--perception-gate',str(gate),'--placement-boxes',str(tight),'--placement-boxes-sha256',file_sha256(tight),'--no-z-floor'])
    row=read_json(out/'trial.json');history=read_json(out/'perception_attempts.json')
    assert row['box_source_history']==['default','placement_tight']
    assert row['box_source']=='placement_tight' and len(history['attempts'])==2
    assert row['commands']==(20 if accept_tight else 0)
    assert len(robot.sent)==(21 if accept_tight else 0)
    assert operations.count('robot')==(1 if accept_tight else 0)
    assert operations.count('capture')==1
    if not accept_tight:assert row['outcome']=='perception_failed'
