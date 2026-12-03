import copy
import json
import pytest

from real_bc import retrieval_replay as runtime
from real_bc.io_utils import file_sha256
from run_retrieval_extension import validate_plan

def plan_rows():
    rows=[]
    for arm,condition in [('S','low'),('SG','none')]:
        for i in range(1,6):
            rows.append({'trial_id':f'trial_{len(rows)+1:03d}','arm':arm,'condition':condition,
                         'placement':f'test_{condition}_{i:02d}'})
    return {'batch':'R_extension_1101','execution_ready':True,'trials':rows}

def test_plan_has_only_requested_trials():
    p=plan_rows();validate_plan(p)
    for mutation in ('high','SG_low','duplicate','order'):
        bad=copy.deepcopy(p)
        if mutation=='high':bad['trials'][0]['condition']='high'
        elif mutation=='SG_low':bad['trials'][0]['arm']='SG'
        elif mutation=='duplicate':bad['trials'][1]=bad['trials'][0]
        else:bad['trials'].reverse()
        with pytest.raises(ValueError):validate_plan(bad)

@pytest.mark.parametrize('arm,condition', [('S','high'),('S','none'),('SG','low')])
def test_forbidden_variant_rejected_before_loading_or_hardware(tmp_path,monkeypatch,arm,condition):
    p=plan_rows();row={'arm':arm,'condition':condition};p['trials'].append(row)
    monkeypatch.setattr(runtime.torch,'load',lambda *a,**k:pytest.fail('checkpoint loaded'))
    with pytest.raises(RuntimeError,match='S/high is disabled'):
        runtime.execute_live(p,row,tmp_path/'never')
    assert not (tmp_path/'never').exists()

def test_none_has_no_implicit_low_box_and_low_still_requires_its_box(tmp_path,monkeypatch):
    path=tmp_path/'placement_boxes.json'
    path.write_text(json.dumps({'placements':{'test_low_01':{'target':[1,2,3,4]}}}))
    p={'placement_boxes':path,'placement_boxes_sha256':file_sha256(path),'boxes':'default'}
    calls=[]
    def load(path,placement,default):
        calls.append(placement)
        return json.loads(path.read_text())['placements'][placement]
    monkeypatch.setattr(runtime,'load_placement_box',load)
    assert runtime.tight_box_for_scene(p,{'condition':'none','placement':'test_none_01'}) is None
    assert calls==[]
    assert runtime.tight_box_for_scene(p,{'condition':'low','placement':'test_low_01'})['target']==[1,2,3,4]
    with pytest.raises(KeyError):runtime.tight_box_for_scene(p,{'condition':'low','placement':'test_low_02'})
    path.write_text('{}')
    with pytest.raises(ValueError,match='changed'):
        runtime.tight_box_for_scene(p,{'condition':'none','placement':'test_none_01'})

def test_s_low_still_uses_real_low_gate_and_cannot_move_on_rejection(dataset,tmp_path,monkeypatch):
    # Reuse the bound synthetic dataset; the gate seam is shared with SG.
    from types import SimpleNamespace
    c,_,root=dataset
    monkeypatch.setattr(runtime.torch,'load',lambda *a,**k:c)
    monkeypatch.setattr(runtime.ZFloorGuard,'from_checkpoint',lambda *a,**k:SimpleNamespace(fk=None))
    monkeypatch.setattr(runtime,'bind_reference',lambda *a:{})
    monkeypatch.setattr(runtime,'ReleaseShadow',lambda *a:SimpleNamespace())
    monkeypatch.setattr(runtime,'load_live_robot',lambda *a:pytest.fail('robot constructed'))
    gate=tmp_path/'gate.json';gate.write_text('{}')
    p=plan_rows();p.update(checkpoint='unused',data_root=root,perception_gate=gate,
        release_shadow_calibration=gate,placement_boxes_sha256='bound')
    def reject(context,plan,row,*a,**k):
        assert row['arm']=='S' and row['condition']=='low'
        raise runtime.PerceptionFailed('obstacle_outside_same_condition_neighborhood')
    monkeypatch.setattr(runtime,'qualified_scene',reject)
    result=runtime.execute_live(p,p['trials'][0],tmp_path/'trial')
    assert result['outcome']=='perception_failed' and result['commands']==0

from real_bc.tests.test_retrieval_r import dataset
