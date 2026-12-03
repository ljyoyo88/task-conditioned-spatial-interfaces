import importlib.util
import json
from pathlib import Path

import pytest

from real_bc.eval_summary import make_plan


@pytest.fixture
def launcher(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[2] / 'evaluation' / 'launchers' / 'run_v3_eval.py'
    spec = importlib.util.spec_from_file_location('eval_launcher_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'FROZEN', tmp_path/'frozen')
    monkeypatch.setattr(module, 'FORMAL', tmp_path/'eval/formal')
    monkeypatch.setattr(module, 'PRACTICE', tmp_path/'eval/practice')
    return module


def test_plan_preserves_order_binds_new_models_and_refuses_overwrite(launcher):
    m = launcher
    old = m.ROOT/'eval/real_v2_formal_1031'
    old.mkdir(parents=True)
    m.FROZEN.mkdir()
    placements = {c:[f'test_{c}_{i}' for i in range(5)] for c in ('none','low','high')}
    training = [{'condition':c, 'placement':'train'} for c in placements]
    for path, obj in ((old/'placements.json', placements), (old/'plan.json', make_plan(placements, training)),
                      (m.FROZEN/'parent_manifest.json', {'checks':[{'episodes':training}]}),
                      (m.FROZEN/'settings.json', {'release_stop':False, 'release_shadow':True})):
        path.write_text(json.dumps(obj))
    paths = [old/'lab_interfaces_gpu0.json', m.ROOT/'real_bc/boxes.json',
             m.ROOT/'foundationpose_workspace/objects/ice_tea_carton_textured/mesh/ice_tea_carton.obj',
             m.ROOT/'foundationpose_workspace/objects/obstacle_wall_textured_270x55x205/mesh/obstacle_wall.obj']
    paths.extend(m.FROZEN/f'models/{a}_seed17/final_z_floor.pt' for a in ('S','SG'))
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}')
    m.prepare()
    plan = json.loads((m.FORMAL/'plan.json').read_text())
    assert len(plan['trials']) == 30
    assert plan['trials'] == make_plan(placements, training)['trials']
    assert all(str(m.FROZEN) in p['path'] for p in plan['checkpoints'].values())
    assert m.practice_path('S').parent != m.FORMAL
    with pytest.raises(FileExistsError):
        m.prepare()


def test_shared_deployment_flags_and_practice_directory(launcher):
    m = launcher
    plan = {'checkpoints':{a:{'path':f'{a}/final_z_floor.pt'} for a in ('S','SG')}}
    rows = []
    for arm in ('S','SG'):
        argv = m.command({'arm':arm,'condition':'low','placement':'1','pair_id':'0'}, m.practice_path(arm), plan, True)
        assert '--no-release-stop' in argv and '--release-shadow' in argv and '--no-grasp-z-floor' in argv
        assert '--target-symmetry' not in argv
        assert argv[argv.index('--ensemble-m')+1] == '0.1'
        assert argv[argv.index('--abort-rad')+1] == '0.25'
        rows.append(argv[argv.index('--interfaces'):])
    assert rows[0] == rows[1]


def test_preview_never_starts_a_process(launcher, monkeypatch, capsys):
    m = launcher
    monkeypatch.setattr(m, 'verify', lambda: {'checkpoints':{'SG':{'path':'SG.pt'}}})
    monkeypatch.setattr(m.sys, 'argv', ['run_v3_eval.py', 'practice', 'SG'])
    def forbidden(*args, **kwargs):
        raise AssertionError('preview must not start any process')
    monkeypatch.setattr(m.subprocess, 'run', forbidden)
    monkeypatch.setattr(m.os, 'execvpe', forbidden)
    m.main()
    assert 'PREVIEW ONLY' in capsys.readouterr().out


def test_go_replaces_launcher_and_preserves_terminal_control(launcher, monkeypatch):
    m = launcher
    monkeypatch.setattr(m, 'verify', lambda: {'checkpoints':{'SG':{'path':'SG.pt'}}})
    monkeypatch.setattr(m.sys, 'argv', ['run_v3_eval.py', 'practice', 'SG', '--go'])
    directories, calls = [], []
    monkeypatch.setattr(m.os, 'chdir', directories.append)
    monkeypatch.setattr(m.os, 'execvpe', lambda *args: calls.append(args))
    m.main()
    assert directories == [m.FROZEN] and len(calls) == 1
    executable, argv, env = calls[0]
    assert executable == str(m.PYTHON) and argv[0] == executable
    assert env['CUDA_VISIBLE_DEVICES'] == '0' and '--go' in argv


def test_resume_only_marks_complete_pairs_as_pause_boundaries(launcher):
    m = launcher
    plan = {'trials':[{'trial_id':f'trial_{i+1:03}', 'pair_id':i//2,
                      'arm':'S' if i%2==0 else 'SG'} for i in range(4)]}
    assert m.status(plan)['safe_pair_pause_boundary']
    for i in range(4):
        path = m.FORMAL/plan['trials'][i]['trial_id']
        path.mkdir(parents=True)
        (path/'trial.json').write_text(json.dumps({'status':'complete','outcome':'miss_grasp'}))
        state = m.status(plan)
        assert state['completed'] == i+1
        assert state['safe_pair_pause_boundary'] == bool(i%2)
    assert m.status(plan)['next_trial'] is None


def test_exit_binding_keeps_plan_and_model_bytes_and_checks_external_dependencies(launcher, monkeypatch):
    from real_bc.io_utils import file_sha256
    m = launcher
    m.FORMAL.mkdir(parents=True); m.FROZEN.mkdir(parents=True)
    old = m.ROOT/'old_frozen'; old.mkdir()
    lab = m.ROOT/'piper_safety.py'; lab.write_text('original source')
    plan = {'frozen_code':str(old), 'trials':[], 'checkpoints':{}}
    for arm in ('S','SG'):
        p = old/f'{arm}.pt'; p.write_text(arm)
        dest = m.FROZEN/f'models/{arm}_seed17/final_z_floor.pt'
        dest.parent.mkdir(parents=True); dest.write_bytes(p.read_bytes())
        plan['checkpoints'][arm] = {'path':str(p),'sha256':file_sha256(p)}
    (m.FORMAL/'plan.json').write_text(json.dumps(plan))
    digest = file_sha256(m.FORMAL/'plan.json')
    (m.FORMAL/'bindings.json').write_text('{}')
    (m.FROZEN/'exit_fix_binding.json').write_text(json.dumps({
        'plan_sha256':digest,'parent_frozen':str(old),'external_sources':{str(lab):file_sha256(lab)}}))
    monkeypatch.setattr(m.subprocess,'run',lambda *a,**kw:None)
    result = m.verify()
    assert result['frozen_code'] == str(m.FROZEN)
    assert file_sha256(m.FORMAL/'plan.json') == digest
    assert result['checkpoints']['S']['sha256'] == plan['checkpoints']['S']['sha256']
    lab.write_text('changed')
    with pytest.raises(ValueError,match='Exit dependency changed'):
        m.verify()


def test_gate_replacements_require_bound_audit_and_preserve_order(launcher):
    from real_bc.io_utils import file_sha256, write_json
    m = launcher
    m.FROZEN.mkdir(); m.FORMAL.mkdir(parents=True)
    audit_dir = m.ROOT/'audit'; audit_dir.mkdir()
    write_json(m.FORMAL/'plan.json', {'trials': []})
    write_json(audit_dir/'audit.json', {'fixed_rules': True})
    trials = []
    for i, arm in enumerate(('S', 'SG')):
        p = m.FORMAL/f'trial_{i+1:03d}'/'trial.json'; p.parent.mkdir()
        write_json(p, {'status': 'complete', 'outcome': 'success'})
        trials.append({'trial_id': f'trial_{i+1:03d}_r01', 'original_trial_id': p.parent.name,
                       'replacement_for': str(p), 'source_trial_sha256': file_sha256(p),
                       'arm': arm, 'condition': 'none', 'placement': '1', 'pair_id': '0'})
    plan = audit_dir/'replacement_plan.json'
    write_json(plan, {'original_plan_sha256': file_sha256(m.FORMAL/'plan.json'),
                     'audit_sha256': file_sha256(audit_dir/'audit.json'), 'trials': trials})
    write_json(m.FROZEN/'perception_gate_binding.json', {'replacement_plan_path': str(plan),
               'replacement_plan_sha256': file_sha256(plan), 'replacement_root': str(m.ROOT/'replacements')})
    with pytest.raises(ValueError, match='Next perception'):
        m.replacement('trial_002')
    row, out = m.replacement('trial_001')
    assert row['arm'] == 'S' and out.name == 'trial_001_r01'
    argv = m.command(row, out, {'checkpoints': {'S': {'path': 'S.pt'}}})
    assert '--perception-gate' in argv and '--replacement-for' in argv
    out.mkdir(parents=True); write_json(out/'trial.json', {'status': 'complete', 'outcome': 'miss_grasp'})
    with pytest.raises(ValueError, match='Next perception'):
        m.replacement('trial_001')
    assert m.replacement('trial_002')[0]['arm'] == 'SG'
