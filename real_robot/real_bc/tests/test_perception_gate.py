import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from real_bc.io_utils import file_sha256, read_json, write_json
from real_bc.perception_gate import (RULE, PerceptionFailed, acquire_qualified_scene,
                                    assess, bind_reference, projection_metrics)
from real_bc.target_symmetry import canonicalize_target
from real_bc.pose_quality import CALIBRATION_RULE, learn_limits
from itertools import product


@pytest.fixture
def fixture(tmp_path):
    t = np.diag([-1., 1., -1., 1.]); t[2, 3] = 1
    k = [[500, 0, 100], [0, 500, 100], [0, 0, 1]]
    shape = (200, 200)
    # Analytic pinhole silhouette: nearest plane z=.9, x=+/- .06,
    # y=+/- .05. Pillow rasterizes to these inclusive integer bounds.
    im = Image.new('L', (200, 200)); ImageDraw.Draw(im).rectangle([66, 72, 133, 127], fill=255)
    mask = tmp_path / 'mask.png'; im.save(mask)
    rgb = tmp_path / 'rgb.png'; Image.new('RGB', (200, 200)).save(rgb)
    depth = tmp_path / 'depth.png'; Image.fromarray(np.full(shape, 900, np.uint16)).save(depth)
    info = tmp_path / 'info.json'; write_json(info, {'K': k, 'width': 200, 'height': 200, 'depth_scale_m_per_unit': .001})
    frame = {'mask_path': str(mask), 'rgb_path': str(rgb), 'depth_path': str(depth), 'camera_info_path': str(info),
             'mesh_sha256': 'mesh', 'qc': {'failures': []},
             'input_sha256': {str(p): file_sha256(p) for p in (mask, rgb, depth, info)}}
    perception = {'T_target': t.tolist(), 'target_local_center_m': [0, 0, 0], 'frames': {'target': frame},
                  'qc': {'perception_failed': False, 'obstacle_bumped': False}}
    ref = {'rule': RULE, 'calibration_rule': CALIBRATION_RULE.copy(), 'target_symmetry': 'd2_camera_v1',
           'checkpoint_sha256': {'S': 'a', 'SG': 'b'}, 'dataset_fingerprint': 'data',
           'obstacle_vertices_m': None,
           'episodes': [{'episode': 'demo', 'condition': 'none', 'T_target': t.tolist(), 'target_center_m': [0, 0, 1], 'obstacle': [0] * 7}],
           'meshes': {'target': {'sha256': 'mesh', 'extents_m': [.12, .10, .20], 'local_center_m': [0, 0, 0]}}}
    mesh = ref['meshes']['target']
    mesh['vertices_m'] = (np.array(list(product((-1, 1), repeat=3))) * np.array(mesh['extents_m']) / 2).tolist()
    mesh['faces'] = [[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],
                     [2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]]
    ref['table_plane'] = {'normal': [0,0,-1], 'offset_m': 1.1}
    target = {'upright_tilt_deg': 1., 'top_height_error_mm': 1., 'bottom_height_error_mm': 1.,
              'depth_abs_p90_mm': 1., 'valid_depth_fraction': 1.}
    ref['calibration_rows'] = [{'target': target, 'condition': c, 'obstacle': target} for c in ('none','low','high')]
    ref['calibration_geometry'] = {'position_loo_mm': [10.], 'rotation_loo_deg': [5.],
        'low': {'center_loo_mm':[10.], 'extent_loo_relative':[.1]},
        'high': {'center_loo_mm':[10.], 'extent_loo_relative':[.1]}}
    ref['thresholds'] = learn_limits(ref['calibration_rows'], ref['calibration_geometry'])
    return perception, ref


def test_aligned_projection_and_real_saved_mask_pass(fixture):
    p, ref = fixture
    r = assess(p, 'none', ref)
    assert r['passed'], r
    assert r['frames']['target']['mask_diagnostic']['iou'] == 1
    assert r['frames']['target']['mask_diagnostic']['projection_pixels'] == 68 * 56


def test_projection_invariant_to_crop_with_shifted_intrinsics(fixture):
    p, ref = fixture
    mask = np.asarray(Image.open(p['frames']['target']['mask_path'])) > 0
    k = np.array([[500, 0, 100], [0, 500, 100], [0, 0, 1]], float)
    full = projection_metrics(mask, p['T_target'], [0, 0, 0], [.12, .10, .20], k)
    k[:2, 2] -= [30, 40]
    cropped = projection_metrics(mask[40:170, 30:170], p['T_target'], [0, 0, 0], [.12, .10, .20], k)
    for key in ('iou', 'projection_pixels', 'mask_pixels', 'intersection_pixels'):
        assert full[key] == cropped[key]


def test_shadow_mask_is_diagnostic_and_does_not_reject_same_valid_pose(fixture):
    p, ref = fixture
    frame = p['frames']['target']
    mask = np.zeros((200, 200), np.uint8); mask[160:190, 150:190] = 255
    Image.fromarray(mask).save(frame['mask_path'])
    frame['input_sha256'][frame['mask_path']] = file_sha256(frame['mask_path'])
    r = assess(p, 'none', ref)
    assert r['passed'] and r['frames']['target']['mask_diagnostic']['iou'] == 0
    assert r['target']['nearest_rotation_deg'] == 0


def test_correct_d2_flip_passes_but_axis_swap_is_rejected(fixture):
    p, ref = fixture
    t = np.asarray(p['T_target'])
    p['T_target'] = (t @ np.diag([-1, -1, 1, 1])).tolist()
    assert assess(p, 'none', ref)['passed']
    t[:3, :3] = t[:3, :3] @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    p['T_target'] = t.tolist()
    assert 'target_outside_training_pose_neighborhood' in assess(p, 'none', ref)['reasons']


def test_changed_inputs_and_missing_frames_fail_closed(fixture):
    p, ref = fixture
    Path(p['frames']['target']['rgb_path']).write_bytes(b'changed')
    r = assess(p, 'none', ref)
    assert not r['passed'] and any('input_hash' in x for x in r['reasons'])
    p['frames'] = {}
    assert not assess(p, 'none', ref)['passed']


def test_outcome_arm_and_control_logs_cannot_affect_gate(fixture):
    p, ref = fixture
    expected = assess(p, 'none', ref)
    for outcome in ('success', 'drop', 'initialization_failed'):
        for arm in ('S', 'SG'):
            q = copy.deepcopy(p); q.update(outcome=outcome, arm=arm, raw_command=[999] * 7)
            assert assess(q, 'none', ref) == expected


def test_pose_neighborhood_requires_one_shared_neighbor(fixture):
    p, ref = fixture
    bad = copy.deepcopy(ref['episodes'][0])
    bad['target_center_m'] = [1, 0, 1]
    ref['episodes'][0]['T_target'] = np.eye(4).tolist()
    ref['episodes'].append(bad)
    assert not assess(p, 'none', ref)['passed']


def test_three_total_attempts_and_first_pass_selection(fixture, tmp_path):
    p, ref = fixture
    directories = []
    def capture(directory):
        directories.append(directory)
        if len(directories) == 1:
            raise ValueError('camera failed')
        return p
    result, history = acquire_qualified_scene(capture, ref, tmp_path / 'trial', 'none')
    assert result == p and history['accepted_attempt'] == 2
    assert history['retry_count'] == 1 and len(directories) == 2
    assert directories[0] != directories[1]
    assert read_json(directories[0] / 'gate.json')['passed'] is False
    with pytest.raises(FileExistsError):
        acquire_qualified_scene(capture, ref, tmp_path / 'trial', 'none')


def test_all_three_failures_stop_without_policy_or_robot(fixture, tmp_path):
    p, ref = fixture
    calls = []
    def capture(directory):
        calls.append(directory)
        return {}
    with pytest.raises(PerceptionFailed):
        acquire_qualified_scene(capture, ref, tmp_path / 'trial', 'none')
    history = read_json(tmp_path / 'trial/perception_attempts.json')
    assert len(calls) == 3 and history['retry_count'] == 2
    assert not history['passed'] and history['accepted_attempt'] is None


def test_operator_interrupt_is_not_automatic_retry(fixture, tmp_path):
    p, ref = fixture
    def capture(directory):
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        acquire_qualified_scene(capture, ref, tmp_path / 'trial', 'none')
    history = read_json(tmp_path / 'trial/perception_attempts.json')
    assert len(history['attempts']) == 1
    assert history['attempts'][0]['status'] == 'operator_interrupted'


def test_binding_rejects_changed_reference_or_checkpoint(fixture, tmp_path):
    _, ref = fixture
    model = tmp_path / 'model'; model.write_bytes(b'weights')
    ref['checkpoint_sha256']['S'] = file_sha256(model)
    path = tmp_path / 'ref.json'; write_json(path, ref)
    ck = {'dataset_fingerprint': 'data', 'config': {'target_symmetry': 'd2_camera_v1'}}
    assert bind_reference(path, model, ck) == ref
    model.write_bytes(b'new weights')
    with pytest.raises(ValueError, match='checkpoint'):
        bind_reference(path, model, ck)
    ref['thresholds']['target_rotation_deg'] = 180
    write_json(path, ref)
    with pytest.raises(ValueError, match='modified'):
        bind_reference(path, model, ck)


@pytest.mark.parametrize('passes', [False, True])
def test_live_cli_gate_runs_before_robot_construction(fixture, tmp_path, monkeypatch, passes):
    from real_bc import deploy_bc
    from real_bc.tests.test_real_pipeline import FakePolicy, FakeClock, TrackingSafety
    p, ref = fixture
    policy = FakePolicy()
    policy.config.obstacle_bump_threshold_m = .01
    policy.vertices = None
    monkeypatch.setattr(deploy_bc, 'Policy', lambda path: policy)
    gate = tmp_path / 'ref.json'; write_json(gate, ref)
    interfaces = tmp_path / 'interfaces.json'; write_json(interfaces, {})
    boxes = tmp_path / 'boxes.json'; write_json(boxes, {})
    monkeypatch.setattr(deploy_bc, 'bind_reference', lambda *args: ref)
    class Backend:
        def __init__(self, *args): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(deploy_bc, 'CommandBackend', Backend)
    captures = []
    def capture(*args, **kwargs):
        captures.append(args[6])
        return p if passes else {}
    monkeypatch.setattr(deploy_bc, 'initialize_scene', capture)
    constructed = []
    robot, safety, clock = deploy_bc.MockRobot([0] * 7), TrackingSafety(), FakeClock()
    def construct(*args):
        constructed.append(True)
        return robot, safety
    monkeypatch.setattr(deploy_bc, 'load_live_robot', construct)
    monkeypatch.setattr('builtins.input', lambda *args: 'y')
    actual_run = deploy_bc.run_trial
    def run(*args, **kwargs):
        return actual_run(*args, **kwargs, clock=clock, sleep=clock.sleep)
    monkeypatch.setattr(deploy_bc, 'run_trial', run)
    monkeypatch.setattr(deploy_bc, 'prompt_outcome', lambda: 'miss_grasp')
    monkeypatch.setattr(deploy_bc, 'annotate_trial', lambda row, path: row)
    out = tmp_path / 'trial'
    deploy_bc.main(['--checkpoint', 'unused', '--out', str(out), '--condition', 'none', '--placement', '1',
                    '--go', '--no-z-floor', '--perception-gate', str(gate), '--interfaces', str(interfaces),
                    '--boxes', str(boxes), '--target-mesh', 'unused.obj', '--obstacle-mesh', 'unused.obj'])
    row = read_json(out / 'trial.json')
    if passes:
        assert len(constructed) == 1 and len(captures) == 1
        assert row['commands'] == 20 and len(robot.sent) == 21
        assert safety.shutdowns == 1 and row['perception_gate_passed']
    else:
        assert not constructed and len(captures) == 3
        assert row['commands'] == 0 and row['outcome'] == 'perception_failed'
        assert row['perception_attempts_count'] == 3 and row['perception_retry_count'] == 2
