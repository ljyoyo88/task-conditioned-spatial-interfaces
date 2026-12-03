import numpy as np
import pytest
from PIL import Image

from real_bc.io_utils import file_sha256
from real_bc.pose_quality import render_depth, fit_table_plane, frame_metrics, learn_limits, envelope
from real_bc.perception_gate import assess
from real_bc.tests.test_perception_gate import fixture


def test_triangle_zbuffer_is_nearest_surface_and_perspective_correct():
    vertices = np.array([[-1,-1,1],[1,-1,1],[0,1,1],[-1,-1,2],[1,-1,2],[0,1,2]], float)
    depth = render_depth(vertices, np.array([[3,4,5],[0,1,2]]), np.eye(4), [[20,0,25],[0,20,25],[0,0,1]], (50,50))
    assert depth[25,25] == pytest.approx(1)
    assert np.isnan(depth[0,0])
    # Sloping triangle: project to known screen triangle; reciprocal z at barycentre.
    xyz = np.array([[0,0,1],[6,0,2],[0,9,3]],float)
    d = render_depth(xyz, np.array([[0,1,2]]), np.eye(4), np.eye(3), (4,4))
    assert d[0,0] == pytest.approx(1/(2/3 + 1/6/2 + 1/6/3))


def test_plane_recovers_known_table_with_outliers():
    k=np.array([[150,0,100],[0,150,100],[0,0,1]],float)
    y,x=np.mgrid[:200,:200]
    n=np.array([0,-.6,-.8]); d=.8
    depth=-d/((x-100)/150*n[0]+(y-100)/150*n[1]+n[2])
    depth[100:120,100:120]=.3
    plane=fit_table_plane(depth,k,.001)
    np.testing.assert_allclose(plane['normal'],n,atol=1e-6)
    assert plane['offset_m']==pytest.approx(d,abs=1e-6)


def test_depth_residual_uses_rendered_surface_not_sam(fixture):
    p,ref=fixture; frame=p['frames']['target']
    Image.fromarray(np.full((200,200),850,np.uint16)).save(frame['depth_path'])
    frame['input_sha256'][frame['depth_path']]=file_sha256(frame['depth_path'])
    r=assess(p,'none',ref)
    assert not r['passed']
    assert r['frames']['target']['depth_abs_p90_mm']==pytest.approx(50)
    assert 'target:depth_abs_p90_mm_above_training_envelope' in r['reasons']


def test_missing_or_polluted_mask_cannot_change_pose_gate(fixture):
    p,ref=fixture; frame=p['frames']['target']
    frame['mask_path']='missing'; frame['qc']['failures']=['mask_over_90_percent_of_box']
    r=assess(p,'none',ref)
    assert r['passed'] and 'error' in r['frames']['target']['mask_diagnostic']


def test_training_envelope_is_extremum_plus_mad():
    assert envelope([1,2,3,10])==13
    assert envelope([1,2,3,10],lower=True)==-2
