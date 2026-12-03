"""Training-only calibration of pose plausibility and rendered-depth agreement.

No SAM pixels, policy predictions, arm labels or trial outcomes enter metrics.
"""
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

from .features import pose_matrix

CALIBRATION_RULE = {'envelope': 'training_extremum_plus_3_MAD', 'mad_multiplier': 3.0,
                    'depth_residual_quantile': .90, 'render_interior_erosion_px': 2,
                    'table_roi_fraction': [.10, .45, .90, .85], 'plane_seed': 17,
                    'plane_ransac_iterations': 256, 'plane_tolerance_depth_units': 3}


def load_obj_triangles(path):
    vertices, triangles = [], []
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == 'v':
            vertices.append([float(x) for x in fields[1:4]])
        elif fields[0] == 'f':
            ids = [int(x.split('/')[0]) for x in fields[1:]]
            ids = [i - 1 if i > 0 else len(vertices) + i for i in ids]
            triangles.extend([[ids[0], ids[j], ids[j + 1]] for j in range(1, len(ids) - 1)])
    v, f = np.asarray(vertices, dtype=float), np.asarray(triangles, dtype=int)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or not len(f):
        raise ValueError('mesh must have vertices and triangularizable faces')
    if not np.isfinite(v).all() or (f < 0).any() or (f >= len(v)).any():
        raise ValueError('invalid mesh triangles')
    return v, f


def render_depth(vertices, faces, pose, k, shape):
    """Pinhole CPU z-buffer, pixel centres, perspective-correct depth (metres)."""
    pose = pose_matrix(pose)
    xyz = np.asarray(vertices) @ pose[:3, :3].T + pose[:3, 3]
    if (xyz[:, 2] <= 0).any():
        raise ValueError('mesh crosses camera plane')
    k = np.asarray(k, dtype=float)
    pix = xyz @ k.T
    pix = pix[:, :2] / pix[:, 2:]
    height, width = shape
    out = np.full((height, width), np.inf, dtype=float)
    for face in faces:
        tri = pix[face]; z = xyz[face, 2]
        x0, y0 = np.maximum(np.floor(tri.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(tri.max(0)).astype(int), [width - 1, height - 1])
        if x1 < x0 or y1 < y0:
            continue
        a, b, c = tri
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-12:
            continue
        xx, yy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
        w0 = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / det
        w1 = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / det
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        inverse_z = w0 / z[0] + w1 / z[1] + w2 / z[2]
        values = np.full_like(inverse_z, np.inf)
        np.divide(1, inverse_z, out=values, where=inside & (inverse_z > 0))
        np.minimum(out[y0:y1 + 1, x0:x1 + 1], values, out=out[y0:y1 + 1, x0:x1 + 1])
    out[~np.isfinite(out)] = np.nan
    return out


def erode(mask, pixels):
    result = np.asarray(mask, dtype=bool).copy()
    padded = np.pad(result, pixels, constant_values=False)
    height, width = result.shape
    for y, x in product(range(2 * pixels + 1), repeat=2):
        result &= padded[y:y + height, x:x + width]
    return result


def fit_table_plane(depth, k, scale):
    """Robust plane from a fixed broad table ROI; SAM is never consulted."""
    height, width = depth.shape
    xa, ya, xb, yb = CALIBRATION_RULE['table_roi_fraction']
    ys, xs = np.mgrid[int(ya * height):int(yb * height):3, int(xa * width):int(xb * width):3]
    z = depth[ys, xs]
    valid = np.isfinite(z) & (z >= .1) & (z <= 3)
    z, xs, ys = z[valid], xs[valid], ys[valid]
    if len(z) < 100:
        raise ValueError('insufficient table depth')
    k = np.asarray(k)
    points = np.column_stack(((xs - k[0, 2]) * z / k[0, 0], (ys - k[1, 2]) * z / k[1, 1], z))
    rng = np.random.default_rng(CALIBRATION_RULE['plane_seed'])
    if len(points) > 4000:
        points = points[rng.choice(len(points), 4000, replace=False)]
    tolerance = CALIBRATION_RULE['plane_tolerance_depth_units'] * scale
    best = None; best_n = 0
    for _ in range(CALIBRATION_RULE['plane_ransac_iterations']):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal /= length; offset = -normal @ a
        inliers = np.abs(points @ normal + offset) <= tolerance
        if inliers.sum() > best_n:
            best, best_n = inliers, int(inliers.sum())
    if best_n < 100:
        raise ValueError('insufficient table-plane consensus')
    for _ in range(3):
        center = points[best].mean(0)
        _, _, vectors = np.linalg.svd(points[best] - center, full_matrices=False)
        normal = vectors[-1]
        if normal[2] > 0:
            normal = -normal
        offset = -normal @ center
        best = np.abs(points @ normal + offset) <= tolerance
    residual = np.abs(points[best] @ normal + offset) * 1000
    return {'normal': normal.tolist(), 'offset_m': float(offset),
            'inlier_fraction': float(best.mean()), 'median_abs_residual_mm': float(np.median(residual)),
            'p90_abs_residual_mm': float(np.quantile(residual, .9))}


def frame_metrics(frame, mesh, pose, table_plane, *, target):
    import json
    info = json.loads(Path(frame['camera_info_path']).read_text())
    with Image.open(frame['depth_path']) as image:
        depth = np.asarray(image, dtype=float) * float(info['depth_scale_m_per_unit'])
    if depth.shape != (info['height'], info['width']):
        raise ValueError('depth and intrinsics dimensions differ')
    vertices, faces = np.asarray(mesh['vertices_m']), np.asarray(mesh['faces'])
    rendered = render_depth(vertices, faces, pose, info['K'], depth.shape)
    footprint = np.isfinite(rendered)
    interior = erode(footprint, CALIBRATION_RULE['render_interior_erosion_px'])
    if not interior.any():
        raise ValueError('empty rendered interior')
    valid = interior & np.isfinite(depth) & (depth >= .1) & (depth <= 3)
    if not valid.any():
        raise ValueError('no observed depth in rendered interior')
    residuals = (rendered[valid] - depth[valid]) * 1000
    result = {'rendered_pixels': int(footprint.sum()), 'interior_pixels': int(interior.sum()),
              'valid_depth_fraction': float(valid.sum() / interior.sum()),
              'depth_abs_p90_mm': float(np.quantile(np.abs(residuals), CALIBRATION_RULE['depth_residual_quantile'])),
              'depth_abs_median_mm': float(np.median(np.abs(residuals))),
              'depth_signed_median_mm': float(np.median(residuals))}
    if target:
        t = pose_matrix(pose)
        n, d = np.array(table_plane['normal']), table_plane['offset_m']
        xyz = vertices @ t[:3, :3].T + t[:3, 3]
        heights = (xyz @ n + d) * 1000
        long_axis = int(np.argmax(mesh['extents_m']))
        carton_height = max(mesh['extents_m']) * 1000
        tilt = np.rad2deg(np.arccos(np.clip(abs(t[:3, long_axis] @ n), -1, 1)))
        result.update(upright_tilt_deg=float(tilt), carton_height_mm=carton_height,
                      top_height_mm=float(heights.max()), bottom_height_mm=float(heights.min()),
                      top_height_error_mm=float(abs(heights.max() - carton_height)),
                      bottom_height_error_mm=float(abs(heights.min())))
    return result


def envelope(values, lower=False):
    values = np.asarray(values, dtype=float)
    median = np.median(values, axis=0)
    mad = np.median(np.abs(values - median), axis=0)
    result = (values.min(0) - 3 * mad) if lower else (values.max(0) + 3 * mad)
    return result.tolist()


def learn_limits(rows, geometry):
    """Exact deterministic recipe; no evaluation/trial records accepted here."""
    target = [row['target'] for row in rows]
    limits = {'target_position_mm': envelope(geometry['position_loo_mm']),
              'target_rotation_deg': envelope(geometry['rotation_loo_deg']),
              'target': {name + '_max': envelope([x[name] for x in target]) for name in
                         ('upright_tilt_deg', 'top_height_error_mm', 'bottom_height_error_mm', 'depth_abs_p90_mm')},
              'target_valid_depth_fraction_min': max(0.0, envelope([x['valid_depth_fraction'] for x in target], lower=True)),
              'obstacle': {}}
    for condition in ('low', 'high'):
        selected = [x['obstacle'] for x in rows if x['condition'] == condition]
        if not selected:
            raise ValueError('need both obstacle conditions for calibration')
        limits['obstacle'][condition] = {'depth_abs_p90_mm_max': envelope([x['depth_abs_p90_mm'] for x in selected]),
            'valid_depth_fraction_min': max(0., envelope([x['valid_depth_fraction'] for x in selected], lower=True)),
            'center_mm_max': envelope(geometry[condition]['center_loo_mm']),
            'extent_relative_max': envelope(geometry[condition]['extent_loo_relative'])}
    return limits
