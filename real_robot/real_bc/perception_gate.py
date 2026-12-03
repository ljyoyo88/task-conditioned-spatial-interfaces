"""Outcome-blind geometry gate shared by retrospective audit and live capture.

Python 3.10; numpy/Pillow only. No policy inference, hardware or mask mutation.
"""
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .features import pose_matrix, scene_from_perception
from .io_utils import file_sha256, read_json, write_json
from .target_symmetry import D2, canonicalize_perception

from .pose_quality import CALIBRATION_RULE, frame_metrics, learn_limits

RULE = 'perception_pose_v2_1101'


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def angle_deg(rotations, rotation):
    rs = np.asarray(rotations)
    return np.rad2deg(np.arccos(np.clip((np.einsum('nij,ij->n', rs, rotation) - 1) / 2, -1, 1)))


def convex_hull(points):
    points = sorted(set(map(tuple, np.asarray(points, dtype=float))))
    if len(points) < 3:
        raise ValueError('degenerate projected box')

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        raise ValueError('degenerate projected box')
    return hull


def projection_metrics(mask, pose, center, extents, k):
    """Rasterized convex hull of the eight mesh AABB corners, not a 2D rectangle."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError('empty or invalid mask')
    t = pose_matrix(pose)
    center, extents, k = map(lambda x: np.asarray(x, dtype=float), (center, extents, k))
    if center.shape != (3,) or extents.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(extents).all() or (extents <= 0).any():
        raise ValueError('invalid mesh box')
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError('invalid camera intrinsics')
    corners = center + np.array(list(product((-1, 1), repeat=3))) * extents / 2
    xyz = corners @ t[:3, :3].T + t[:3, 3]
    if (xyz[:, 2] <= 0).any():
        raise ValueError('box behind camera')
    pixels = xyz @ k.T
    pixels = pixels[:, :2] / pixels[:, 2:]
    height, width = mask.shape
    if (np.abs(pixels) > 1e7).any():
        raise ValueError('invalid projection')
    hull = convex_hull(pixels)
    inside = bool((pixels[:, 0] >= 0).all() and (pixels[:, 0] < width).all()
                  and (pixels[:, 1] >= 0).all() and (pixels[:, 1] < height).all())
    canvas = Image.new('1', (width, height))
    ImageDraw.Draw(canvas).polygon(hull, fill=1)
    projected = np.asarray(canvas, dtype=bool)
    intersection = int((projected & mask).sum())
    p_area, m_area = int(projected.sum()), int(mask.sum())
    union = p_area + m_area - intersection
    if p_area == 0:
        raise ValueError('projection outside image')
    return {'iou': intersection / union, 'mask_coverage': intersection / m_area,
            'projection_coverage': intersection / p_area, 'mask_pixels': m_area,
            'projection_pixels': p_area, 'intersection_pixels': intersection,
            'projected_corners_in_image': inside, 'hull_px': [list(p) for p in hull],
            'box_depth_min_max_mm': (xyz[:, 2][[xyz[:, 2].argmin(), xyz[:, 2].argmax()]] * 1000).tolist()}


def validate_reference(reference):
    if (reference.get('rule') != RULE or reference.get('calibration_rule') != CALIBRATION_RULE
            or reference.get('thresholds') != learn_limits(reference['calibration_rows'], reference['calibration_geometry'])):
        raise ValueError('unknown or modified perception gate rules')
    if not reference.get('episodes') or not reference.get('checkpoint_sha256'):
        raise ValueError('gate reference needs training episodes and checkpoint bindings')
    if reference.get('target_symmetry') != 'd2_camera_v1':
        raise ValueError('gate requires the frozen D2 geometry contract')
    for ep in reference['episodes']:
        pose_matrix(ep['T_target'])
    return reference


def bind_reference(path, checkpoint_path, checkpoint):
    ref = validate_reference(read_json(path))
    if file_sha256(checkpoint_path) not in ref['checkpoint_sha256'].values():
        raise ValueError('gate reference does not bind this checkpoint')
    if checkpoint.get('dataset_fingerprint') != ref['dataset_fingerprint']:
        raise ValueError('gate training dataset fingerprint mismatch')
    if checkpoint['config'].get('target_symmetry') != ref['target_symmetry']:
        raise ValueError('checkpoint target symmetry mismatch')
    return ref


def assess_frame(frame, mesh, pose, reference, *, target, condition):
    reasons, result = [], {}
    try:
        if frame.get('mesh_sha256') != mesh['sha256']:
            raise ValueError('mesh_hash_mismatch')
        source_hashes = frame.get('input_sha256', {})
        verified = {}
        for key in ('rgb_path', 'depth_path', 'camera_info_path'):
            path = Path(frame[key])
            actual = file_sha256(path)
            if source_hashes.get(str(path)) != actual:
                raise ValueError('missing_or_changed_input_hash:' + key)
            verified[str(path)] = actual
        result['input_sha256'] = verified
        info = read_json(frame['camera_info_path'])
        with Image.open(frame['rgb_path']) as im:
            if im.size != (info['width'], info['height']):
                raise ValueError('unaligned_image_shapes')
        result.update(frame_metrics(frame, mesh, pose, reference['table_plane'], target=target))
        limits = reference['thresholds']
        tests = limits['target'] if target else {'depth_abs_p90_mm_max': limits['obstacle'][condition]['depth_abs_p90_mm_max']}
        for name, limit in tests.items():
            metric = name.removesuffix('_max')
            if result[metric] > limit + 1e-6:
                reasons.append(metric + '_above_training_envelope')
        minimum = limits['target_valid_depth_fraction_min'] if target else limits['obstacle'][condition]['valid_depth_fraction_min']
        if result['valid_depth_fraction'] + 1e-9 < minimum:
            reasons.append('valid_depth_fraction_below_training_envelope')
        # SAM overlap and upstream mask QC are diagnostics only. Neither can
        # change the pose decision, including missing/changed/empty masks.
        diagnostic = {'used_for_acceptance': False, 'upstream_qc': frame.get('qc')}
        try:
            path = Path(frame['mask_path'])
            diagnostic['input_hash_matches'] = source_hashes.get(str(path)) == file_sha256(path)
            with Image.open(path) as im:
                mask = np.asarray(im.convert('L')) > 0
            if mask.shape != (info['height'], info['width']):
                raise ValueError('unaligned mask shape')
            diagnostic.update(projection_metrics(mask, pose, mesh['local_center_m'], mesh['extents_m'], info['K']))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            diagnostic['error'] = str(exc)
        result['mask_diagnostic'] = diagnostic
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reasons.append('unverifiable_frame:' + str(exc))
    return {**result, 'passed': not reasons, 'reasons': reasons}


def assess(perception, condition, reference):
    """Only scene geometry and bound training examples enter the decision."""
    validate_reference(reference)
    result = {'rule': RULE, 'thresholds': reference['thresholds'], 'condition': condition,
              'passed': False, 'reasons': [], 'frames': {}}
    limits = reference['thresholds']
    try:
        # Raw legacy episodes may be audited with the current D2 contract; this
        # does not claim the legacy policy actually received these features.
        p = canonicalize_perception(perception, 'd2_camera_v1')
        scene = scene_from_perception(p, condition, reference['obstacle_vertices_m'], 'd2_camera_v1')
        poses = np.array([ep['T_target'] for ep in reference['episodes']])
        centers = np.array([ep['target_center_m'] for ep in reference['episodes']])
        distances = np.linalg.norm(centers - scene.target[:3], axis=1) * 1000
        angles = angle_deg(poses[:, :3, :3], np.array(p['T_target'])[:3, :3])
        accepted = (distances <= limits['target_position_mm'] + 1e-6) & (angles <= limits['target_rotation_deg'] + 1e-6)
        result['target'] = {'nearest_position_mm': float(distances.min()),
                            'nearest_rotation_deg': float(angles.min()),
                            'jointly_matching_episodes': [ep['episode'] for ep, ok in zip(reference['episodes'], accepted) if ok],
                            'position_m': scene.target[:3].tolist(), 'canonical_R': np.asarray(p['T_target'])[:3, :3].tolist()}
        if not accepted.any():
            result['reasons'].append('target_outside_training_pose_neighborhood')
        if condition != 'none':
            eps = [ep for ep in reference['episodes'] if ep['condition'] == condition]
            if not eps:
                raise ValueError('no same-condition obstacle reference')
            gs = np.array([ep['obstacle'] for ep in eps])
            position = np.linalg.norm(gs[:, 1:4] - scene.obstacle[1:4], axis=1) * 1000
            relative = np.max(np.abs(gs[:, 4:] - scene.obstacle[4:]) / gs[:, 4:], axis=1)
            accepted = (position <= limits['obstacle'][condition]['center_mm_max'] + 1e-6) & (relative <= limits['obstacle'][condition]['extent_relative_max'] + 1e-9)
            result['obstacle'] = {'nearest_center_mm': float(position.min()), 'min_max_relative_extent_error': float(relative.min()),
                                  'jointly_matching_episodes': [ep['episode'] for ep, ok in zip(eps, accepted) if ok]}
            if not accepted.any():
                result['reasons'].append('obstacle_outside_same_condition_neighborhood')
        for name, mesh_name, pose_name in [('target', 'target', 'T_target_raw')] + ([] if condition == 'none' else [('obs_first', 'obstacle', 'T_obs_first')]):
            frame = assess_frame(p['frames'][name], reference['meshes'][mesh_name], p[pose_name],
                                 reference, target=mesh_name == 'target', condition=condition)
            result['frames'][name] = frame
            result['reasons'].extend(name + ':' + reason for reason in frame['reasons'])
        if p.get('qc', {}).get('obstacle_bumped'):
            result['reasons'].append('scene_qc_failed')
    except (ValueError, KeyError, TypeError) as exc:
        result['reasons'].append('unverifiable_scene:' + str(exc))
    result['passed'] = not result['reasons']
    return result


class PerceptionFailed(RuntimeError):
    pass


def acquire_qualified_scene(acquire, reference, output, condition, *, emit=print, review=None, activate_fallback=None):
    """Three total fresh-scene attempts. Never constructs a robot or predicts."""
    output = Path(output)
    log_path = output / 'perception_attempts.json'
    if log_path.exists():
        raise FileExistsError('refusing to reuse perception attempt history')
    history = {'rule': RULE, 'max_attempts': 3, 'attempts': [], 'passed': False,
               'created_at_utc': utc_now(), 'accepted_attempt': None, 'retry_count': 0}
    for number in range(1, 4):
        directory = output / 'perception_attempts' / f'attempt_{number:02d}'
        directory.mkdir(parents=True, exist_ok=False)
        entry = {'attempt': number, 'directory': str(directory.resolve()), 'started_at_utc': utc_now()}
        history['attempts'].append(entry)
        history['retry_count'] = number - 1
        write_json(log_path, history)
        can_retry = True
        try:
            perception = acquire(directory)
            verdict = assess(perception, condition, reference)
            entry['box_source'] = perception.get('box_source', 'default')
            if review is not None:
                approved = bool(review(perception, verdict))
                entry['manual_overlay_approved'] = approved
                if not approved:
                    verdict['reasons'].append('manual_overlay_rejected')
                    verdict['passed'] = False
                # A fixed tight box is tried only after the default attempt
                # fails. Never search boxes using policy success or predictions.
                if not verdict['passed'] and activate_fallback is not None:
                    can_retry = bool(activate_fallback(perception))
                    entry['fallback_activated'] = can_retry
        except (KeyboardInterrupt, EOFError):
            entry.update(status='operator_interrupted', ended_at_utc=utc_now())
            write_json(log_path, history)
            raise
        except Exception as exc:
            verdict = {'rule': RULE, 'passed': False, 'reasons': ['acquisition_error:' + type(exc).__name__ + ':' + str(exc)]}
        write_json(directory / 'gate.json', verdict)
        entry.update(status='passed' if verdict['passed'] else 'failed', gate=verdict,
                     gate_sha256=file_sha256(directory / 'gate.json'), ended_at_utc=utc_now())
        if verdict['passed']:
            history.update(passed=True, accepted_attempt=number)
        write_json(log_path, history)
        if verdict['passed']:
            write_json(output / 'perception.json', perception)
            return perception, history
        emit(f'Perception attempt {number}/3 FAILED: ' + '; '.join(verdict['reasons']))
        if not can_retry:
            raise PerceptionFailed('perception_failed; no further predeclared box fallback; robot was not constructed')
        if number < 3:
            emit('Reuse the captured frame with the predeclared tight target box; obstacle unchanged.'
                 if entry.get('fallback_activated') else
                 'Keep the same placement. Capture and register a fresh scene for the next attempt.')
    raise PerceptionFailed('perception_failed_after_3_attempts; robot was not constructed')
