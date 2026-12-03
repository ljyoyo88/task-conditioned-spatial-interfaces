"""Predeclared, arm-independent target prompt boxes and same-frame fallback."""
import copy
from pathlib import Path

from PIL import Image

from .io_utils import file_sha256, read_json, write_json
from .perception_prep import assemble_perception, validate_box

SCHEMA = 'placement_target_boxes_v1'


def load_placement_box(path, placement, default_boxes):
    value = read_json(path)
    if value.get('schema') != SCHEMA or value.get('shared_arms') != ['S', 'SG']:
        raise ValueError('placement boxes must use the shared S/SG schema')
    if value.get('default_boxes_sha256') != file_sha256(default_boxes):
        raise ValueError('placement box calibration bound to different default boxes')
    row = value['placements'][str(placement)]
    if file_sha256(row['source_rgb_path']) != row['source_rgb_sha256']:
        raise ValueError('placement calibration image changed')
    width, height = row['image_size']
    with Image.open(row['source_rgb_path']) as im:
        if im.size != (width, height):
            raise ValueError('calibration dimensions mismatch')
    validate_box(row['target'], width, height)
    return row


def rerun_target(perception, processor, box_record, output, condition, vertices, bump_threshold):
    """Reuse RGB/depth/K and obstacle pose; change only target SAM prompt."""
    Path(output).mkdir(parents=True, exist_ok=True)
    frames = copy.deepcopy(perception['frames'])
    old = frames['target']
    with Image.open(old['rgb_path']) as im:
        if list(im.size) != box_record['image_size']:
            raise ValueError('tight box image dimensions differ from current capture')
    # Reusing input bytes makes the default/tight comparison auditable.
    for key in ('rgb_path', 'depth_path', 'camera_info_path'):
        if file_sha256(old[key]) != old['input_sha256'].get(old[key]):
            raise ValueError('fallback capture changed: ' + key)
    record = processor.make_mask('target', old['rgb_path'], old['depth_path'],
        old['camera_info_path'], box_record['target'], Path(output) / 'perception')
    # A deliberately tight prompt can legitimately be >90% occupied. Retain
    # this old broad-box heuristic as a diagnostic; empty/no-depth still fail.
    record['original_mask_qc'] = copy.deepcopy(record['qc'])
    record['qc']['failures'] = [x for x in record['qc']['failures'] if x != 'mask_over_90_percent_of_box']
    frames['target'] = processor.register(record, old['mesh_path'])
    frames['target']['box_source'] = 'placement_tight'
    result = assemble_perception(frames, condition, vertices, require_last=False,
                                 obstacle_bump_threshold_m=bump_threshold)
    result.update(box_source='placement_tight', reused_capture_from=old['rgb_path'])
    write_json(Path(output) / 'perception.json', result)
    return result
