"""Fixed, non-learned 1-NN over the exact frozen S/SG geometry inputs."""
from pathlib import Path
import numpy as np

from .features import Normalizer, pack_inputs, scene_from_perception
from .io_utils import file_sha256, read_json

RULE = 'geometry_1nn_frozen_normalization_v1'


def geometry_vector(perception, condition, checkpoint, arm):
    """S: target only. SG: target + actual normalized G, absent slot all zero."""
    scene = scene_from_perception(perception, condition, checkpoint['obstacle_vertices_m'],
                                  checkpoint['config']['target_symmetry'])
    slots, _ = pack_inputs(scene, checkpoint['common_start_state'],
                           Normalizer(checkpoint['normalization']), arm)
    return np.concatenate((slots[0, :9], slots[1, :7])).astype(np.float64)


class NearestDemoIndex:
    def __init__(self, checkpoint, data_root):
        self.checkpoint = checkpoint
        self.data_root = Path(data_root)
        self.episodes = []
        for binding in sorted(checkpoint['episodes'], key=lambda x: Path(x['path']).name):
            folder = self.data_root / Path(binding['path']).name
            for name, expected in binding['sha256'].items():
                if file_sha256(folder / name) != expected:
                    raise ValueError('Bound demonstration changed: ' + str(folder / name))
            perception = read_json(folder / 'perception.json')
            self.episodes.append({'episode': folder.name, 'path': str(folder.resolve()),
                                  'condition': binding['condition'], 'binding': binding,
                                  'vectors': {arm: geometry_vector(perception, binding['condition'], checkpoint, arm)
                                              for arm in ('S', 'SG')}})
        if not self.episodes:
            raise ValueError('No bound demonstrations')

    def select(self, perception, condition, arm):
        query = geometry_vector(perception, condition, self.checkpoint, arm)
        candidates = np.stack([ep['vectors'][arm] for ep in self.episodes])
        delta = candidates - query
        distances = np.linalg.norm(delta, axis=1)
        # Fixed lexicographic episode order resolves exact ties; no condition filter.
        index = int(np.argmin(distances))
        ep = self.episodes[index]
        return {'rule': RULE, 'arm': arm, 'query_condition': condition,
                'episode': ep['episode'], 'episode_path': ep['path'],
                'selected_condition': ep['condition'], 'condition_matches': ep['condition'] == condition,
                'distance': float(distances[index]), 'target_distance': float(np.linalg.norm(delta[index, :9])),
                'obstacle_distance': float(np.linalg.norm(delta[index, 9:])),
                'query_vector': query.tolist(), 'selected_vector': candidates[index].tolist(),
                'candidate_count': len(self.episodes),
                'ranking': [{'episode': self.episodes[int(i)]['episode'],
                             'condition': self.episodes[int(i)]['condition'], 'distance': float(distances[i])}
                            for i in np.argsort(distances, kind='stable')],
                'source_sha256': ep['binding']['sha256'], 'trimming': ep['binding']['trimming']}


def prepare_trajectory(selection, common_start):
    """Unretargeted full follower-action sequence with separate start alignment.

    The unmodified replay script ramps to trajectory[0] == common_start. The
    bridge then aligns to the selected demo at <= .02 rad / .003 m per frame.
    All source samples, including stationary ends, retain their original values.
    This is an unreleased draft helper; it does not establish live equivalence.
    """
    source = Path(selection['episode_path']) / 'lowdim.npz'
    if file_sha256(source) != selection['source_sha256']['lowdim.npz']:
        raise ValueError('Selected trajectory changed')
    with np.load(source, allow_pickle=False) as data:
        a = np.asarray(data['action'], dtype=np.float64)
    common = np.asarray(common_start, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 7 or len(a) == 0 or not np.isfinite(a).all():
        raise ValueError('Invalid selected actions')
    delta = a[0] - common
    n = max(1, int(np.ceil(max(np.max(np.abs(delta[:6])) / .02, abs(delta[6]) / .003))))
    bridge = common + np.arange(n + 1)[:, None] / n * delta
    # Last bridge frame is the first recorded action; keep that sample only once.
    trajectory = np.concatenate((bridge[:-1], a))
    return trajectory, {'source': 'bound derived follower action; full source sequence, no trim',
                        'spatial_transform': 'none', 'hand_eye_retargeting': False,
                        'alignment_frames': n, 'demo_frames': len(a),
                        'total_frames': len(trajectory), 'alignment_joint_step_rad': .02,
                        'alignment_gripper_step_m': .003,
                        'first': trajectory[0].tolist(), 'selected_first': a[0].tolist()}
