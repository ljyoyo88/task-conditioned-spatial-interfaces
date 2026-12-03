"""Bounded checks of the actual S actor, without optimizer or simulator steps."""
import numpy as np
import torch
from .core import atomic_json
from .conditioning import changed_geometry
from ..sg_positive.data import TrainingData as SGTrainingData


def information_checks(runtime, data):
    runtime.budget.check()
    sg = SGTrainingData(runtime.bundle, runtime.device)
    if data.values['slots'][:, 2:].count_nonzero() or runtime.condition.slots[:, 2:].count_nonzero():
        raise RuntimeError('G must be zero in training and qualification inputs')
    if not torch.equal(data.values['slots'][:, :2], sg.values['slots'][:, :2]):
        raise RuntimeError('S task slots differ from the SG reference')
    for key in ('state32', 'action', 'action_is_pad'):
        if not torch.equal(data.values[key], sg.values[key]):
            raise RuntimeError('Paired data changed: '+key)
    if not torch.equal(data.actions32, sg.actions32):
        raise RuntimeError('Paired normalized labels changed')
    g1 = torch.Generator().manual_seed(runtime.config['sampler_seed'])
    g2 = torch.Generator().manual_seed(runtime.config['sampler_seed'])
    if any(not torch.equal(data.indices(g1), sg.indices(g2)) for _ in range(3)):
        raise RuntimeError('Paired sampler changed')
    with torch.no_grad(), runtime.amp():
        prefix, pad, flags = runtime.model.prefix(runtime.condition)
    if prefix.shape[1:] != (11, 960) or not pad.all() or not flags[:, -1].all() or flags[:, :-1].any():
        raise RuntimeError('S/SG must use the same 11-token masks')
    with np.load(runtime.bundle/'data/preflight_initial.npz', allow_pickle=False) as f:
        inputs = {k: f[k].copy() for k in f.files}
    runtime.reset(); action, debug = runtime.predict(inputs)
    runtime.reset(); altered, altered_debug = runtime.predict(changed_geometry(inputs))
    if action.tobytes() != altered.tobytes() or debug != altered_debug:
        raise RuntimeError('Actual S actor leaked surrounding G information')
    task_changed = {k: v.copy() for k, v in inputs.items()}
    task_changed['task_slots'][0, 0] += .1
    runtime.reset(); _, task_debug = runtime.predict(task_changed)
    if task_debug['raw_chunk'] == debug['raw_chunk']:
        raise RuntimeError('S perturbation did not affect the actual actor')
    runtime.reset()
    report = {'status': 'PASS', 'anchors': 475, 'qualification_anchors': 24,
              'all_normalized_G_channels_zero': True, 'S_state_labels_sampler_match_SG': True,
              'same_11_tokens_roles_masks': True, 'actual_G_perturbation_bitwise_invariant': True,
              'actual_S_perturbation_changes_raw_prediction': True,
              'optimizer_updates': 0, 'policy_steps': 0}
    atomic_json(runtime.out/'information_boundary.json', report)
    return report
