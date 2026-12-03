"""One batch96 update, with no cached encoder outputs or microbatch fallback."""
import torch
from ..sg_probe.common import learning_rate
from ..sg_probe.engine import optimizer_for, encoder_snapshot, encoder_change
from ..sg_probe.gates import gradient_report
from ..sg_probe.structured_flow import masked_loss


def update(runtime, data, optimizer, generator, step, *, audit=False):
    runtime.budget.check()
    indices = data.indices(generator)
    if len(indices) != runtime.config['effective_batch_size'] or len(indices) != 96:
        raise RuntimeError('The formal batch must be exactly 12 episodes x 8 anchors')
    condition, actions, pads = data.batch(indices)
    runtime.model.train()
    optimizer.zero_grad(set_to_none=True)
    lr = learning_rate(step, runtime.config)
    for group in optimizer.param_groups:
        group['lr'] = lr
    with runtime.amp():
        prefix = runtime.model.prefix(condition)
        if audit:
            prefix[0].retain_grad()
        # Native samplers consume the policy CPU/CUDA RNG, restored in checkpoints.
        losses = runtime.model.losses_from_prefix(prefix, actions)
        loss = masked_loss(losses, pads).mean()
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite flow loss')
    loss.backward()
    before = gradient_report(runtime, prefix[0]) if audit else None
    if audit and not before['pass']:
        raise RuntimeError('Full-batch gradient audit failed')
    parameters = [p for p in runtime.model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(parameters, runtime.config['gradient_clip'], error_if_nonfinite=True)
    after = gradient_report(runtime) if audit else None
    runtime.budget.check()
    optimizer.step()
    runtime.synchronize()
    row = {'loss': float(loss.detach()), 'learning_rate': lr, 'grad_norm_before_clip': float(norm)}
    if audit:
        row['gradient_audit'] = {'before_clip': before, 'after_clip': after}
        row['sampled_indices'] = indices.tolist()
    return row
