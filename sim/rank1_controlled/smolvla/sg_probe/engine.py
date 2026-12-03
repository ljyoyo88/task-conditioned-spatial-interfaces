"""A single effective batch of 24, with no retries or microbatch substitution."""
import torch

from .common import atomic_json, cpu, learning_rate, parameter_hash, tensor_stats
from .gates import gradient_report
from .structured_flow import masked_loss


def optimizer_for(runtime):
    c = runtime.config
    params = [p for p in runtime.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=c['learning_rate'], betas=tuple(c['betas']),
                                  weight_decay=c['weight_decay'])
    expected = {id(p) for p in params}
    actual = [id(p) for group in optimizer.param_groups for p in group['params']]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise RuntimeError('Optimizer must contain every trainable parameter exactly once')
    return optimizer


def encoder_snapshot(runtime):
    return {n: cpu(p) for n, p in runtime.model.named_parameters() if n.startswith(('slot_encoder.', 'roles.'))}


def encoder_change(runtime, initial):
    return {n: tensor_stats(cpu(p)-initial[n]) for n, p in runtime.model.named_parameters() if n in initial}


def update(runtime, optimizer, stream, step, *, audit=False):
    runtime.budget.check()
    runtime.model.train()
    optimizer.zero_grad(set_to_none=True)
    lr = learning_rate(step, runtime.config)
    for group in optimizer.param_groups:
        group['lr'] = lr
    noise, timestep = stream.draw(runtime.flow)
    with runtime.amp():
        prefix = runtime.model.prefix(runtime.condition)
        if audit:
            prefix[0].retain_grad()
        losses = runtime.model.losses_from_prefix(prefix, runtime.actions, noise=noise, time=timestep)
        loss = masked_loss(losses, runtime.pads).mean()
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite training loss; stop without updating')
    loss.backward()
    before_clip = gradient_report(runtime, prefix[0]) if audit else None
    if audit and not before_clip['pass']:
        atomic_json(runtime.out/f'G1_update_{step+1:04d}_failed.json', before_clip)
        raise RuntimeError('Training gradient audit failed; stop without updating')
    params = [p for p in runtime.model.parameters() if p.requires_grad]
    norm = torch.nn.utils.clip_grad_norm_(params, runtime.config['gradient_clip'], error_if_nonfinite=True)
    after_clip = gradient_report(runtime) if audit else None
    # Check after backward as well: no optimizer update starts once the budget expires.
    runtime.budget.check()
    optimizer.step()
    runtime.synchronize()
    result = {'loss': float(loss.detach()), 'learning_rate': lr, 'grad_norm_before_clip': float(norm)}
    if audit:
        result['gradient_audit'] = {'before_clip': before_clip, 'after_clip': after_clip}
    return result
