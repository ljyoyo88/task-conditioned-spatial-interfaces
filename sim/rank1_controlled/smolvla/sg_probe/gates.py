"""G0/G1 real-path qualification and G2/G3 fixed-bank diagnostics."""
import weakref

import torch

from .common import (Checks, NativeNoiseStream, PACKAGE, atomic_json, cpu, loss_summary,
                     read, same_bits, save_torch, sha, tensor_stats)
from .structured_flow import Condition, NativePrefixReference, masked_loss


def make_banks(runtime):
    """Call native samplers in isolated CPU/CUDA streams, before encoder initialization."""
    c, flow = runtime.config, runtime.flow
    flow_rng = NativeNoiseStream(c['evaluation_noise_bank_seed'], runtime.device)
    sample_rng = NativeNoiseStream(c['sampling_noise_bank_seed'], runtime.device)
    draws = [flow_rng.draw(flow) for _ in range(c['evaluation_draws_per_anchor'])]
    banks = {'flow_noise': torch.stack([v[0] for v in draws]),
             'flow_time': torch.stack([v[1] for v in draws]),
             'sample_noise': torch.stack([sample_rng.draw(flow, include_time=False)[0]
                                          for _ in range(c['sampling_draws_per_anchor'])])}
    digest = save_torch(runtime.out/'noise_banks.pt', cpu(banks))
    atomic_json(runtime.out/'noise_banks.json', {'sha256': digest, 'before_encoder_initialization': True,
        'flow_seed': c['evaluation_noise_bank_seed'], 'sample_seed': c['sampling_noise_bank_seed'],
        'shapes': {k: list(v.shape) for k, v in banks.items()}, 'used_for_backward': False})
    return banks


def joint_velocity(runtime, prefix, x, timestep):
    """Independent no-cache reference: recompute prefix + current suffix at every step."""
    embeddings, prefix_pad, prefix_flags = prefix
    suffix, suffix_pad, suffix_flags = runtime.flow.embed_suffix(x, timestep)
    pads = torch.cat((prefix_pad, suffix_pad), 1)
    flags = torch.cat((prefix_flags, suffix_flags), 1)
    outputs, _ = runtime.flow.vlm_with_expert.forward(
        attention_mask=runtime.make_mask(pads, flags), position_ids=pads.cumsum(1)-1,
        past_key_values=None, inputs_embeds=[embeddings, suffix], use_cache=False)
    return runtime.flow.action_out_proj(outputs[1][:, -10:].float())


def cache_lengths(cache):
    if cache is None:
        return []
    return [int(layer.keys.shape[-2]) for layer in cache.layers if getattr(layer, 'keys', None) is not None]


class SampleObserver:
    def __init__(self, runtime, prefix, checks, name, tolerance, seen, cross_budget=None):
        self.runtime, self.prefix, self.checks, self.name = runtime, prefix, checks, name
        self.tolerance, self.seen = tolerance, seen
        self.cross_budget = cross_budget
        self.trace, self.cache_rows = [], []

    def prefill(self, cache, prefix):
        self.checks.require(self.name+'/fresh_cache', cache is not None and not any(r() is cache for r in self.seen))
        self.seen.append(weakref.ref(cache))
        lengths = cache_lengths(cache)
        self.checks.require(self.name+'/prefill_lengths', bool(lengths) and all(v == prefix[0].shape[1] for v in lengths),
                            lengths=lengths, prefix_length=prefix[0].shape[1])
        self.cache_rows.append({'prefill': lengths})

    def step(self, x, timestep, velocity, cache):
        step = len(self.trace)
        self.runtime.budget.check()
        lengths = cache_lengths(cache)
        self.checks.require(f'{self.name}/crop_{step}', bool(lengths) and all(v == self.prefix[0].shape[1] for v in lengths),
                            lengths=lengths)
        # This is a different computation path, not a second wrapper around denoise_step.
        uncached = joint_velocity(self.runtime, self.prefix, x, timestep)
        self.checks.compare(f'{self.name}/cached_vs_joint_velocity_{step}', velocity, uncached,
                            cross_path=True, numerical_budget=self.cross_budget, evidence={'x': x, 'time': timestep,
                                'case_inputs': self.name.rsplit('/', 1)[0].replace('/', '_')+'_inputs.pt'},
                            **self.tolerance)
        self.trace.append({'x': cpu(x), 'time': cpu(timestep), 'velocity': cpu(velocity),
                           'joint_velocity': cpu(uncached)})
        self.cache_rows.append({'after_denoise': lengths})


class TracedNativeReference(NativePrefixReference):
    """Test-local object; never patches the live flow or keeps cross-call conditioning."""
    def __init__(self, flow, prefix, observer):
        super().__init__(flow, prefix)
        self.observer = observer
        self.prefilled = False

    def denoise_step(self, **kwargs):
        cache = kwargs['past_key_values']
        if not self.prefilled:
            self.observer.prefill(cache, self.supplied_prefix)
            self.prefilled = True
        velocity = type(self.flow).denoise_step(self, **kwargs)
        self.observer.step(kwargs['x_t'], kwargs['timestep'], velocity, cache)
        return velocity


def gradient_capture(runtime, prefix, state, actions, pads, noise, timestep, *, native):
    model, flow = runtime.model, runtime.flow
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if native:
        reference = NativePrefixReference(flow, prefix)
        losses = type(flow).forward(reference, [], [], None, None, state, actions, noise, timestep)
    else:
        losses = model.losses_from_prefix(prefix, actions, noise=noise, time=timestep)
    reduction = masked_loss(losses, pads)
    # Mask checks concern gradients of output losses; input actions can couple across time.
    output_gradient, = torch.autograd.grad(reduction.sum(), losses, retain_graph=True)
    grads = torch.autograd.grad(reduction.mean(), [p for _, p in named]+[prefix[0]],
                                allow_unused=True, retain_graph=native)
    return {'losses': cpu(losses), 'reduction': cpu(reduction), 'output_gradient': cpu(output_gradient),
            'prefix_gradient': cpu(grads[-1]),
            'parameters': {n: cpu(g) for (n, _), g in zip(named, grads[:-1], strict=True)}}


def g0(runtime, banks, *, diagnostic_only=False):
    checks = Checks(runtime.out, runtime.budget, collect_cross_path=diagnostic_only)
    policy_name = runtime.config.get('g0_cross_path_policy') if not diagnostic_only else None
    policy = read(PACKAGE/policy_name) if policy_name else None
    # The revised qualification uses fresh noise; G2/G3 banks and all training seeds stay fixed.
    sample_seed = policy['qualification_sample_noise_seed'] if policy else None
    qualification_samples = NativeNoiseStream(sample_seed, runtime.device).draw(runtime.flow, include_time=False)[0] if policy else banks['sample_noise'][0]
    if policy:
        digest = save_torch(runtime.out/'G0_qualification_noise.pt', cpu(qualification_samples))
        atomic_json(runtime.out/'G0_policy.json', {'policy': policy, 'sha256': sha(PACKAGE/policy_name),
                    'qualification_noise_sha256': digest, 'diagnostic_banks_used_for_sampling_qualification': False})
    runtime.model.eval()
    frozen_before = runtime.frozen_hash()
    all_before = {n: cpu(p) for n, p in runtime.model.named_parameters() if p.requires_grad}
    checks.compare('processor/state_8_to_32', runtime.processed_state, runtime.condition.state32, atol=1e-6, rtol=1e-5)
    checks.compare('processor/actions_7_to_32', runtime.processed_actions, runtime.actions, atol=1e-6, rtol=1e-5)
    checks.compare('processor/terminal_masks', runtime.processed_pads, runtime.pads)
    # Native postprocessor uses std (no epsilon) during inverse MEAN_STD.
    mean = torch.tensor(runtime.contract['action_mean'], device=runtime.device)
    std = torch.tensor(runtime.contract['action_std'], device=runtime.device)
    checks.compare('processor/raw_inverse', runtime.raw_actions(runtime.actions),
                   runtime.actions[..., :7]*std+mean, atol=1e-6, rtol=1e-5)
    cache_seen = []
    qualification_noise, qualification_time = NativeNoiseStream(7017, runtime.device).draw(runtime.flow)
    for precision in ('fp32', 'bf16'):
        cross_budget = policy['precision'][precision] if policy else None
        tolerance = {'atol': 1e-6, 'rtol': 1e-5} if precision == 'fp32' else {'atol': 0., 'rtol': 0.}
        gradient_tolerance = {'atol': 1e-7, 'rtol': 1e-4} if precision == 'fp32' else tolerance
        # The B=1 case uses an actual short final chunk, without changing labels.
        for indices in (slice(3, 4), slice(0, 24)):
            state, actions, pads = runtime.condition.state32[indices], runtime.actions[indices], runtime.pads[indices]
            condition = Condition(runtime.condition.slots[indices], state)
            noise, timestep = qualification_noise[indices], qualification_time[indices]
            for path in ('rgb_text', 'numeric'):
                name = f'{precision}/B{len(actions)}/{path}'
                if diagnostic_only:
                    print(f'G0 diagnostic: {name}', flush=True)
                runtime.budget.check()
                with runtime.amp(precision):
                    prefix = runtime.native_prefix(indices) if path == 'rgb_text' else runtime.model.prefix(condition)
                    native = gradient_capture(runtime, prefix, state, actions, pads, noise, timestep, native=True)
                    candidate = gradient_capture(runtime, prefix, state, actions, pads, noise, timestep, native=False)
                for key in ('losses', 'reduction', 'prefix_gradient'):
                    checks.require(name+'/'+key+'_present', native[key] is not None and candidate[key] is not None)
                    checks.compare(name+'/'+key, candidate[key], native[key], **tolerance)
                for param, expected in native['parameters'].items():
                    actual = candidate['parameters'][param]
                    if actual is None or expected is None:
                        allowed = path == 'rgb_text' and param.startswith(('slot_encoder.', 'roles.'))
                        checks.require(name+'/unused/'+param, allowed and actual is None and expected is None,
                                       explanation='Numeric encoder is not in the native RGB/text prefix graph' if allowed else 'Unexpected disconnected parameter')
                    else:
                        checks.compare(name+'/gradient/'+param, actual, expected, **gradient_tolerance)
                for label, result in (('native', native), ('wrapper', candidate)):
                    mask = pads.cpu()[:, :, None].expand_as(result['output_gradient']).clone()
                    mask[:, :, 7:] = True
                    checks.require(name+'/'+label+'_masked_gradients_zero', not result['output_gradient'][mask].count_nonzero())
                del native, candidate, prefix
                with torch.no_grad(), runtime.amp(precision):
                    prefix = runtime.native_prefix(indices) if path == 'rgb_text' else runtime.model.prefix(condition)
                    sample_noise = qualification_samples[indices]
                    untouched_noise = sample_noise.clone()
                    if diagnostic_only:
                        save_torch(runtime.out/(name.replace('/', '_')+'_inputs.pt'), cpu({
                            'prefix': prefix, 'state': state, 'slots': condition.slots,
                            'actions': actions, 'pads': pads, 'sample_noise': sample_noise,
                            'qualification_noise': noise, 'qualification_time': timestep,
                            'anchor_indices': list(range(24))[indices], 'precision': precision,
                            'source_hashes': runtime.source_hashes}))
                    native_observer = SampleObserver(runtime, prefix, checks, name+'/native', tolerance, cache_seen, cross_budget)
                    reference = TracedNativeReference(runtime.flow, prefix, native_observer)
                    expected = type(runtime.flow).sample_actions(reference, [], [], None, None, state, noise=sample_noise)
                    observer = SampleObserver(runtime, prefix, checks, name+'/wrapper', tolerance, cache_seen, cross_budget)
                    actual = runtime.model.sample_from_prefix(prefix, noise=sample_noise, observer=observer)
                    checks.require(name+'/ten_steps', len(observer.trace) == len(native_observer.trace) == 10)
                    for i, (a, b) in enumerate(zip(observer.trace, native_observer.trace, strict=True)):
                        for key in ('x', 'time', 'velocity'):
                            checks.compare(f'{name}/native_vs_wrapper/{i}/{key}', a[key], b[key], **tolerance)
                    checks.compare(name+'/normalized_chunk', actual, expected, **tolerance)
                    checks.compare(name+'/raw_chunk', runtime.raw_actions(actual), runtime.raw_actions(expected), **tolerance)
                    independent = runtime.euler(lambda x, t: joint_velocity(runtime, prefix, x, t), sample_noise, 10)
                    checks.compare(name+'/independent_uncached_chunk', actual, independent,
                                   cross_path=True, numerical_budget=cross_budget, **tolerance)
                    if diagnostic_only or policy:
                        raw, raw_independent = runtime.raw_actions(actual), runtime.raw_actions(independent)
                        checks.compare(name+'/independent_uncached_raw_chunk', raw, raw_independent,
                                       cross_path=True, numerical_budget=cross_budget, **tolerance)
                        checks.compare(name+'/independent_uncached_valid_actions', raw[~pads], raw_independent[~pads],
                                       cross_path=True, numerical_budget=cross_budget, **tolerance)
                    checks.compare(name+'/repeat', runtime.model.sample_from_prefix(prefix, noise=sample_noise), actual)
                    alternate_condition = Condition(runtime.condition.slots[runtime.donors][indices], state)
                    alternate = runtime.model.prefix(alternate_condition)
                    runtime.model.sample_from_prefix(alternate, noise=sample_noise)
                    checks.compare(name+'/after_condition_switch', runtime.model.sample_from_prefix(prefix, noise=sample_noise), actual)
                    checks.compare(name+'/sampling_noise_unmodified', sample_noise, untouched_noise)
                    save_torch(runtime.out/f'G0_{precision}_B{len(actions)}_{path}.pt',
                               {'native': native_observer.trace, 'wrapper': observer.trace,
                                'normalized_chunk': cpu(actual), 'raw_chunk': cpu(runtime.raw_actions(actual)),
                                'independent_uncached_chunk': cpu(independent),
                                'cache': {'native': native_observer.cache_rows, 'wrapper': observer.cache_rows}})
                checks.flush()
    checks.require('frozen_parameters_unchanged', runtime.frozen_hash() == frozen_before)
    for name, p in runtime.model.named_parameters():
        if p.requires_grad:
            checks.compare('no_updates/'+name, p, all_before[name])
        else:
            checks.require('frozen_grad_none/'+name, p.grad is None)
    checks.flush()
    cross_path = [r for r in checks.rows if r.get('comparison_kind') == 'cross_path']
    failed_cross_path = [r for r in cross_path if not r['pass']]
    result = {'status': ('REVIEW_REQUIRED' if failed_cross_path else 'PASS_G0_ONLY') if diagnostic_only else 'PASS',
              'diagnostic_only': diagnostic_only, 'optimizer_updates': 0, 'checks': len(checks.rows),
              'same_path_checks_passed': True, 'cross_path_comparisons': len(cross_path),
              'cross_path_mismatches': len(failed_cross_path),
              'cross_path_thresholds': policy['revision'] if policy else 'Original thresholds unchanged; a collected mismatch is not a PASS',
              'cross_path_policy_sha256': sha(PACKAGE/policy_name) if policy else None,
              'sampling_qualification_seed': sample_seed if policy else 5017,
              'cross_path_original_threshold_mismatches': sum(not r.get('pass_under_original_tolerance', r['pass']) for r in cross_path),
              'gradient_noise_seed': 7017, 'diagnostic_banks_used_for_backward': False,
              'precision_order': ['fp32', 'bf16'], 'bf16_tolerance': 'Same-path bitwise/exact; cross-path follows the reported policy',
              'frozen_parameter_hash': frozen_before}
    atomic_json(runtime.out/'G0.json', result)
    return result


def gradient_report(runtime, prefix=None):
    parameters = {n: tensor_stats(p.grad) for n, p in runtime.model.named_parameters() if p.requires_grad}
    frozen = {n: p.grad is None for n, p in runtime.frozen_named()}
    report = {'parameters': parameters, 'frozen_grad_is_none': frozen,
              'prefix': tensor_stats(prefix.grad) if prefix is not None else None}
    report['pass'] = all(v['present'] and v['finite'] for v in parameters.values()) and all(frozen.values())
    report['pass'] &= all(v['nonzero'] for n, v in parameters.items() if n.startswith(('slot_encoder.', 'roles.')))
    if prefix is not None:
        report['pass'] &= report['prefix']['present'] and report['prefix']['finite'] and report['prefix']['nonzero']
    report['disconnected_parameters'] = [n for n, v in parameters.items() if not v['present']]
    return report


def g1(runtime, banks):
    runtime.budget.check()
    runtime.model.train()
    runtime.model.zero_grad(set_to_none=True)
    initial_hash = runtime.frozen_hash()
    # Qualification uses its own sampler stream. The diagnostic banks never enter backward.
    stream = NativeNoiseStream(6017, runtime.device)
    noise, timestep = stream.draw(runtime.flow)
    with runtime.amp():
        prefix = runtime.model.prefix(runtime.condition)
        prefix[0].retain_grad()
        loss = masked_loss(runtime.model.losses_from_prefix(prefix, runtime.actions, noise=noise, time=timestep), runtime.pads).mean()
    loss.backward()
    report = gradient_report(runtime, prefix[0])
    report.update({'loss': float(loss.detach()), 'optimizer_updates': 0,
                   'frozen_parameter_hash': runtime.frozen_hash(), 'gradient_noise_seed': 6017})
    report['pass'] &= report['frozen_parameter_hash'] == initial_hash
    report['status'] = 'PASS' if report['pass'] else 'FAILED'
    atomic_json(runtime.out/'G1.json', report)
    runtime.model.zero_grad(set_to_none=True)
    runtime.model.eval()
    if not report['pass']:
        raise RuntimeError('G1 failed: inspect per-parameter and prefix gradients; no training was started')
    return report


@torch.no_grad()
def flow_bank(runtime, banks, condition=None):
    runtime.model.eval()
    values = []
    with runtime.amp():
        prefix = runtime.model.prefix(condition or runtime.condition)
        for noise, timestep in zip(banks['flow_noise'], banks['flow_time'], strict=True):
            runtime.budget.check()
            values.append(cpu(runtime.model.losses_from_prefix(prefix, runtime.actions, noise=noise, time=timestep)))
    losses = torch.stack(values)
    if not torch.isfinite(losses).all():
        raise RuntimeError('Nonfinite diagnostic flow loss')
    return losses, loss_summary(losses, runtime.pads.cpu(), runtime.cells)


@torch.no_grad()
def sample_bank(runtime, banks, condition=None):
    runtime.model.eval()
    normalized, raw = [], []
    with runtime.amp():
        prefix = runtime.model.prefix(condition or runtime.condition)
        for noise in banks['sample_noise']:
            runtime.budget.check()
            sample = runtime.model.sample_from_prefix(prefix, noise=noise)
            normalized.append(cpu(sample))
            raw.append(cpu(runtime.raw_actions(sample)))
    normalized, raw = torch.stack(normalized), torch.stack(raw)
    if not torch.isfinite(raw).all():
        raise RuntimeError('Nonfinite sampled action')
    return normalized, raw


def action_summary(raw, target, pads):
    valid = (~pads).float()
    error = (raw-target[None]).abs()
    per_anchor_channel = (error*valid[None, :, :, None]).sum(2)/valid.sum(1)[None, :, None]
    signs = (raw[..., 6].sign() == target[None, ..., 6].sign()).float()
    sign_rate = (signs*valid[None]).sum(2)/valid.sum(1)[None]
    valid_samples = raw[:, ~pads, :].reshape(-1, 7)
    return {'raw_mae_per_channel': per_anchor_channel.mean((0, 1)).tolist(),
            'gripper_sign_agreement': float(sign_rate.mean()),
            'raw_action_distribution': {'min': valid_samples.amin(0).tolist(), 'max': valid_samples.amax(0).tolist(),
                'mean': valid_samples.mean(0).tolist(), 'std': valid_samples.std(0, unbiased=False).tolist(),
                'quantiles_05_50_95': torch.quantile(valid_samples, torch.tensor([.05, .5, .95]), dim=0).tolist()},
            'all_draws_used': True}


def diagnostic(runtime, banks, step, *, endpoint=False):
    """G2 fixed-flow measurements; G3 and sampling only at initialization/endpoint."""
    losses, summary = flow_bank(runtime, banks)
    artifact = {'losses': losses}
    result = {'update': step, 'flow': summary}
    if endpoint:
        mismatch = Condition(runtime.condition.slots[runtime.donors], runtime.condition.state32)
        wrong_losses, wrong_summary = flow_bank(runtime, banks, mismatch)
        repeated_losses, repeated_summary = flow_bank(runtime, banks)
        normalized, raw = sample_bank(runtime, banks)
        wrong_normalized, wrong_raw = sample_bank(runtime, banks, mismatch)
        repeated_normalized, repeated_raw = sample_bank(runtime, banks)
        artifact.update({'wrong_losses': wrong_losses, 'repeated_losses': repeated_losses,
                         'normalized': normalized, 'raw': raw, 'wrong_normalized': wrong_normalized,
                         'wrong_raw': wrong_raw, 'repeated_normalized': repeated_normalized, 'repeated_raw': repeated_raw})
        result['sampling'] = action_summary(raw, runtime.arrays['action'].cpu(), runtime.pads.cpu())
        valid = ~runtime.pads.cpu()
        repeat_loss_error = float((losses-repeated_losses)[..., :7][:, valid, :].abs().max())
        repeat_action_error = float((raw-repeated_raw)[:, valid, :].abs().max())
        loss_effect = float((losses-wrong_losses)[..., :7][:, valid, :].abs().max())
        action_effect = float((raw-wrong_raw)[:, valid, :].abs().max())
        gap = wrong_summary['overall'] - summary['overall']
        gap_floor = abs(repeated_summary['overall'] - summary['overall'])
        response = loss_effect > repeat_loss_error or action_effect > repeat_action_error
        repeat_exact = same_bits(raw, repeated_raw) and same_bits(normalized, repeated_normalized) and same_bits(losses, repeated_losses)
        action_delta = (wrong_raw - raw)[:, valid, :].reshape(-1, 7)
        result['G3'] = {'status': ('FAILED_REPEATABILITY' if not repeat_exact else
            ('NO_MEASURABLE_RESPONSE' if not response else ('RESPONSE_AND_CORRECT_ADVANTAGE' if gap > gap_floor else 'RESPONSE_WITHOUT_CORRECT_ADVANTAGE'))),
            'donor_indices': runtime.metadata['donor_indices'], 'correct_flow': summary, 'mismatched_flow': wrong_summary,
            'mismatched_minus_correct_loss': gap, 'repeat_loss_max_error': repeat_loss_error,
            'repeat_action_max_error': repeat_action_error, 'repeat_exact': repeat_exact,
            'condition_loss_max_effect': loss_effect, 'condition_action_max_effect': action_effect,
            'action_delta_mean_per_channel': action_delta.mean(0).tolist(),
            'action_delta_mean_abs_per_channel': action_delta.abs().mean(0).tolist(),
            'action_delta_max_abs_per_channel': action_delta.abs().amax(0).tolist(),
            'scope': 'Same training batch, joint numeric S/G response; not generalization or independent G attribution'}
    stem = f'diagnostic_{step:04d}' + ('_endpoint' if endpoint else '')
    artifact_sha = save_torch(runtime.out/f'{stem}.pt', artifact)
    result['artifact_sha256'] = artifact_sha
    result['artifact'] = f'{stem}.pt'
    atomic_json(runtime.out/f'{stem}.json', result)
    return result
