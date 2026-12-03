"""Explicit numeric conditioning around an existing native VLAFlowMatching.

No model download, optimizer, simulator, or hidden conditioning/cache state.
Supply the pinned native make_att_2d_masks and euler_integrate functions.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..prefix import NumericPrefix


@dataclass(frozen=True)
class Condition:
    slots: torch.Tensor       # B,10,13; already normalized; S ablation is upstream
    state32: torch.Tensor     # B,32; exactly eight normalized proprio channels


def masked_loss(losses, pads):
    if losses.ndim != 3 or tuple(losses.shape[1:]) != (10, 32):
        raise ValueError('Expected native B x 10 x 32 flow losses')
    if pads.shape != losses.shape[:2] or pads.dtype != torch.bool or pads.all(1).any():
        raise ValueError('Expected nonempty boolean terminal masks')
    valid = ~pads
    return (losses[:, :, :7]*valid[:, :, None]).sum((1, 2))/(valid.sum(1)*7)


class StructuredFlow(nn.Module):
    def __init__(self, flow, *, make_att_2d_masks, euler_integrate, encoder_seed=2017):
        super().__init__()
        if (flow.config.chunk_size, flow.config.max_action_dim, flow.config.num_steps) != (10, 32, 10):
            raise ValueError('This diagnostic binds the 10-step/32-internal-channel recipe')
        if flow._rtc_enabled() or not flow.config.use_cache:
            raise ValueError('Only native cached sampling without RTC is qualified here')
        self.flow = flow
        self.make_att_2d_masks = make_att_2d_masks
        self.euler_integrate = euler_integrate
        # Initialize only on CPU, preserving CPU and CUDA policy RNG streams.
        # Avoid torch.manual_seed here: it also seeds CUDA generators.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(encoder_seed)
            temporary = NumericPrefix(flow.state_proj)
        self.slot_encoder = temporary.slot_encoder.to(device=flow.state_proj.weight.device)
        self.roles = temporary.roles.to(device=flow.state_proj.weight.device)
        self.register_buffer('role_index', temporary.role_index.to(flow.state_proj.weight.device), persistent=False)
        # state_proj is registered ONLY under flow; no duplicate state-dict keys.

    def prefix(self, condition):
        slots, state = condition.slots, condition.state32
        if slots.ndim != 3 or tuple(slots.shape[1:]) != (10, 13) or state.shape != (len(slots), 32):
            raise ValueError('Invalid explicit numeric conditioning shapes')
        if slots.device != state.device or slots.device != self.flow.state_proj.weight.device:
            raise ValueError('Numeric inputs and receiver must share a device')
        if not torch.isfinite(slots).all() or not torch.isfinite(state).all() or state[:, 8:].count_nonzero():
            raise ValueError('Nonfinite input or information in proprio padding')
        numeric = self.slot_encoder(slots) + self.roles(self.role_index)[None]
        embeddings = torch.cat([numeric, self.flow.state_proj(state)[:, None]], dim=1)
        pad = torch.ones(len(slots), 11, dtype=torch.bool, device=slots.device)
        flags = torch.zeros_like(pad)
        flags[:, -1] = True
        return embeddings, pad, flags

    def forward(self, condition, actions32, pads, *, noise=None, time=None):
        """Native per-anchor flow loss, with only embed_prefix replaced."""
        prefix = self.prefix(condition)
        return masked_loss(self.losses_from_prefix(prefix, actions32, noise=noise, time=time), pads)

    def losses_from_prefix(self, prefix, actions, *, noise=None, time=None):
        """Explicit boundary also accepts a native prefix for parity checks."""
        if actions.ndim != 3 or tuple(actions.shape[1:]) != (10, 32):
            raise ValueError('Expected normalized/padded native action chunks')
        if noise is None:
            noise = self.flow.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.flow.sample_time(len(actions), actions.device)
        if noise.shape != actions.shape or time.shape != (len(actions),):
            raise ValueError('Invalid fixed noise or flow time')
        expanded = time[:, None, None]
        x_t = expanded*noise + (1-expanded)*actions
        u_t = noise-actions
        prefix_embs, prefix_pad, prefix_flags = prefix
        suffix, suffix_pad, suffix_flags = self.flow.embed_suffix(x_t, time)
        pads = torch.cat([prefix_pad, suffix_pad], dim=1)
        flags = torch.cat([prefix_flags, suffix_flags], dim=1)
        (_, output), _ = self.flow.vlm_with_expert.forward(
            attention_mask=self.make_att_2d_masks(pads, flags),
            position_ids=pads.cumsum(1)-1,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix],
            use_cache=False,
        )
        output = output[:, -self.flow.config.chunk_size:].to(torch.float32)
        return F.mse_loss(u_t, self.flow.action_out_proj(output), reduction='none')

    @torch.no_grad()
    def sample(self, condition, *, noise=None):
        """Return normalized B x 10 x 32; caller slices 7 and unnormalizes."""
        return self.sample_from_prefix(self.prefix(condition), noise=noise)

    @torch.no_grad()
    def sample_from_prefix(self, prefix, *, noise=None, observer=None):
        prefix_embs, prefix_pad, prefix_flags = prefix
        if noise is None:
            noise = self.flow.sample_noise((len(prefix_embs), 10, 32), prefix_embs.device)
        if noise.shape != (len(prefix_embs), 10, 32):
            raise ValueError('Invalid sampling noise')
        _, cache = self.flow.vlm_with_expert.forward(
            attention_mask=self.make_att_2d_masks(prefix_pad, prefix_flags),
            position_ids=prefix_pad.cumsum(1)-1,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.flow.config.use_cache,
        )
        if observer is not None:
            observer.prefill(cache, prefix)

        def step(x, t):
            velocity = self.flow.denoise_step(
                x_t=x, prefix_pad_masks=prefix_pad, past_key_values=cache, timestep=t)
            if observer is not None:
                observer.step(x, t, velocity, cache)
            return velocity

        return self.euler_integrate(
            step,
            noise, self.flow.config.num_steps,
            rtc_processor=self.flow.rtc_processor, rtc_enabled=False,
            inference_delay=None, prev_chunk_left_over=None, execution_horizon=None,
        )


class NativePrefixReference:
    """Test oracle: run native unbound methods with an explicit supplied prefix.

    This object is short-lived in a parity check; the actual native flow is
    never monkey-patched. It is not a production inference/cache mechanism.
    """
    def __init__(self, flow, prefix):
        self.flow = flow
        self.supplied_prefix = prefix

    def __getattr__(self, name):
        return getattr(self.flow, name)

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state=None):
        return self.supplied_prefix
