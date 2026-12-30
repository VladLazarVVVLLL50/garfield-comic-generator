"""Consistent Self-Attention for a batch of comic panels.

Re-implementation of the training-free attention layer from StoryDiffusion
(Zhou et al., NeurIPS 2024, https://arxiv.org/abs/2405.01434). All panels of a
strip are generated in one batch. Inside the self-attention layers of the UNet,
each panel attends to all of its own tokens plus a random sample of the tokens
of the other panels, which pulls the characters toward one shared appearance.
Cross-attention (the text conditioning) is unchanged.

Two details follow the official implementation:

* a warm-up: the first denoising steps use standard attention, so the layout of
  each panel forms before the appearance is shared;
* a stochastic gate: after the warm-up, each attention call is shared only with a
  certain probability. The remaining calls leave room for the prompt of each
  panel, which keeps facial expressions different between panels.

One addition: a panel can be marked as a "guest" panel. It reads the tokens of
the other panels but never contributes its own, so a character who appears only
in that panel does not leak into the others.
"""

import random

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import AttnProcessor2_0

# Denoising progress, shared by every patched attention processor.
STATE = {"step": 0, "warmup_steps": 0}

CSA_PROB_MID = 0.7    # probability of sharing while step < CSA_LATE_STEP
CSA_PROB_LATE = 0.9   # probability of sharing afterwards
CSA_LATE_STEP = 20    # breakpoint used by the official 50-step schedule


def _source_panels(i, n, guest_mask):
    """Indices of the panels whose tokens panel `i` may sample."""
    return [j for j in range(n)
            if j != i and not (guest_mask and guest_mask[j])]


def attach_step_counter(unet):
    """Count denoising steps with a forward hook on the UNet; returns the hook handle.

    The UNet runs exactly once per step, so this does not depend on the callback
    API of a particular diffusers version.
    """
    STATE["step"] = 0

    def _post_hook(module, inputs, output):
        STATE["step"] += 1

    return unet.register_forward_hook(_post_hook)


class ConsistentSelfAttnProcessor:
    """Drop-in self-attention processor that shares tokens between panels.

    Falls back to `AttnProcessor2_0` for cross-attention, during the warm-up, when
    the stochastic gate is closed, or when the batch is not a group of panels.
    """

    def __init__(self, num_panels, sampling_rate=0.5, guest_mask=None):
        self.num_panels = num_panels
        self.sampling_rate = sampling_rate
        self.guest_mask = guest_mask
        self._default = AttnProcessor2_0()

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None, *args, **kwargs):
        is_self = encoder_hidden_states is None
        b = hidden_states.shape[0]
        n = self.num_panels
        # The batch holds n panels, or 2n with classifier-free guidance.
        if is_self and b in (n, 2 * n) and STATE["step"] >= STATE["warmup_steps"]:
            p_apply = (CSA_PROB_MID if STATE["step"] < CSA_LATE_STEP
                       else CSA_PROB_LATE)
            if random.random() < p_apply:
                return self._consistent_forward(attn, hidden_states,
                                                attention_mask, temb)
        return self._default(attn, hidden_states, encoder_hidden_states,
                             attention_mask, temb, *args, **kwargs)

    def _consistent_forward(self, attn, hidden_states, attention_mask, temb):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            bsz, channel, h, w = hidden_states.shape
            hidden_states = hidden_states.view(bsz, channel, h * w).transpose(1, 2)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        b = hidden_states.shape[0]
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        # -> (batch, heads, tokens, head_dim)
        query = query.view(b, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(b, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(b, -1, attn.heads, head_dim).transpose(1, 2)

        # Algorithm 1 of the paper. Every panel keeps all of its own keys and
        # values; only the tokens of the other panels are subsampled. Sampling
        # from one common pool would drop tokens of the panel itself and erase
        # secondary characters.
        n = self.num_panels
        groups = b // n
        out = torch.empty_like(query)
        for g in range(groups):
            base = g * n
            for i in range(n):
                own_k, own_v = key[base + i], value[base + i]      # (heads, L, head_dim)
                others = [base + j
                          for j in _source_panels(i, n, self.guest_mask)]
                if others:
                    ok = torch.cat([key[j] for j in others], dim=1)
                    ov = torch.cat([value[j] for j in others], dim=1)
                    total = ok.shape[1]
                    m = max(1, int(round(self.sampling_rate * total)))
                    idx = torch.randperm(total, device=ok.device)[:m]
                    kk = torch.cat([own_k, ok[:, idx]], dim=1)
                    vv = torch.cat([own_v, ov[:, idx]], dim=1)
                else:
                    kk, vv = own_k, own_v
                out[base + i] = F.scaled_dot_product_attention(
                    query[base + i:base + i + 1], kk.unsqueeze(0), vv.unsqueeze(0),
                    dropout_p=0.0, is_causal=False,
                )[0]

        hidden_states = out.transpose(1, 2).reshape(b, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)  # linear
        hidden_states = attn.to_out[1](hidden_states)  # dropout

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(bsz, channel, h, w)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        hidden_states = hidden_states / attn.rescale_output_factor
        return hidden_states


def install_consistent_attention(unet, num_panels, sampling_rate, guest_mask=None):
    """Patch the self-attention layers (`attn1`) of `unet` in place.

    `guest_mask` is an optional list of booleans, one per panel; True marks a panel
    that reads tokens from the others but never contributes its own.
    """
    patched = {}
    for name in unet.attn_processors:
        if name.endswith("attn1.processor"):
            patched[name] = ConsistentSelfAttnProcessor(num_panels, sampling_rate,
                                                        guest_mask=guest_mask)
        else:
            patched[name] = AttnProcessor2_0()
    unet.set_attn_processor(patched)


def make_latents(pipe, n, size, device, seed):
    """Seeded starting noise for `n` panels, identical on every device."""
    cpu_gen = torch.Generator(device="cpu").manual_seed(seed)
    shape = (n, pipe.unet.config.in_channels, size // 8, size // 8)
    latents = torch.randn(shape, generator=cpu_gen, dtype=torch.float32)
    return latents.to(device=device, dtype=pipe.unet.dtype)
