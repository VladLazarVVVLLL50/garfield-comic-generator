"""Bounded Attention for SDXL.

Training-free control for scenes with several characters, after "Be Yourself:
Bounded Attention for Multi-Subject Text-to-Image Generation" (Dahary et al.,
ECCV 2024, https://arxiv.org/abs/2403.16990). Each character is assigned a box,
and attention between different characters is limited:

1. Bounded denoising (every step). In cross-attention, the tokens that describe a
   character are visible only from pixels inside its box. In self-attention, the
   pixels of one character cannot attend to the pixels of another.
2. Bounded guidance (first ~30% of the steps). Gradient descent on the latent
   concentrates the attention of each character inside its box.
3. Mask refinement (every few steps afterwards). Self-attention maps are clustered
   with k-means, turning the boxes into character silhouettes.

Differences from the official code (https://github.com/omer11a/bounded-attention, MIT):

* written for current diffusers, where PEFT LoRA layers wrap the linear layers, so
  the attention processors can be replaced without losing the adapter;
* by default all attention layers are masked, not only the subset used in the paper;
* a character is described by a whole caption clause instead of a single noun.

Attention probabilities are needed for the loss, so attention is computed manually.
This makes sampling roughly 2-3 times slower.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

NEG_INF = -1e4          # finite, so a fully masked row does not produce NaN
LOSS_EARLY_STOP = 0.2   # stop guidance once the characters are inside their boxes


def boxes_to_masks(boxes, side, device):
    """Rasterize normalized (x0, y0, x1, y1) boxes onto a side x side grid.

    Returns a boolean tensor [subjects, side * side]; every box keeps at least one cell.
    """
    masks = torch.zeros(len(boxes), side, side, dtype=torch.bool, device=device)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        c0, r0 = int(x0 * side), int(y0 * side)
        c1, r1 = max(c0 + 1, math.ceil(x1 * side)), max(r0 + 1, math.ceil(y1 * side))
        masks[i, r0:r1, c0:c1] = True
    return masks.flatten(1)


class BoundedAttnProcessor:
    """Attention processor that applies the masks of the controller and records probabilities."""

    def __init__(self, controller, name, is_record_layer, is_bound_layer=True):
        self.controller = controller
        self.name = name
        self.is_record_layer = is_record_layer
        self.is_bound_layer = is_bound_layer

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None, **kwargs):
        ctrl = self.controller
        is_cross = encoder_hidden_states is not None
        ctx = encoder_hidden_states if is_cross else hidden_states
        b, q_len, _ = hidden_states.shape

        q, k, v = attn.to_q(hidden_states), attn.to_k(ctx), attn.to_v(ctx)
        h = attn.heads

        def heads(t):
            return t.reshape(b, -1, h, t.shape[-1] // h).transpose(1, 2)

        q, k, v = heads(q), heads(k), heads(v)
        scores = q @ k.transpose(-1, -2) * attn.scale          # [b, h, q, k]
        if self.is_bound_layer:
            bound = ctrl.bound_mask(is_cross, b, q_len, k.shape[2],
                                    scores.dtype, scores.device)
            if bound is not None:
                scores = scores + bound                        # [b, 1, q, k]
        probs = scores.softmax(dim=-1)
        if ctrl.recording and self.is_record_layer:
            ctrl.record(is_cross, q_len, probs)

        out = (probs @ v).transpose(1, 2).reshape(b, q_len, -1)
        return attn.to_out[1](attn.to_out[0](out))


class BoundedAttentionController:
    """Holds the subject masks, applies them, and computes the guidance loss.

    `layout` tells the processors what the batch contains:
        "cond"  only the conditional sample (guidance steps)
        "cfg"   [unconditional, conditional] (denoising steps); token masks apply only
                to the conditional half
    """

    def __init__(self, unet, latent_side, token_spans, boxes, eot_index,
                 bound_cross=True, bound_self=True, generator=None,
                 bound_prefixes=None):
        self.unet = unet
        self.latent_side = latent_side          # 96 for 768-pixel images
        self.token_spans = token_spans          # token indices of each subject
        self.eot_index = eot_index
        self.n = len(token_spans)
        self.alpha = float(self.n)              # paper: number of subjects
        self.bound_cross, self.bound_self = bound_cross, bound_self
        # None masks every attention layer; otherwise only layers with these prefixes.
        self.bound_prefixes = bound_prefixes
        self.generator = generator
        device = next(unet.parameters()).device
        # Masks are stored at latent resolution and max-pooled for smaller attention maps.
        self.subject_masks = boxes_to_masks(boxes, latent_side, device)
        # Original boxes: refinement may sharpen a mask only inside its (dilated) box.
        self.box_masks = self.subject_masks.clone()
        self.layout = "cfg"
        self.recording = False
        self._res_masks, self._bound_cache = {}, {}
        self._cross_records, self._self_records = [], []
        self._saved_processors = None

    def install(self):
        """Replace all attention processors.

        Maps are recorded from the middle block and the first up block, as in the paper.
        """
        self._saved_processors = dict(self.unet.attn_processors)
        procs = {}
        for name in self.unet.attn_processors:
            record = name.startswith("mid_block") or name.startswith("up_blocks.0")
            bound = (self.bound_prefixes is None
                     or any(name.startswith(p) for p in self.bound_prefixes))
            procs[name] = BoundedAttnProcessor(self, name, record, bound)
        self.unet.set_attn_processor(procs)

    def remove(self):
        if self._saved_processors is not None:
            self.unet.set_attn_processor(self._saved_processors)
            self._saved_processors = None

    def masks_at(self, side):
        """Subject masks [subjects, side * side] at one attention resolution."""
        if side not in self._res_masks:
            m = self.subject_masks.float().reshape(self.n, self.latent_side,
                                                   self.latent_side)
            m = F.adaptive_max_pool2d(m, side)
            self._res_masks[side] = (m > 0.5).flatten(1)
        return self._res_masks[side]

    def _invalidate(self):
        self._res_masks.clear()
        self._bound_cache.clear()

    def bound_mask(self, is_cross, batch, q_len, k_len, dtype, device):
        if is_cross and not self.bound_cross:
            return None
        if not is_cross and not self.bound_self:
            return None
        side = math.isqrt(q_len)
        if side * side != q_len:                 # not a square feature map
            return None
        key = (is_cross, q_len, k_len, dtype)
        if key not in self._bound_cache:
            m = self.masks_at(side)                                  # [n, q]
            add = torch.zeros(q_len, k_len, dtype=dtype, device=device)
            if is_cross:
                # The first end-of-text token leaks global content, so it is confined to all boxes.
                for i, span in enumerate(self.token_spans):
                    cols = torch.tensor([c for c in span if c < k_len],
                                        device=device)
                    rows = (~m[i]).nonzero(as_tuple=True)[0]
                    add[rows[:, None], cols] = NEG_INF
                union = m.any(0)
                if self.eot_index < k_len:
                    add[~union, self.eot_index] = NEG_INF
            else:
                mf = m.float()
                share = (mf.T @ mf) > 0                              # [q, q]
                subj = m.any(0)
                blocked = subj[:, None] & subj[None, :] & ~share
                add[blocked] = NEG_INF
            self._bound_cache[key] = add
        add = self._bound_cache[key]
        if self.layout == "cond":
            return add[None, None]
        if is_cross:
            zero = torch.zeros_like(add)
            return torch.stack([zero, add])[:, None]
        return add[None, None].expand(batch, 1, q_len, k_len)

    def clear_records(self):
        self._cross_records, self._self_records = [], []

    def record(self, is_cross, q_len, probs):
        # Conditional half only, averaged over the attention heads.
        p = probs[-1].mean(0)
        (self._cross_records if is_cross else self._self_records).append(p)

    def guidance_loss(self, cross_scale=1.0, self_scale=1.0):
        """Loss of the paper, 1 - inside / (inside + alpha * outside), averaged over layers and subjects."""
        total, terms = 0.0, 0
        for recs, cols_of, scale in (
            (self._cross_records, lambda i, _: self.token_spans[i], cross_scale),
            (self._self_records, lambda i, side: None, self_scale),
        ):
            for p in recs:                                  # [q, k]
                side = math.isqrt(p.shape[0])
                m = self.masks_at(side)
                for i in range(self.n):
                    row = m[i]
                    if cols_of(i, side) is not None:
                        cols = torch.tensor(cols_of(i, side), device=p.device)
                        sel = p.float()[:, cols]
                    else:
                        sel = p.float()[:, row]
                    a_in = sel[row].sum()
                    a_out = sel[~row].sum()
                    total = total + (1 - a_in / (a_in + self.alpha * a_out + 1e-8)) * scale
                    terms += 1
        return total / max(terms, 1)

    @torch.no_grad()
    def refine_masks(self, clusters_per_subject=3, majority=0.5,
                     dilate_frac=0.08):
        """Replace the boxes with silhouettes found by clustering self-attention maps.

        The Intersection-over-Minimum rule of the paper can assign a large background
        cluster to a character whose box it only touches. Two rules avoid this: a cluster
        joins a character only if most of the cluster lies inside its current mask, and
        the new mask is clipped to the original box, slightly dilated. A character with no
        matching cluster keeps its previous mask.
        """
        if not self._self_records:
            return
        sides = {math.isqrt(p.shape[0]) for p in self._self_records}
        side = min(sides)
        feats = torch.stack([p.float() for p in self._self_records
                             if math.isqrt(p.shape[0]) == side]).mean(0)
        n_pix, k = feats.shape[0], clusters_per_subject * self.n
        idx = torch.randperm(n_pix, generator=self.generator,
                             device=feats.device)[:k]
        centers = feats[idx]
        for _ in range(15):
            labels = torch.cdist(feats, centers).argmin(1)
            for c in range(k):
                pts = feats[labels == c]
                if len(pts):
                    centers[c] = pts.mean(0)
        old = self.masks_at(side)
        new = torch.zeros_like(old)
        for c in range(k):
            cm = labels == c
            if not cm.any():
                continue
            frac = torch.stack([(cm & old[i]).sum() / cm.sum()
                                for i in range(self.n)])
            best = int(frac.argmax())
            if frac[best] >= majority:
                new[best] |= cm
        up = (F.interpolate(new.float().reshape(self.n, 1, side, side),
                            size=self.latent_side, mode="nearest") > 0.5
              ).reshape(self.n, -1)
        pad = max(1, int(dilate_frac * self.latent_side))
        boxes = self.box_masks.float().reshape(self.n, 1, self.latent_side,
                                               self.latent_side)
        dilated = (F.max_pool2d(boxes, 2 * pad + 1, stride=1, padding=pad)
                   > 0.5).reshape(self.n, -1)
        up &= dilated
        for i in range(self.n):
            if not up[i].any():
                up[i] = self.subject_masks[i]
        self.subject_masks = up
        self._invalidate()

    def masks_overlay(self):
        """Boolean masks [subjects, side, side], used to draw the mask overlay."""
        s = self.latent_side
        return self.subject_masks.reshape(self.n, s, s).cpu()
