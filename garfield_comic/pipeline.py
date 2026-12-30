#!/usr/bin/env python3
"""Rendering pipeline of the app, independent of the user interface.

    idea -> schema.make_schema        three-panel script (Qwen2.5)
         -> render_consistent         panels (SDXL + LoRA + Consistent Self-Attention)
         -> bubbles.inject_panel      speech and thought bubbles (CLIPSeg + Pillow)
         -> finished strip

Call `configure` once, then `render`. Models are loaded on the first call and reused.
"""
from __future__ import annotations

_STATE: dict = {}


def configure(config: str, lora_dir: str, font: str | None = None) -> None:
    """Set the config, adapter and font; nothing is loaded yet."""
    _STATE.update(config=config, lora_dir=lora_dir, font=font)


def load_pipeline() -> None:
    """Load SDXL and the Garfield adapter on the first call."""
    if "pipe" in _STATE:
        return
    import yaml
    from garfield_diffusion.pipelines.sdxl import get_device, load_pipe
    cfg = yaml.safe_load(open(_STATE["config"]))
    device = get_device()
    pipe = load_pipe(cfg["model"]["pretrained"], device)
    pipe.load_lora_weights(_STATE["lora_dir"])
    pipe.set_progress_bar_config(disable=True)
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    _STATE.update(pipe=pipe, device=device, res=int(cfg["data"]["resolution"]),
                  default_procs=dict(pipe.unet.attn_processors))
    print(f"SDXL+LoRA loaded on {device} from {_STATE['lora_dir']}")


def render(idea, seed, steps, guidance, sampling_rate, use_clipseg):
    """Generate a strip from an idea. Returns (strip image, schema)."""
    from garfield_comic import schema as cs

    schema = cs.make_schema(idea, seed=int(seed))
    strip = render_from_schema(schema, seed, steps, guidance, sampling_rate, use_clipseg)
    return strip, schema


def render_from_schema(schema, seed, steps, guidance, sampling_rate, use_clipseg):
    """Render an existing schema, for example one edited by the user in the app."""
    from garfield_comic import bubbles as ib
    from garfield_diffusion.cli.sample_strip import render_consistent
    from garfield_diffusion.models.consistent_attention import make_latents
    from garfield_diffusion.pipelines.sdxl import DEFAULT_NEGATIVE

    meta = schema["panels"]
    prompts = [p["prompt"] for p in meta]
    guests = [False] * len(prompts)

    load_pipeline()
    pipe, device, res = _STATE["pipe"], _STATE["device"], _STATE["res"]
    latents = make_latents(pipe, len(prompts), res, device, int(seed))
    latents = latents[:1].repeat(len(prompts), 1, 1, 1)  # same framing in every panel
    common = dict(negative_prompt=DEFAULT_NEGATIVE, height=res, width=res,
                  num_inference_steps=int(steps), guidance_scale=float(guidance))
    panels = render_consistent(pipe, prompts, guests, latents, common,
                               sampling_rate=float(sampling_rate), warmup_steps=5,
                               default_procs=_STATE["default_procs"])

    font = ib.load_font(_STATE["font"], size=max(18, int(0.045 * res)))
    bubbled = [ib.inject_panel(img, p.get("dialogue", []), font, use_clipseg)
               for img, p in zip(panels, meta)]
    return ib.compose_strip(bubbled)
