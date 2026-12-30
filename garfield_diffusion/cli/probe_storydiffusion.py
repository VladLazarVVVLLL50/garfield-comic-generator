"""Consistent Self-Attention on base SDXL, without any training.

Renders the same three prompts twice from the same starting noise: once with each
panel generated independently and once as a single batch with Consistent
Self-Attention (see `garfield_diffusion.models.consistent_attention`). Comparing
`strip_baseline.png` with `strip_consistent.png` shows the effect in isolation.

Usage:
    python -m garfield_diffusion.cli.probe_storydiffusion
    python -m garfield_diffusion.cli.probe_storydiffusion --solo --warmup-steps 0
    python -m garfield_diffusion.cli.probe_storydiffusion --shared "..." --panel "..." --panel "..."
"""

import argparse
from pathlib import Path

from garfield_diffusion.models.consistent_attention import (
    STATE,
    attach_step_counter,
    install_consistent_attention,
    make_latents,
)
from garfield_diffusion.pipelines.sdxl import (
    DEFAULT_NEGATIVE,
    SDXL_BASE,
    compose_strip,
    get_device,
    load_pipe,
    set_seed,
)

# "comic strip" is left out on purpose: SDXL answers it with several sub-panels.
STYLE = "vibrant flat colors, bold black ink outlines, cel shading, cartoon style"

# Reject multi-panel layouts and drawn text; dialogue is added afterwards in code.
PANEL_NEGATIVE = (
    DEFAULT_NEGATIVE
    + ", comic strip, multiple panels, panel grid, panel borders, gutters, "
      "split image, diptych, triptych, storyboard, speech bubble, text bubble"
)

# The character description is repeated in every panel; only the scene changes.
DEFAULT_SHARED = (
    "Garfield a fat lazy orange tabby cat with black stripes and a smug "
    "half-lidded face, and Jon Arbuckle a man with black hair in a green shirt"
)
DEFAULT_SCENES = [
    "standing in the kitchen, Jon proudly holding a big plate of lasagna",
    "Garfield lunging to snatch the whole plate of lasagna, Jon startled",
    "Garfield lying back stuffed beside an empty plate looking smug, Jon annoyed",
]

# Preset for --solo: a single character in three scenes.
SOLO_SHARED = (
    "Garfield, a fat lazy orange tabby cat with black stripes, a white muzzle "
    "and belly, and a smug half-lidded face"
)
SOLO_SCENES = [
    "lying sprawled asleep on a kitchen table",
    "sitting up wide-eyed staring hungrily at a plate of lasagna",
    "lying on his back with a round full belly looking satisfied",
]


def main():
    p = argparse.ArgumentParser(description="Consistent Self-Attention on base SDXL")
    p.add_argument("--model", default=SDXL_BASE)
    p.add_argument("--shared", default=None,
                   help="character description repeated in every panel")
    p.add_argument("--panel", action="append", default=None,
                   help="scene of one panel; repeatable (default: a built-in strip)")
    p.add_argument("--solo", action="store_true",
                   help="single-character preset (Garfield only)")
    p.add_argument("--negative", default=PANEL_NEGATIVE)
    p.add_argument("--size", type=int, default=1024, help="panel side in pixels (SDXL native: 1024)")
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--sampling-rate", type=float, default=0.5,
                   help="fraction of the other panels' tokens each panel attends to")
    p.add_argument("--warmup-steps", type=int, default=5,
                   help="denoising steps with standard attention before sharing starts")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="outputs/storydiffusion_probe")
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shared = args.shared or (SOLO_SHARED if args.solo else DEFAULT_SHARED)
    scenes = args.panel or (SOLO_SCENES if args.solo else DEFAULT_SCENES)
    prompts = [f"a single full-frame comic-book panel showing {shared}, "
               f"{scene}, one scene, {STYLE}" for scene in scenes]
    n = len(prompts)
    print(f"Device: {device} | model: {args.model}")
    print(f"{n} panels @ {args.size}^2, steps={args.steps}, guidance={args.guidance}, "
          f"sampling_rate={args.sampling_rate}\n")
    for i, pr in enumerate(prompts):
        print(f"  panel {i}: {pr}")

    pipe = load_pipe(args.model, device)
    pipe.set_progress_bar_config(disable=False)
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    latents = make_latents(pipe, n, args.size, device, args.seed)

    common = dict(
        negative_prompt=args.negative or None,
        height=args.size, width=args.size,
        num_inference_steps=args.steps, guidance_scale=args.guidance,
    )

    # Baseline: every panel on its own, with standard attention.
    print("\n[A] baseline: panels generated independently")
    base_panels = []
    for i, pr in enumerate(prompts):
        img = pipe(prompt=pr, latents=latents[i:i + 1], **common).images[0]
        img.save(out_dir / f"baseline_panel_{i:02d}.png")
        base_panels.append(img)
    compose_strip(base_panels).save(out_dir / "strip_baseline.png")

    # Consistent: all panels in one batch, same starting noise.
    STATE["warmup_steps"] = args.warmup_steps
    print(f"\n[B] consistent: one batch + Consistent Self-Attention "
          f"(active from step {STATE['warmup_steps']}/{args.steps}, sampling_rate={args.sampling_rate})")
    install_consistent_attention(pipe.unet, num_panels=n, sampling_rate=args.sampling_rate)
    step_handle = attach_step_counter(pipe.unet)
    try:
        cons_imgs = pipe(prompt=prompts, latents=latents, **common).images
    finally:
        step_handle.remove()
    for i, img in enumerate(cons_imgs):
        img.save(out_dir / f"consistent_panel_{i:02d}.png")
    compose_strip(list(cons_imgs)).save(out_dir / "strip_consistent.png")

    print(f"\nDone -> {out_dir}")


if __name__ == "__main__":
    main()
