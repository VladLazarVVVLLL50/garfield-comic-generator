"""Zero-shot baseline: how well does SDXL draw Garfield panels without training?

Generates single 1024x1024 panels from prompts that name the characters, then
composes them into strips. This baseline motivated the move from SD 1.5 to SDXL.

Usage:
    python -m garfield_diffusion.cli.probe_sdxl
    python -m garfield_diffusion.cli.probe_sdxl --prompt "comic panel, ..." --prompt "..."
"""

import argparse
from pathlib import Path

import torch

from garfield_diffusion.pipelines.sdxl import (
    DEFAULT_NEGATIVE,
    SDXL_BASE,
    compose_strip,
    get_device,
    load_pipe,
    set_seed,
)

# Each prompt describes one scene. Phrases such as "newspaper comic style" are
# avoided because they make SDXL draw monochrome pages with several panels.
DEFAULT_PROMPTS = [
    "full-color comic strip panel of Garfield, a fat lazy orange tabby cat, "
    "lying on a kitchen table next to an empty plate, vibrant flat colors, "
    "bold black ink outlines, cel shading, cartoon style",
    "full-color comic strip panel of Jon Arbuckle, a man with black hair in a "
    "green shirt, standing in a doorway looking annoyed, vibrant flat colors, "
    "bold black ink outlines, cel shading, cartoon style",
    "full-color comic strip panel of Garfield the fat orange tabby cat and Jon "
    "Arbuckle the man sitting together on a wooden fence outdoors, vibrant flat "
    "colors, bold black ink outlines, cel shading, cartoon style",
    "full-color comic strip panel of Garfield the orange tabby cat with a smug "
    "half-lidded expression, close up, vibrant flat colors, bold black ink "
    "outlines, cel shading, cartoon style",
    "full-color comic strip panel of Odie, a happy yellow dog with floppy brown "
    "ears and a long pink tongue, vibrant flat colors, bold black ink outlines, "
    "cel shading, cartoon style",
    "full-color comic strip panel of Garfield the orange cat and Odie the yellow "
    "dog sitting side by side indoors, vibrant flat colors, bold black ink "
    "outlines, cel shading, cartoon style",
]


def main():
    p = argparse.ArgumentParser(description="Base SDXL panels, no training")
    p.add_argument("--model", default=SDXL_BASE)
    p.add_argument("--prompt", action="append", default=None,
                   help="single-panel prompt; repeatable (default: a built-in set)")
    p.add_argument("--negative", default=DEFAULT_NEGATIVE)
    p.add_argument("--size", type=int, default=1024, help="panel side in pixels (SDXL native: 1024)")
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--panels-per-strip", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default="outputs/sdxl_probe")
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | model: {args.model}")

    pipe = load_pipe(args.model, device)
    pipe.set_progress_bar_config(disable=False)

    prompts = args.prompt or DEFAULT_PROMPTS
    n = args.panels_per_strip
    print(f"\n{len(prompts)} panel(s) @ {args.size}x{args.size}, {args.steps} steps, "
          f"guidance={args.guidance}\n")

    panels = []
    for i, prompt in enumerate(prompts):
        print(f"  panel {i}: {prompt}")
        gen = torch.Generator(device=device).manual_seed((args.seed or 0) + i)
        img = pipe(
            prompt=prompt,
            negative_prompt=args.negative or None,
            height=args.size, width=args.size,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            generator=gen,
        ).images[0]
        img.save(out_dir / f"panel_{i:02d}.png")
        panels.append(img)

    for s, start in enumerate(range(0, len(panels), n)):
        group = panels[start:start + n]
        if group:
            compose_strip(group).save(out_dir / f"strip_{s:02d}_composed.png")

    print(f"\nDone -> {out_dir}")


if __name__ == "__main__":
    main()
