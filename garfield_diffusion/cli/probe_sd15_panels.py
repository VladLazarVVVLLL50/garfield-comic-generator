"""Stable Diffusion 1.5: panel-by-panel generation compared with whole strips.

Splits strip captions into panel prompts, renders each panel at 512x512 (the native
size of SD 1.5) and places the panels side by side. With --compare-strip the same
caption is also rendered as one 1088x320 image. Objects are repeated when the model is
sampled far from its native size (ScaleCrafter, https://arxiv.org/abs/2310.07702), so
this test decided whether to continue with whole strips or with single panels.

Usage:
    # base model, without the adapter
    python -m garfield_diffusion.cli.probe_sd15_panels --lora-scale 0 --num-strips 4

    # Garfield LoRA, plus the whole-strip version
    python -m garfield_diffusion.cli.probe_sd15_panels --compare-strip
"""

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from diffusers import StableDiffusionPipeline


# Strip captions have the form "... Panel 1: a. Panel 2: b. Panel 3: c."
PANEL_SPLIT_RE = re.compile(r"Panel\s*[123]\s*:\s*", re.IGNORECASE)

# Used when the dataset is not available.
DEFAULT_PANELS = [
    "grfld comic strip. Garfield the fat orange tabby cat sprawled asleep on the kitchen table, speech bubble",
    "grfld comic strip. Jon Arbuckle in a green shirt standing in the doorway, looking annoyed, speech bubble",
    "grfld comic strip. Garfield the orange cat smirking beside an empty lasagna pan, speech bubble",
]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_panel_groups(data_cfg, n_strips, trigger, seed):
    """Split strip captions into panel prompts; returns [(strip caption, [panel prompt, ...])]."""
    meta = Path(data_cfg["root"]) / data_cfg["metadata"]
    col = data_cfg.get("prompt_column", "text")
    with open(meta, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rng = random.Random(seed)
    picked = rng.sample(rows, min(n_strips, len(rows)))

    groups = []
    for r in picked:
        full = r[col]
        body = re.sub(r"^\s*" + re.escape(trigger) + r"\.?\s*", "", full,
                      flags=re.IGNORECASE)
        panels = [p.strip(" .") for p in PANEL_SPLIT_RE.split(body) if p.strip(" .")]
        if not panels:
            panels = [body.strip(" .")]
        groups.append((full, [f"{trigger}. {p}." for p in panels]))
    return groups


def compose_strip(panels, gutter=10, bg=(255, 255, 255)):
    """Place the panels side by side, separated by a gutter."""
    h = max(p.height for p in panels)
    w = sum(p.width for p in panels) + gutter * (len(panels) + 1)
    canvas = Image.new("RGB", (w, h + 2 * gutter), bg)
    x = gutter
    for p in panels:
        canvas.paste(p, (x, gutter))
        x += p.width + gutter
    return canvas


def build_pipe(model_id, lora_dir, lora_scale, device, dtype):
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,  # it flags comic art by mistake
        requires_safety_checker=False,
    )
    using_lora = lora_scale > 0
    if using_lora:
        lora_file = Path(lora_dir) / "pytorch_lora_weights.safetensors"
        if not lora_file.exists():
            raise FileNotFoundError(
                f"LoRA weights not found at {lora_file}. Point --lora-dir at the "
                f"training output_dir, or pass --lora-scale 0 for the base-SD baseline."
            )
        pipe.load_lora_weights(str(lora_dir))
        print(f"Loaded LoRA from {lora_file} (scale={lora_scale})")
    else:
        # The adapter is not loaded at all: scale 0 does not fully disable a PEFT LoRA.
        print("Base SD 1.5, no LoRA loaded")
    return pipe.to(device), using_lora


def main():
    p = argparse.ArgumentParser(description="SD 1.5: single panels compared with whole strips")
    p.add_argument("--config", default="configs/sd15/strips_lora.yaml")
    p.add_argument("--lora-dir", default=None,
                   help="dir with pytorch_lora_weights.safetensors (default: train.output_dir)")
    p.add_argument("--lora-scale", type=float, default=1.0,
                   help="LoRA strength; 0 = base SD 1.5")
    p.add_argument("--panel-size", type=int, default=512, help="panel side in pixels (SD 1.5 native: 512)")
    p.add_argument("--num-strips", type=int, default=4,
                   help="number of strip captions to split into panels")
    p.add_argument("--prompt", action="append", default=None,
                   help="panel prompt; repeatable, grouped by --panels-per-strip")
    p.add_argument("--panels-per-strip", type=int, default=3)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--negative", default="", help="negative prompt")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp16", action="store_true", help="use fp16 (faster, may produce black images)")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--compare-strip", action="store_true",
                   help="also render the whole strip as one image")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    m, d, t = cfg["model"], cfg["data"], cfg["train"]
    trigger = "grfld comic strip"

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    strip_w, strip_h = d["resolution"]
    lora_dir = Path(args.lora_dir or t["output_dir"])
    tag = "base_sd" if args.lora_scale == 0 else f"lora_s{args.lora_scale}"
    out_dir = Path(args.out_dir or (lora_dir / "panel_validation" / tag))
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = torch.float16 if (args.fp16 and device.type == "cuda") else torch.float32
    pipe, using_lora = build_pipe(m["pretrained"], lora_dir, args.lora_scale, device, dtype)
    pipe.set_progress_bar_config(disable=False)
    xattn = {"scale": args.lora_scale} if using_lora else None

    if args.prompt:
        n = args.panels_per_strip
        groups = [(" / ".join(args.prompt[i:i + n]), args.prompt[i:i + n])
                  for i in range(0, len(args.prompt), n)]
    else:
        try:
            groups = load_panel_groups(d, args.num_strips, trigger, args.seed)
        except FileNotFoundError:
            print("metadata not found -> using built-in DEFAULT_PANELS")
            groups = [(" / ".join(DEFAULT_PANELS), DEFAULT_PANELS)]

    ps = args.panel_size
    print(f"\n{len(groups)} strip(s) -> panels @ {ps}x{ps}, {args.steps} steps, "
          f"guidance={args.guidance}, compare_strip={args.compare_strip}\n")

    for gi, (strip_caption, panel_prompts) in enumerate(groups):
        gen = torch.Generator(device=device).manual_seed((args.seed or 0) + gi)
        panels = []
        for pi, prompt in enumerate(panel_prompts):
            print(f"  strip {gi} panel {pi}: {prompt}")
            img = pipe(
                prompt=prompt,
                negative_prompt=args.negative or None,
                height=ps, width=ps,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                cross_attention_kwargs=xattn,
                generator=gen,
            ).images[0]
            img.save(out_dir / f"strip{gi:02d}_panel{pi}.png")
            panels.append(img)

        compose_strip(panels).save(out_dir / f"strip{gi:02d}_composed.png")

        if args.compare_strip:
            print(f"  strip {gi}: one-shot baseline @ {strip_w}x{strip_h}")
            gen = torch.Generator(device=device).manual_seed((args.seed or 0) + gi)
            strip = pipe(
                prompt=strip_caption,
                negative_prompt=args.negative or None,
                height=strip_h, width=strip_w,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                cross_attention_kwargs=xattn,
                generator=gen,
            ).images[0]
            strip.save(out_dir / f"strip{gi:02d}_oneshot_{strip_w}x{strip_h}.png")

    print(f"\nDone -> {out_dir}")


if __name__ == "__main__":
    main()
