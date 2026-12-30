"""Sample single panels from SDXL with a Garfield LoRA adapter.

The output resolution is read from the training config. The prompts used are saved
next to the images in `prompts.json`.

Usage:
    # built-in prompts
    python -m garfield_diffusion.cli.sample_sdxl_lora --config configs/sdxl/lora_v3.yaml

    # fixed prompt set used to compare checkpoints
    python -m garfield_diffusion.cli.sample_sdxl_lora --prompt-file configs/prompts/cast_battery.txt

    # captions from the training set
    python -m garfield_diffusion.cli.sample_sdxl_lora --from-dataset 6

    # base SDXL, without the adapter
    python -m garfield_diffusion.cli.sample_sdxl_lora --no-lora
"""

import argparse
import json
import random
import re
from pathlib import Path

import torch
import yaml

from garfield_diffusion.pipelines.sdxl import (
    DEFAULT_NEGATIVE,
    compose_strip,
    get_device,
    load_pipe,
    set_seed,
)

TRIGGER = "grfld"
# Training captions of panels with dialogue end in ", speech bubble". Leaving the tag
# out is the reliable way to avoid bubbles. Adding it to the negative prompt also
# pushes the model away from most multi-character scenes and damages composition.
BUBBLE_TAG = "speech bubble"


def strip_bubble_tag(text):
    """Remove a trailing ", speech bubble" tag."""
    return re.sub(r",?\s*speech bubble\s*$", "", text, flags=re.IGNORECASE).rstrip().rstrip(",")


# Same scenes as in probe_sdxl.py, written in the training caption style.
DEFAULT_PROMPTS = [
    "grfld, Garfield the fat orange tabby cat is lying on the kitchen table next to an empty plate",
    "grfld, Jon is standing in the doorway looking annoyed",
    "grfld, Garfield and Jon are sitting together on a wooden fence outdoors",
    "grfld, Garfield has a smug half-lidded expression, close up",
    "grfld, Odie the yellow dog is panting happily with his tongue out",
    "grfld, Garfield and Odie are sitting side by side on the living room floor",
]


def load_dataset_rows(data_cfg, n, seed):
    """Pick `n` training rows (caption and dialogue); the same seed gives the same rows."""
    column = data_cfg.get("prompt_column", "text")
    with open(Path(data_cfg["root"]) / data_cfg["metadata"], encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    picked = random.Random(seed).sample(rows, min(n, len(rows)))
    return [{"prompt": r[column], "dialogue": r.get("dialogue")} for r in picked]


def sample(args):
    cfg = yaml.safe_load(open(args.config))
    m, d, t = cfg["model"], cfg["data"], cfg["train"]
    res = int(args.size or d["resolution"])

    set_seed(args.seed)
    device = get_device()
    tag = "base, no LoRA" if args.no_lora else "+ LoRA"
    print(f"Device: {device} | SDXL {tag} @ {res}^2")

    pipe = load_pipe(m["pretrained"], device)
    if not args.no_lora:
        lora_dir = Path(args.lora_dir or t["output_dir"])
        if not (lora_dir / "pytorch_lora_weights.safetensors").exists():
            raise FileNotFoundError(
                f"No pytorch_lora_weights.safetensors in {lora_dir}. Point --lora-dir at "
                "a folder written by train_sdxl_lora, or pass --no-lora for base SDXL."
            )
        pipe.load_lora_weights(str(lora_dir))
        print(f"Loaded Garfield LoRA from {lora_dir}")
    pipe.set_progress_bar_config(disable=False)

    if args.prompt:
        items = [{"prompt": p, "dialogue": None} for p in args.prompt]
    elif args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f]
        items = [{"prompt": ln, "dialogue": None}
                 for ln in lines if ln and not ln.startswith("#")]
    elif args.from_dataset:
        items = load_dataset_rows(d, args.from_dataset, args.seed)
    else:
        items = [{"prompt": p, "dialogue": None} for p in DEFAULT_PROMPTS]

    negative = args.negative or ""
    strip = args.no_bubble or args.negate_bubble or args.with_dialogue
    if args.negate_bubble:
        negative = f"{negative}, {BUBBLE_TAG}".strip(", ") if negative else BUBBLE_TAG
    if args.with_dialogue:
        negative = re.sub(r",?\s*\btext\b", "", negative, flags=re.IGNORECASE).strip().strip(",")

    def build(item):
        text = item["prompt"]
        if strip:
            text = strip_bubble_tag(text)
        if args.with_dialogue and item["dialogue"]:
            line = item["dialogue"]
            if isinstance(line, list):
                line = " / ".join(str(x) for x in line if x)
            if line:
                text = f'{text}, a speech bubble that reads "{line}"'
        return text

    prompts = [build(it) for it in items]

    out_dir = Path(args.out_dir or (Path(t["output_dir"]) / "samples"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{len(prompts)} panel(s) @ {res}^2, {args.steps} steps, guidance={args.guidance}")
    print(f"negative: {negative!r}\n")

    # The adapter scale is only passed when it differs from 1; --no-lora skips the adapter.
    xattn = None if (args.no_lora or args.lora_scale == 1.0) else {"scale": args.lora_scale}

    panels, records = [], []
    for i, prompt in enumerate(prompts):
        print(f"  panel {i}: {prompt}")
        gen = torch.Generator(device=device).manual_seed((args.seed or 0) + i)
        img = pipe(
            prompt=prompt,
            negative_prompt=negative or None,
            height=res, width=res,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            cross_attention_kwargs=xattn,
            generator=gen,
        ).images[0]
        fname = f"panel_{i:02d}.png"
        img.save(out_dir / fname)
        panels.append(img)
        records.append({"file": fname, "prompt": prompt})

    # Read by scripts/figures/show_samples.py to caption each panel with its prompt.
    with open(out_dir / "prompts.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    n = args.panels_per_strip
    for s, start in enumerate(range(0, len(panels), n)):
        group = panels[start:start + n]
        if group:
            compose_strip(group).save(out_dir / f"strip_{s:02d}_composed.png")

    print(f"\nDone -> {out_dir}")


def main():
    p = argparse.ArgumentParser(description="Sample panels from the Garfield SDXL LoRA")
    p.add_argument("--config", default="configs/sdxl/lora_v3.yaml")
    p.add_argument("--lora-dir", default=None,
                   help="dir with pytorch_lora_weights.safetensors (default: train.output_dir)")
    p.add_argument("--out-dir", default=None, help="where to write samples (default: <output_dir>/samples)")
    p.add_argument("--prompt", action="append", default=None,
                   help="prompt; repeatable. Start it with the trigger word `grfld,`")
    p.add_argument("--prompt-file", default=None,
                   help="file with one prompt per line; blank lines and # comments are skipped")
    p.add_argument("--from-dataset", type=int, default=0, metavar="N",
                   help="use N captions from the training set")
    p.add_argument("--no-lora", action="store_true",
                   help="base SDXL, without the adapter")
    p.add_argument("--no-bubble", action="store_true",
                   help="remove the ', speech bubble' tag from the prompts")
    p.add_argument("--negate-bubble", action="store_true",
                   help="also add 'speech bubble' to the negative prompt; may damage composition")
    p.add_argument("--with-dialogue", action="store_true",
                   help="with --from-dataset: ask the model to draw the dialogue text")
    p.add_argument("--negative", default=DEFAULT_NEGATIVE)
    p.add_argument("--size", type=int, default=None,
                   help="panel side (default: training resolution from the config)")
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--lora-scale", type=float, default=1.0,
                   help="adapter strength; use --no-lora for the baseline")
    p.add_argument("--panels-per-strip", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    sample(p.parse_args())


if __name__ == "__main__":
    main()