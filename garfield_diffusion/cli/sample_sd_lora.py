"""Sample whole strips from Stable Diffusion 1.5 with the Garfield LoRA.

The image size is read from the training config: Stable Diffusion 1.5 repeats objects
when it is sampled at a size it was not trained on.

Usage:
    # captions from the training set
    python -m garfield_diffusion.cli.sample_sd_lora --config configs/sd15/strips_lora.yaml

    # own prompts
    python -m garfield_diffusion.cli.sample_sd_lora \
        --prompt "grfld comic strip. Panel 1: Garfield asleep on the table, speech bubble. ..."
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from diffusers import StableDiffusionPipeline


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


def load_prompts(data_cfg, n, seed):
    """Pick `n` captions from the training set."""
    column = data_cfg.get("prompt_column") or "text"
    meta_path = Path(data_cfg["root"]) / data_cfg["metadata"]
    with open(meta_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rng = random.Random(seed)
    picked = rng.sample(rows, min(n, len(rows)))
    return [r[column] for r in picked]


def stack_vertical(images, pad=8, bg=(255, 255, 255)):
    """Stack the strips in one tall image."""
    w = max(im.width for im in images)
    h = sum(im.height for im in images) + pad * (len(images) + 1)
    canvas = Image.new("RGB", (w + 2 * pad, h), bg)
    y = pad
    for im in images:
        canvas.paste(im, (pad, y))
        y += im.height + pad
    return canvas


def sample(args):
    cfg = yaml.safe_load(open(args.config))
    m, d, t = cfg["model"], cfg["data"], cfg["train"]

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    width, height = d["resolution"]
    lora_dir = Path(args.lora_dir or t["output_dir"])
    out_dir = Path(args.out_dir or (lora_dir / "samples"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # fp32 by default: the VAE of SD 1.5 can overflow in fp16 and produce black images.
    dtype = torch.float16 if (args.fp16 and device.type == "cuda") else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        m["pretrained"],
        torch_dtype=dtype,
        safety_checker=None,  # it flags comic art by mistake
        requires_safety_checker=False,
    )

    lora_file = lora_dir / "pytorch_lora_weights.safetensors"
    if not lora_file.exists():
        raise FileNotFoundError(
            f"LoRA weights not found at {lora_file}. "
            "Point --lora-dir at the training output_dir."
        )
    pipe.load_lora_weights(str(lora_dir))
    print(f"Loaded LoRA from {lora_file} (scale={args.lora_scale})")

    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=False)

    prompts = args.prompt if args.prompt else load_prompts(d, args.num, args.seed)
    print(f"Generating {len(prompts)} strip(s) at {width}x{height}, "
          f"{args.steps} steps, guidance={args.guidance}")
    for i, p in enumerate(prompts):
        print(f"  [{i}] {p}")

    generator = torch.Generator(device=device).manual_seed(args.seed or 0)

    images = []
    for i, prompt in enumerate(prompts):
        out = pipe(
            prompt=prompt,
            negative_prompt=args.negative or None,
            height=height,
            width=width,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            cross_attention_kwargs={"scale": args.lora_scale},
            generator=generator,
        )
        img = out.images[0]
        img.save(out_dir / f"sample_{i:02d}.png")
        images.append(img)

    grid = stack_vertical(images)
    grid_path = out_dir / "samples.png"
    grid.save(grid_path)
    print(f"\nSaved {len(images)} strips -> {grid_path}")


def main():
    p = argparse.ArgumentParser(description="Sample Garfield strips from the SD 1.5 LoRA")
    p.add_argument("--config", default="configs/sd15/strips_lora.yaml")
    p.add_argument("--lora-dir", default=None,
                   help="folder with pytorch_lora_weights.safetensors (default: train.output_dir)")
    p.add_argument("--out-dir", default=None, help="where to write samples (default: <lora-dir>/samples)")
    p.add_argument("--prompt", action="append", default=None,
                   help="prompt; repeatable (default: captions from the training set)")
    p.add_argument("--negative", default="", help="negative prompt")
    p.add_argument("--num", type=int, default=4, help="number of strips when no prompt is given")
    p.add_argument("--steps", type=int, default=30, help="denoising steps")
    p.add_argument("--guidance", type=float, default=7.5, help="classifier-free guidance scale")
    p.add_argument("--lora-scale", type=float, default=1.0,
                   help="LoRA strength")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp16", action="store_true", help="use fp16 (faster, may produce black images)")
    args = p.parse_args()
    sample(args)


if __name__ == "__main__":
    main()