"""Render three-panel strips with the Garfield LoRA and Consistent Self-Attention.

Prompts follow the caption format used for training:
    grfld, <Name>, <description>, with <eyes> eyes and <mouth>; ...; <scene>
Character descriptions are identical in every panel of a strip; only expressions
and scenes change.

For each strip the script saves two versions made from the same starting noise:
    <name>_strip_baseline.png     panels generated independently
    <name>_strip_consistent.png   panels generated in one batch with shared attention

Usage:
    python -m garfield_diffusion.cli.sample_strip \
        --config configs/sdxl/lora_v3.yaml \
        --lora-dir outputs/garfield_sdxl_lora_v3/epoch_5 \
        --strips configs/prompts/strips_v3.yaml

    --strip fence          render one strip from the file
    --schema comic.json    render a strip written by garfield_comic.schema
"""

import argparse
import json
from pathlib import Path

import yaml

from garfield_diffusion.data.caption_builder import TRIGGER, phrase_expression
from garfield_diffusion.models.consistent_attention import (
    STATE,
    attach_step_counter,
    install_consistent_attention,
    make_latents,
)
from garfield_diffusion.pipelines.sdxl import (
    DEFAULT_NEGATIVE,
    compose_strip,
    get_device,
    load_pipe,
    set_seed,
)


def build_prompt(cast, panel):
    """Assemble the prompt of one panel in the training caption format.

    Only characters present in this panel get a clause. Expressions from the closed
    menu are phrased as in training; any other text falls back to "looks <text>".
    """
    clauses = [f"{name}, {cast[name]}, {phrase_expression(expr)}"
               for name, expr in panel["chars"].items()]
    return f"{TRIGGER}, {'; '.join(clauses)}; {panel['scene']}"


def load_jobs(args):
    """Return a list of (name, prompts, guest flags), one entry per strip.

    Strips come either from a YAML file of hand-written strips or, with --schema,
    from a JSON file produced by `garfield_comic.schema`, whose panels already
    contain complete prompts.
    """
    if args.schema:
        schema = json.load(open(args.schema, encoding="utf-8"))
        panels = schema["panels"]
        prompts = [p["prompt"] for p in panels]
        guests = [bool(p.get("guest")) for p in panels]
        return [(Path(args.schema).stem, prompts, guests)]
    strips = yaml.safe_load(open(args.strips))
    if args.strip:
        strips = [s for s in strips if s["name"] == args.strip]
        if not strips:
            raise SystemExit(f"no strip named {args.strip!r} in {args.strips}")
    return [(s["name"],
             [build_prompt(s["cast"], panel) for panel in s["panels"]],
             [bool(panel.get("guest")) for panel in s["panels"]])
            for s in strips]


def render_consistent(pipe, prompts, guests, latents, common, *,
                      sampling_rate, warmup_steps, default_procs=None):
    """Render all panels in one batch with Consistent Self-Attention.

    If `default_procs` is given, the original attention processors of the UNet are
    restored afterwards, so the pipeline can be reused for the next strip.
    """
    STATE["warmup_steps"] = warmup_steps
    install_consistent_attention(pipe.unet, num_panels=len(prompts),
                                 sampling_rate=sampling_rate,
                                 guest_mask=guests if any(guests) else None)
    handle = attach_step_counter(pipe.unet)
    try:
        imgs = pipe(prompt=prompts, latents=latents, **common).images
    finally:
        handle.remove()
        if default_procs is not None:
            pipe.unet.set_attn_processor(dict(default_procs))
    return list(imgs)


def main():
    p = argparse.ArgumentParser(description="Three-panel strips: SDXL LoRA + Consistent Self-Attention")
    p.add_argument("--config", default="configs/sdxl/lora_v3.yaml")
    p.add_argument("--lora-dir", default="outputs/garfield_sdxl_lora_v3/epoch_5")
    p.add_argument("--strips", default="configs/prompts/strips_v3.yaml")
    p.add_argument("--strip", default=None, help="render only the strip with this name")
    p.add_argument("--schema", default=None,
                   help="JSON file written by garfield_comic.schema; replaces --strips")
    p.add_argument("--out-dir", default="outputs/strips")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sampling-rate", type=float, default=0.5)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--no-baseline", action="store_true",
                   help="do not render the independent panels")
    p.add_argument("--vary-noise", action="store_true",
                   help="different starting noise per panel (default: shared, "
                        "which keeps background and framing fixed)")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    res = int(cfg["data"]["resolution"])
    jobs = load_jobs(args)

    set_seed(args.seed)
    device = get_device()
    pipe = load_pipe(cfg["model"]["pretrained"], device)
    pipe.load_lora_weights(args.lora_dir)
    pipe.set_progress_bar_config(disable=False)
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    default_procs = dict(pipe.unet.attn_processors)
    print(f"Device: {device} | LoRA: {args.lora_dir} | {len(jobs)} strip(s) "
          f"@ {res}^2, {args.steps} steps, CSA rate {args.sampling_rate}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    common = dict(negative_prompt=DEFAULT_NEGATIVE, height=res, width=res,
                  num_inference_steps=args.steps, guidance_scale=args.guidance)

    for name, prompts, guests in jobs:
        n = len(prompts)
        latents = make_latents(pipe, n, res, device, args.seed)
        if not args.vary_noise:
            # One shared starting latent keeps the background and framing fixed across panels.
            latents = latents[:1].repeat(n, 1, 1, 1)
        print(f"\n=== {name} ({n} panels) ===")
        for i, pr in enumerate(prompts):
            tag = "  [guest]" if guests[i] else ""
            print(f"  panel {i}: {pr}{tag}")

        if not args.no_baseline:
            pipe.unet.set_attn_processor(dict(default_procs))
            panels = []
            for i, pr in enumerate(prompts):
                img = pipe(prompt=pr, latents=latents[i:i + 1], **common).images[0]
                img.save(out / f"{name}_baseline_p{i}.png")
                panels.append(img)
            compose_strip(panels).save(out / f"{name}_strip_baseline.png")

        imgs = render_consistent(pipe, prompts, guests, latents, common,
                                 sampling_rate=args.sampling_rate,
                                 warmup_steps=args.warmup_steps, default_procs=default_procs)
        for i, img in enumerate(imgs):
            img.save(out / f"{name}_consistent_p{i}.png")
        compose_strip(list(imgs)).save(out / f"{name}_strip_consistent.png")
        records += [{"file": f"{name}_consistent_p{i}.png", "prompt": pr}
                    for i, pr in enumerate(prompts)]

    with open(out / "prompts.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"\nDone -> {out}")


if __name__ == "__main__":
    main()
