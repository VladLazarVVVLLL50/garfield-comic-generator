"""Sample multi-character scenes with the Garfield LoRA and Bounded Attention.

For each scene the script renders the plain LoRA result and the bounded result from
the same seed, and saves a side-by-side image together with the final masks.

Scenes are described in configs/prompts/bounded_scenes.yaml by a prompt and, for
each character, a clause and a box. The clause must appear word for word in the
prompt, because its token positions are looked up there.

Bounded guidance needs gradient steps on the latent between UNet calls, so the
script uses its own denoising loop instead of the diffusers pipeline call.

Usage:
    python -m garfield_diffusion.cli.sample_bounded \
        --config configs/sdxl/lora_v2.yaml \
        --lora-dir outputs/garfield_sdxl_lora_v2/epoch_4

    --no-guidance     masks only, no latent optimization
    --no-refine       keep the rectangular boxes
    --scene NAME      render a single scene
"""

import argparse
import json
from pathlib import Path

import torch
import yaml
from PIL import Image

from garfield_diffusion.models.bounded_attention import (
    LOSS_EARLY_STOP,
    BoundedAttentionController,
)
from garfield_diffusion.pipelines.sdxl import (
    DEFAULT_NEGATIVE,
    get_device,
    load_pipe,
    set_seed,
)

GUIDANCE_FRAC = 0.3      # fraction of steps that use guidance
GUIDANCE_ITERS = 5       # gradient iterations per guided step
STEP_SIZE_INIT = 25.0    # guidance step size, annealed linearly
STEP_SIZE_FINAL = 10.0
REFINE_EVERY = 5         # steps between two mask refinements


def find_token_span(tokenizer, prompt, clause):
    """Token indices of `clause` inside `prompt` (the same for both SDXL text encoders)."""
    prompt_ids = tokenizer(prompt).input_ids
    clause_ids = tokenizer(clause).input_ids[1:-1]
    for s in range(len(prompt_ids) - len(clause_ids) + 1):
        if prompt_ids[s:s + len(clause_ids)] == clause_ids:
            return list(range(s, s + len(clause_ids)))
    raise ValueError(
        f"clause not found in prompt after tokenization.\n  clause: {clause}\n"
        f"  prompt: {prompt}\nClauses must appear verbatim in the prompt.")


def encode(pipe, prompt, negative, device):
    pe, ne, pooled, npooled = pipe.encode_prompt(
        prompt=prompt, device=device, num_images_per_prompt=1,
        do_classifier_free_guidance=True, negative_prompt=negative)
    return pe, ne, pooled, npooled


def decode_latents(pipe, latents):
    latents = latents.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor
    image = pipe.vae.decode(latents).sample
    return pipe.image_processor.postprocess(image, output_type="pil")[0]


def sample_bounded(pipe, scene, res, steps, cfg_scale, seed, device,
                   use_guidance=True, use_refine=True, bound_scope="all"):
    prompt, subjects = scene["prompt"], scene["subjects"]
    spans = [find_token_span(pipe.tokenizer, prompt, s["clause"])
             for s in subjects]
    eot_index = len(pipe.tokenizer(prompt).input_ids) - 1
    boxes = [s["box"] for s in subjects]

    pe, ne, pooled, npooled = encode(pipe, prompt, DEFAULT_NEGATIVE, device)
    add_ids = torch.tensor([[res, res, 0, 0, res, res]],
                           dtype=pe.dtype, device=device)

    gen = torch.Generator(device=device).manual_seed(seed)
    sched = pipe.scheduler
    sched.set_timesteps(steps, device=device)
    latents = torch.randn((1, pipe.unet.config.in_channels, res // 8, res // 8),
                          generator=gen, device=device,
                          dtype=pe.dtype) * sched.init_noise_sigma

    prefixes = None if bound_scope == "all" else ("mid_block", "up_blocks.0")
    ctrl = BoundedAttentionController(
        pipe.unet, latent_side=res // 8, token_spans=spans, boxes=boxes,
        eot_index=eot_index, generator=gen, bound_prefixes=prefixes)
    ctrl.install()
    n_guid = int(GUIDANCE_FRAC * steps) if use_guidance else 0

    try:
        for i, t in enumerate(sched.timesteps):
            if i < n_guid:
                beta = STEP_SIZE_INIT + (STEP_SIZE_FINAL - STEP_SIZE_INIT) * (
                    i / max(n_guid - 1, 1))
                ctrl.layout = "cond"
                for _ in range(GUIDANCE_ITERS):
                    ctrl.recording = True
                    ctrl.clear_records()
                    with torch.enable_grad():
                        lat = latents.detach().requires_grad_(True)
                        inp = sched.scale_model_input(lat, t)
                        pipe.unet(inp, t, encoder_hidden_states=pe,
                                  added_cond_kwargs={"text_embeds": pooled,
                                                     "time_ids": add_ids}).sample
                        loss = ctrl.guidance_loss()
                        if loss.item() <= LOSS_EARLY_STOP:
                            break
                        grad, = torch.autograd.grad(loss, lat)
                    latents = (latents - beta * grad).detach()
                ctrl.recording = False

            ctrl.layout = "cfg"
            want_refine = (use_refine and i >= n_guid and i < steps - 1
                           and (i - n_guid) % REFINE_EVERY == 0)
            ctrl.recording = want_refine
            ctrl.clear_records()
            with torch.no_grad():
                inp = sched.scale_model_input(torch.cat([latents] * 2), t)
                noise = pipe.unet(
                    inp, t, encoder_hidden_states=torch.cat([ne, pe]),
                    added_cond_kwargs={
                        "text_embeds": torch.cat([npooled, pooled]),
                        "time_ids": torch.cat([add_ids, add_ids])}).sample
                u, c = noise.chunk(2)
                latents = sched.step(u + cfg_scale * (c - u), t,
                                     latents).prev_sample
            ctrl.recording = False
            if want_refine:
                ctrl.refine_masks()

        with torch.no_grad():
            image = decode_latents(pipe, latents)
        overlay = ctrl.masks_overlay()
    finally:
        ctrl.remove()
    return image, overlay


def masks_to_image(overlay, res):
    """Draw each subject mask in its own color."""
    colors = [(255, 80, 80), (80, 200, 80), (90, 120, 255), (250, 200, 60)]
    n, s, _ = overlay.shape
    img = Image.new("RGB", (s, s), (30, 30, 30))
    px = img.load()
    for i in range(n):
        m = overlay[i]
        for y in range(s):
            for x in range(s):
                if m[y, x]:
                    px[x, y] = colors[i % len(colors)]
    return img.resize((res, res), Image.NEAREST)


def main():
    p = argparse.ArgumentParser(description="SDXL LoRA + Bounded Attention")
    p.add_argument("--config", default="configs/sdxl/lora_v2.yaml")
    p.add_argument("--lora-dir", default="outputs/garfield_sdxl_lora_v2/epoch_4")
    p.add_argument("--scenes", default="configs/prompts/bounded_scenes.yaml")
    p.add_argument("--scene", default=None, help="render only the scene with this name")
    p.add_argument("--out-dir", default="outputs/bounded_attention")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-guidance", action="store_true",
                   help="masks only, no latent optimization")
    p.add_argument("--no-refine", action="store_true",
                   help="keep the rectangular boxes")
    p.add_argument("--bound-scope", choices=["all", "paper"], default="all",
                   help="'all': mask every attention layer; 'paper': only the middle "
                        "block and the first up block")
    p.add_argument("--no-baseline", action="store_true",
                   help="do not render the plain LoRA result")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    res = int(cfg["data"]["resolution"])
    scenes = yaml.safe_load(open(args.scenes))
    if args.scene:
        scenes = [s for s in scenes if s["name"] == args.scene]
        if not scenes:
            raise SystemExit(f"no scene named {args.scene!r} in {args.scenes}")

    set_seed(args.seed)
    device = get_device()
    pipe = load_pipe(cfg["model"]["pretrained"], device)
    pipe.load_lora_weights(args.lora_dir)
    print(f"Device: {device} | LoRA: {args.lora_dir} | {len(scenes)} scene(s) "
          f"@ {res}^2, {args.steps} steps")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for scene in scenes:
        name = scene["name"]
        print(f"\n=== {name}: {scene['prompt'][:80]}...")
        if not args.no_baseline:
            gen = torch.Generator(device=device).manual_seed(args.seed)
            base = pipe(prompt=scene["prompt"], negative_prompt=DEFAULT_NEGATIVE,
                        height=res, width=res, num_inference_steps=args.steps,
                        guidance_scale=args.guidance, generator=gen).images[0]
            base.save(out / f"{name}_baseline.png")

        img, overlay = sample_bounded(
            pipe, scene, res, args.steps, args.guidance, args.seed, device,
            use_guidance=not args.no_guidance, use_refine=not args.no_refine,
            bound_scope=args.bound_scope)
        img.save(out / f"{name}_bounded.png")
        masks_to_image(overlay, res).save(out / f"{name}_masks.png")

        if not args.no_baseline:
            combo = Image.new("RGB", (res * 2 + 12, res), (255, 255, 255))
            combo.paste(base, (0, 0))
            combo.paste(img, (res + 12, 0))
            combo.save(out / f"{name}_ab.png")
        records.append({"file": f"{name}_bounded.png", "prompt": scene["prompt"],
                        "boxes": [s["box"] for s in scene["subjects"]]})

    with open(out / "prompts.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"\nDone -> {out}")


if __name__ == "__main__":
    main()
