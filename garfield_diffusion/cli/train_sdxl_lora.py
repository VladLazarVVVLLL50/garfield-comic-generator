"""Fine-tune SDXL on single Garfield panels with LoRA.

Main choices:

* LoRA on the attention layers of the UNet and, with a smaller rank and learning
  rate, on both text encoders, so that rare character names can be learned.
* Captions rebuilt for every sample (`data/caption_builder.py`): each character is
  introduced with a fixed description and the order of the characters is shuffled.
* Balanced sampling: panels with rare characters are drawn more often, up to a cap,
  because Garfield appears in about 95% of the panels.
* Resize followed by a random crop; the crop position is passed to SDXL through its
  size and crop conditioning.
* Min-SNR loss weighting, cosine learning rate with warm-up, gradient clipping and
  caption dropout for classifier-free guidance.

The adapter is saved after every epoch in `<output_dir>/epoch_<n>`. Running the same
command again resumes from `<output_dir>/training_state.pth`.

Usage:
    python -m garfield_diffusion.cli.train_sdxl_lora --config configs/sdxl/lora_v3.yaml
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from diffusers import (AutoencoderKL, DDPMScheduler, EulerDiscreteScheduler,
                       StableDiffusionXLPipeline, UNet2DConditionModel)
from diffusers.optimization import get_scheduler
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from garfield_diffusion.data.caption_builder import build_caption, character_weights


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PanelDataset(Dataset):
    """Panels listed in metadata.jsonl: image crop, rebuilt caption and SDXL time ids.

    The image is resized to `crop_resize` and randomly cropped to `resolution`, which
    also removes part of the text printed on the strip margins.
    """

    def __init__(self, root, metadata, resolution, prompt_column, crop_resize):
        self.root = Path(root)
        self.prompt_column = prompt_column
        self.res = int(resolution)
        self.crop_resize = max(int(crop_resize), self.res)
        with open(self.root / metadata, encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),          # [0, 1] -> [-1, 1]
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        # The seed differs per worker and per epoch, so captions and crops vary between
        # epochs but stay reproducible.
        rng = random.Random(torch.initial_seed() * 9973 + idx)
        text = build_caption(row[self.prompt_column], rng)

        image = Image.open(self.root / row["file_name"]).convert("RGB")
        image = image.resize((self.crop_resize, self.crop_resize), Image.BILINEAR)
        jitter = self.crop_resize - self.res
        top, left = rng.randint(0, jitter), rng.randint(0, jitter)
        image = image.crop((left, top, left + self.res, top + self.res))

        # SDXL conditioning: original size, crop position (top, left), target size.
        time_ids = torch.tensor([self.res, self.res, top, left, self.res, self.res],
                                dtype=torch.float32)
        return {"pixel_values": self.to_tensor(image), "text": text, "time_ids": time_ids}


def load_model(model_id, lora_cfg, device):
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer_2")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(model_id, subfolder="text_encoder_2")
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae")  # kept in fp32
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    for m in (vae, text_encoder, text_encoder_2, unet):
        m.requires_grad_(False)

    unet.add_adapter(LoraConfig(
        r=lora_cfg["rank"], lora_alpha=lora_cfg["alpha"], init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    ))
    te_rank = int(lora_cfg.get("text_encoder_rank", 8))
    te_cfg = LoraConfig(
        r=te_rank, lora_alpha=int(lora_cfg.get("text_encoder_alpha", te_rank)),
        init_lora_weights="gaussian",
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
    )
    text_encoder.add_adapter(te_cfg)
    text_encoder_2.add_adapter(te_cfg)

    for m in (text_encoder, text_encoder_2, vae, unet):
        m.to(device)

    n_unet = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    n_te = sum(p.numel() for te in (text_encoder, text_encoder_2)
               for p in te.parameters() if p.requires_grad)
    print(f"LoRA trainable: UNet {n_unet/1e6:.2f}M + text encoders {n_te/1e6:.2f}M")
    return (tokenizer, tokenizer_2), (text_encoder, text_encoder_2), vae, unet, noise_scheduler


def encode_prompts(texts, tokenizers, text_encoders, device):
    """Encode prompts with both SDXL text encoders.

    Returns the concatenated penultimate hidden states (2048 values per token) and the
    pooled output of the second encoder (1280 values). Gradients are kept because the
    text encoders are trained too.
    """
    embeds_list, pooled = [], None
    for tok, enc in zip(tokenizers, text_encoders):
        ids = tok(texts, padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt").input_ids.to(device)
        out = enc(ids, output_hidden_states=True, return_dict=True)
        embeds_list.append(out.hidden_states[-2])
        if hasattr(out, "text_embeds"):                         # second encoder only
            pooled = out.text_embeds
    return torch.cat(embeds_list, dim=-1), pooled


def min_snr_weights(noise_scheduler, timesteps, gamma, prediction_type):
    """Min-SNR loss weights (Hang et al., 2023, https://arxiv.org/abs/2303.09556)."""
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(timesteps.device)
    snr = alphas_cumprod[timesteps] / (1.0 - alphas_cumprod[timesteps])
    if prediction_type == "v_prediction":
        return torch.clamp(snr, max=gamma) / (snr + 1.0)
    return torch.clamp(snr, max=gamma) / snr


def load_sample_prompts(path, limit=0):
    """Read a file with one prompt per line; blank lines and # comments are skipped."""
    p = Path(path)
    if not p.exists():
        print(f"  [sample] prompt file {path} not found -- per-epoch sampling disabled")
        return []
    prompts = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines()
               if ln.strip() and not ln.startswith("#")]
    return prompts[:limit] if limit else prompts


@torch.no_grad()
def sample_epoch(out_dir, epoch, tokenizers, text_encoders, vae, unet, noise_scheduler,
                 prompts, res, steps, guidance, negative, device, seed=1234):
    """Render preview panels with the current adapter at the end of an epoch.

    Uses its own random generator, so training is identical with or without previews.
    The caller catches exceptions: a failed preview never stops the training run.
    """
    sample_dir = out_dir / "samples" / f"epoch_{epoch}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    unet_was, te_was = unet.training, [te.training for te in text_encoders]
    unet.eval()
    for te in text_encoders:
        te.eval()
    try:
        torch.cuda.empty_cache()
        pipe = StableDiffusionXLPipeline(
            vae=vae, unet=unet,
            text_encoder=text_encoders[0], text_encoder_2=text_encoders[1],
            tokenizer=tokenizers[0], tokenizer_2=tokenizers[1],
            scheduler=EulerDiscreteScheduler.from_config(noise_scheduler.config),
        )
        pipe.set_progress_bar_config(disable=True)
        gen = torch.Generator(device=device).manual_seed(seed)
        for i, prompt in enumerate(prompts):
            img = pipe(prompt=prompt, negative_prompt=(negative or None),
                       height=res, width=res, num_inference_steps=steps,
                       guidance_scale=guidance, generator=gen).images[0]
            img.save(sample_dir / f"{i:02d}.png")
        del pipe
        print(f"   [sample] epoch {epoch}: {len(prompts)} previews -> {sample_dir}", flush=True)
    finally:
        unet.train(unet_was)
        for te, was in zip(text_encoders, te_was):
            te.train(was)
        torch.cuda.empty_cache()


def train(config_path):
    cfg = yaml.safe_load(open(config_path))
    m, d, l, t = cfg["model"], cfg["data"], cfg["lora"], cfg["train"]
    res = int(d["resolution"])
    device = get_device()
    print(f"Device: {device} | SDXL LoRA @ {res}^2")
    set_seed(t["seed"])
    caption_dropout = float(t.get("caption_dropout", 0.0))
    snr_gamma = float(t.get("snr_gamma", 5.0))
    max_grad_norm = float(t.get("max_grad_norm", 1.0))
    sample_prompts = (load_sample_prompts(t.get("sample_prompt_file", "configs/prompts/cast_battery.txt"),
                                          int(t.get("sample_max_prompts", 0)))
                      if bool(t.get("sample_every_epoch", False)) else [])
    sample_steps = int(t.get("sample_steps", 25))
    sample_guidance = float(t.get("sample_guidance", 7.0))
    sample_negative = str(t.get("sample_negative", ""))
    if sample_prompts:
        print(f"Per-epoch sampling ON: {len(sample_prompts)} prompts @ {sample_steps} steps")

    out_dir = Path(t["output_dir"])
    out_dir.mkdir(exist_ok=True, parents=True)

    tokenizers, text_encoders, vae, unet, noise_scheduler = load_model(
        m["pretrained"], l, device)
    unet.enable_gradient_checkpointing()
    unet.train()

    dataset = PanelDataset(d["root"], d["metadata"], res, d["prompt_column"],
                           d.get("crop_resize", 806))
    weights = character_weights(dataset.rows, cap=float(t.get("balance_cap", 15.0)))
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                    num_samples=len(dataset), replacement=True)
    loader = DataLoader(dataset, batch_size=t["batch_size"], sampler=sampler,
                        num_workers=t["num_workers"], pin_memory=True, drop_last=True)
    print(f"Dataset: {len(dataset)} panels, prompt column = '{d['prompt_column']}', "
          f"balanced sampling cap={t.get('balance_cap', 15.0)}")

    unet_params = [p for p in unet.parameters() if p.requires_grad]
    te_params = [p for te in text_encoders for p in te.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": unet_params, "lr": float(t["lr"])},
        {"params": te_params, "lr": float(t.get("te_lr", 5.0e-6))},
    ])
    steps_per_epoch = len(loader) // t["grad_accum"]
    total_opt_steps = steps_per_epoch * t["epochs"]
    lr_sched = get_scheduler("cosine", optimizer,
                             num_warmup_steps=int(t.get("lr_warmup_steps", 200)),
                             num_training_steps=total_opt_steps)
    amp = bool(t["amp"]) and device.type == "cuda"
    scaler = GradScaler(enabled=amp)

    start_epoch, global_step = 0, 0
    state_path = out_dir / "training_state.pth"
    if state_path.exists():
        st = torch.load(state_path, map_location=device)
        set_peft_model_state_dict(unet, st["lora"])
        if "te_lora" in st:
            for te, te_state in zip(text_encoders, st["te_lora"]):
                set_peft_model_state_dict(te, te_state)
        optimizer.load_state_dict(st["optimizer"])
        if "lr_sched" in st:
            lr_sched.load_state_dict(st["lr_sched"])
        if amp and "scaler" in st:
            scaler.load_state_dict(st["scaler"])
        start_epoch, global_step = st["epoch"] + 1, st["global_step"]
        print(f"Resumed from epoch {start_epoch} (step {global_step})")

    trainable = unet_params + te_params
    accum, t_start, stop = t["grad_accum"], time.time(), False
    for epoch in range(start_epoch, t["epochs"]):
        # The loss of one step depends mostly on the sampled timestep, so a moving average is logged.
        losses = []
        for step, batch in enumerate(loader):
            pixel_values = batch["pixel_values"].to(device, dtype=torch.float32)
            time_ids = batch["time_ids"].to(device)
            texts = list(batch["text"])
            if caption_dropout > 0:
                texts = ["" if random.random() < caption_dropout else x for x in texts]

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
            prompt_embeds, pooled = encode_prompts(texts, tokenizers, text_encoders, device)

            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps,
                                      (bsz,), device=device).long()
            noisy = noise_scheduler.add_noise(latents, noise, timesteps)
            pred_type = noise_scheduler.config.prediction_type
            target = (noise_scheduler.get_velocity(latents, noise, timesteps)
                      if pred_type == "v_prediction" else noise)

            added = {"text_embeds": pooled, "time_ids": time_ids}
            with autocast(enabled=amp):
                model_pred = unet(noisy, timesteps, encoder_hidden_states=prompt_embeds,
                                  added_cond_kwargs=added, return_dict=False)[0]
                if snr_gamma > 0:
                    per_sample = F.mse_loss(model_pred.float(), target.float(),
                                            reduction="none").mean(dim=[1, 2, 3])
                    w = min_snr_weights(noise_scheduler, timesteps, snr_gamma, pred_type)
                    loss = (w * per_sample).mean()
                else:
                    loss = F.mse_loss(model_pred.float(), target.float())

            losses.append(loss.item())
            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                lr_sched.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 20 == 0:
                    print(f"epoch {epoch}, step {global_step}, "
                          f"loss {np.mean(losses[-50:]):.4f}, "
                          f"lr {lr_sched.get_last_lr()[0]:.2e}", flush=True)
                if global_step % t["save_every_steps"] == 0:
                    save_checkpoint(out_dir, unet, text_encoders, optimizer, scaler,
                                    lr_sched, epoch, global_step)

            if (time.time() - t_start) / 60 > t["max_train_minutes"]:
                print("Time budget reached, checkpointing and stopping...")
                stop = True
                break
        print(f"Epoch {epoch} | Loss: {np.mean(losses):.4f}", flush=True)
        save_checkpoint(out_dir, unet, text_encoders, optimizer, scaler,
                        lr_sched, epoch, global_step)
        if sample_prompts and not stop:
            try:
                sample_epoch(out_dir, epoch, tokenizers, text_encoders, vae, unet,
                             noise_scheduler, sample_prompts, res, sample_steps,
                             sample_guidance, sample_negative, device)
            except Exception as e:
                print(f"   [sample] epoch {epoch} skipped ({type(e).__name__}: {e})", flush=True)
        if stop:
            break
    print("Training finished!")


def save_checkpoint(out_dir, unet, text_encoders, optimizer, scaler, lr_sched,
                    epoch, global_step):
    out_dir.mkdir(exist_ok=True, parents=True)
    unet_state = get_peft_model_state_dict(unet)
    te_states = [get_peft_model_state_dict(te) for te in text_encoders]
    layers = {
        "unet_lora_layers": convert_state_dict_to_diffusers(unet_state),
        "text_encoder_lora_layers": convert_state_dict_to_diffusers(te_states[0]),
        "text_encoder_2_lora_layers": convert_state_dict_to_diffusers(te_states[1]),
    }
    # Latest weights, read by the sampling scripts.
    StableDiffusionXLPipeline.save_lora_weights(
        save_directory=str(out_dir), safe_serialization=True, **layers)
    # One copy per epoch, for comparing checkpoints.
    StableDiffusionXLPipeline.save_lora_weights(
        save_directory=str(out_dir / f"epoch_{epoch}"), safe_serialization=True, **layers)
    torch.save({
        "lora": unet_state, "te_lora": te_states,
        "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
        "lr_sched": lr_sched.state_dict(),
        "epoch": epoch, "global_step": global_step,
    }, out_dir / "training_state.pth")
    print(f"   saved checkpoint @ step {global_step}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Train a Garfield LoRA for SDXL")
    p.add_argument("--config", default="configs/sdxl/lora_v3.yaml")
    train(p.parse_args().config)


if __name__ == "__main__":
    main()
