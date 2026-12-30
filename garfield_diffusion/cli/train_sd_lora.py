"""Fine-tune Stable Diffusion 1.5 on whole Garfield strips with LoRA.

First fine-tuning experiment: the model draws a complete three-panel strip as one
1088x320 image. The characters could not be kept coherent at this format, which led to
the panel-by-panel approach with SDXL (see `train_sdxl_lora`).

Usage:
    python -m garfield_diffusion.cli.train_sd_lora --config configs/sd15/strips_lora.yaml
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from transformers import CLIPTextModel, CLIPTokenizer

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def set_seed(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class StripDataset(Dataset):
    """Strips listed in metadata.jsonl: normalized image and tokenized caption."""

    def __init__(self, root, metadata, tokenizer, resolution, prompt_column):
        self.root = Path(root)
        self.tokenizer = tokenizer
        self.prompt_column = prompt_column
        with open(self.root / metadata, encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]

        width, height = resolution
        self.transform = transforms.Compose([
            transforms.Resize((height, width), transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # [0, 1] -> [-1, 1]
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        image = Image.open(self.root / row["file_name"]).convert("RGB")
        pixel_values = self.transform(image)

        input_ids = self.tokenizer(
            row[self.prompt_column],
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids[0]

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
        }

def load_model(model_id, rank, alpha, device):
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0",
                        "conv1", "conv2", "conv_shortcut", "proj_in", "proj_out"],
    )
    unet.add_adapter(lora_config)

    text_encoder.to(device)
    vae.to(device)
    unet.to(device)

    n_train = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in unet.parameters())
    print(f"LoRA trainable: {n_train/1e6:.2f}M / {n_total/1e6:.1f}M UNet parameters "
          f"({100*n_train/n_total:.2f}%)")

    return tokenizer, text_encoder, vae, unet, noise_scheduler

def train(config_path):
    cfg = yaml.safe_load(open(config_path))
    m, d, l, t = cfg["model"], cfg["data"], cfg["lora"], cfg["train"]

    device = get_device()
    print(f"Device: {device}")
    set_seed(t["seed"])
    caption_dropout = float(t.get("caption_dropout", 0.0))

    out_dir = Path(t["output_dir"])
    out_dir.mkdir(exist_ok=True, parents=True)

    tokenizer, text_encoder, vae, unet, noise_scheduler = load_model(
        m["pretrained"], l["rank"], l["alpha"], device
    )

    unet.enable_gradient_checkpointing()
    unet.train()

    dataset = StripDataset(d["root"], d["metadata"], tokenizer, d["resolution"], d["prompt_column"])
    loader = DataLoader(dataset, batch_size=t["batch_size"], shuffle=True, num_workers=t["num_workers"], pin_memory=True, drop_last=True)
    print(f"Dataset: {len(dataset)} strips, prompt column = '{d['prompt_column']}'")

    # Empty prompt, used to train the unconditional branch of classifier-free guidance.
    uncond_ids = tokenizer(
        "", max_length=tokenizer.model_max_length,
        padding="max_length", truncation=True, return_tensors="pt",
    ).input_ids[0].to(device)

    lora_params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=float(t["lr"]))

    amp = bool(t["amp"]) and device.type == "cuda"
    scaler = GradScaler(enabled=amp)

    start_epoch, global_step = 0, 0
    state_path = out_dir / "training_state.pth"
    if state_path.exists():
        st = torch.load(state_path, map_location=device)
        set_peft_model_state_dict(unet, st["lora"])
        optimizer.load_state_dict(st["optimizer"])
        if amp and "scaler" in st:
            scaler.load_state_dict(st["scaler"])
        start_epoch = st["epoch"] + 1
        global_step = st["global_step"]
        print(f"Resumed from epoch {start_epoch} (step {global_step})")

    num_epochs = t["epochs"]
    accum = t["grad_accum"]
    t_start = time.time()
    stop = False

    for epoch in range(start_epoch, num_epochs):
        for step, batch in enumerate(loader):
            pixel_values = batch["pixel_values"].to(device, dtype=torch.float32)
            input_ids = batch["input_ids"].to(device)

            if caption_dropout > 0:
                drop = torch.rand(input_ids.shape[0], device=device) < caption_dropout
                if drop.any():
                    input_ids[drop] = uncond_ids

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor
                enc_hidden = text_encoder(input_ids)[0]

            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz, ), device=device).long()
            noisy = noise_scheduler.add_noise(latents, noise, timesteps)

            if noise_scheduler.config.prediction_type == "v_prediction":
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                target = noise

            with autocast(enabled=amp):
                model_pred = unet(noisy, timesteps, enc_hidden, return_dict=False)[0]
                loss = F.mse_loss(model_pred.float(), target.float())

            scaler.scale(loss / accum).backward()

            if (step + 1) % accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 20 == 0:
                    print(f"epoch {epoch}, step {global_step}, loss: {loss.item():.4f}")
                if global_step % t["save_every_steps"] == 0:
                    save_checkpoint(out_dir, unet, optimizer, scaler, epoch, global_step)

            if (time.time() - t_start) / 60 > t["max_train_minutes"]:
                print("Time budget reached, checkpointing and stopping...")
                stop = True
                break
        save_checkpoint(out_dir, unet, optimizer, scaler, epoch, global_step)
        if stop:
            break

    print("Training finished!")


def save_checkpoint(out_dir, unet, optimizer, scaler, epoch, global_step):
    out_dir.mkdir(exist_ok=True, parents=True)
    lora_state = get_peft_model_state_dict(unet)

    # Weights read by the sampling script.
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(out_dir),
        unet_lora_layers=convert_state_dict_to_diffusers(lora_state),
        safe_serialization=True,
    )

    # Full state, used to resume training.
    torch.save({
        "lora": lora_state,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
    }, out_dir / "training_state.pth")
    print(f"   saved checkpoint @ step {global_step}")

def main():
    p = argparse.ArgumentParser(description="Train a Garfield LoRA for Stable Diffusion 1.5")
    p.add_argument("--config", default="configs/sd15/strips_lora.yaml")
    args = p.parse_args()
    train(args.config)

if __name__ == "__main__":
    main()
