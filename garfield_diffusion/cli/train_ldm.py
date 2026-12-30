"""Train a UNet in the latent space of a trained VQ-VAE.

The training objective is the same as for the pixel-space DDPM, but the UNet works on
32x32x4 latents instead of 256x256x3 images. The VQ-VAE is trained first with
`train_vqvae` and stays frozen here.

Usage:
    python -m garfield_diffusion.cli.train_ldm --config configs/ldm/garfield.yaml
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from garfield_diffusion.data.garfield_panels import GarfieldPanels, GarfieldPanelsDir
from garfield_diffusion.data.mnist import MnistDataset
from garfield_diffusion.models.scheduler import NoiseScheduler
from garfield_diffusion.models.unet import UNet
from garfield_diffusion.models.vqvae import VQVAE


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataset(cfg):
    name = cfg.get("name")
    if name == "mnist":
        return MnistDataset(
            split=cfg.get("split", "train"),
            size=cfg.get("size", 28),
            channels=cfg.get("channels", 1),
        )
    if name == "garfield":
        return GarfieldPanels(
            manifest_path=cfg["manifest_path"],
            image_root=cfg.get("image_root", Path(cfg["manifest_path"]).parent),
            size=cfg.get("size", 256),
        )
    if name == "garfield_panels_dir":
        return GarfieldPanelsDir(
            root_dir=cfg["root_dir"],
            size=cfg.get("size", 256),
        )
    raise ValueError(f"Unsupported dataset: {name}")


def train(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    device = get_device()
    print(f"Device: {device}")
    set_seed(config.get("seed", 42))

    dataset_cfg = config["dataset_params"]
    diffusion_cfg = config["diffusion_params"]
    ldm_cfg = config["ldm_params"]
    ae_cfg = config["autoencoder_params"]
    train_cfg = config["train_params"]

    out_dir = Path(train_cfg.get("task_name", "outputs/default"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Dataset
    dataset = build_dataset(dataset_cfg)
    loader = DataLoader(
        dataset,
        batch_size=train_cfg["ldm_batch_size"],
        shuffle=True,
        num_workers=train_cfg.get("num_workers", 2),
        pin_memory=torch.cuda.is_available(),
    )

    # Noise scheduler
    scheduler = NoiseScheduler(
        num_timesteps=diffusion_cfg["num_timesteps"],
        beta_start=diffusion_cfg.get("beta_start", 1e-4),
        beta_end=diffusion_cfg.get("beta_end", 2e-2),
        schedule=diffusion_cfg.get("schedule", "linear"),
    ).to(device)

    # UNet on latent channels
    model = UNet(ldm_cfg).to(device)
    model.train()

    # Frozen VQ-VAE
    vae = VQVAE(
        im_channels=dataset_cfg["im_channels"],
        model_config=ae_cfg,
    ).to(device)
    vae.eval()

    vqvae_ckpt_path = out_dir / train_cfg.get("vqvae_autoencoder_ckpt_name", "vqvae_ckpt.pth")
    if vqvae_ckpt_path.exists():
        vae.load_state_dict(torch.load(vqvae_ckpt_path, map_location=device))
        print(f"Loaded VQVAE from {vqvae_ckpt_path}")
    else:
        raise FileNotFoundError(
            f"VQVAE checkpoint not found at {vqvae_ckpt_path}. "
            "Train the VQVAE first (Phase 1) with train_vqvae.py"
        )

    for param in vae.parameters():
        param.requires_grad = False

    # Optimizer
    optimizer = Adam(model.parameters(), lr=train_cfg["ldm_lr"])
    criterion = torch.nn.MSELoss()

    num_epochs = train_cfg["ldm_epochs"]
    ldm_ckpt_path = out_dir / train_cfg.get("ldm_ckpt_name", "ldm_unet_ckpt.pth")

    # AMP (mixed precision)
    amp_enabled = bool(train_cfg.get("amp", False) and device.type == "cuda")
    scaler = GradScaler(enabled=amp_enabled)
    if amp_enabled:
        print("AMP enabled (mixed precision)")

    # Resume from checkpoint
    start_epoch = 0
    state_path = out_dir / "ldm_training_state.pth"
    if state_path.exists():
        state = torch.load(state_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"] + 1
        if amp_enabled and "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        print(f"Resuming LDM training from epoch {start_epoch}")

    # Training loop
    for epoch in range(start_epoch, num_epochs):
        losses = []
        loop = tqdm(loader, desc=f"LDM Epoch {epoch + 1}/{num_epochs}")

        for images in loop:
            optimizer.zero_grad(set_to_none=True)
            images = images.float().to(device)

            with torch.no_grad():
                latents, _ = vae.encode(images)

            noise = torch.randn_like(latents)
            t = torch.randint(0, diffusion_cfg["num_timesteps"],
                              (latents.shape[0],), device=device)

            with autocast(enabled=amp_enabled):
                noisy_latents = scheduler.add_noise(latents, noise, t)
                noise_pred = model(noisy_latents, t)
                loss = criterion(noise_pred, noise)

            losses.append(loss.item())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loop.set_postfix(loss=np.mean(losses[-50:]))

        print(f"Epoch {epoch + 1} | Loss: {np.mean(losses):.4f}")
        torch.save(model.state_dict(), ldm_ckpt_path)
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
        }, state_path)

    print("LDM training complete!")


def main():
    parser = argparse.ArgumentParser(description="Train the latent diffusion UNet")
    parser.add_argument("--config", dest="config_path",
                        default="configs/ldm/garfield.yaml", type=str)
    args = parser.parse_args()
    train(args.config_path)


if __name__ == "__main__":
    main()
