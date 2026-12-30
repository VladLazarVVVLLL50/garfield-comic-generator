"""Train the VQ-VAE used by the latent diffusion model.

The loss combines pixel reconstruction (MSE), perceptual similarity (LPIPS), the
codebook and commitment losses of the vector quantizer and, after a warm-up, an
adversarial loss from a PatchGAN discriminator.

Usage:
    python -m garfield_diffusion.cli.train_vqvae --config configs/ldm/garfield.yaml
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from torchvision import transforms
from tqdm import tqdm

from garfield_diffusion.data.garfield_panels import GarfieldPanels, GarfieldPanelsDir
from garfield_diffusion.data.mnist import MnistDataset
from garfield_diffusion.models.vqvae import VQVAE
from garfield_diffusion.models.discriminator import Discriminator
from garfield_diffusion.models.lpips import LPIPS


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
    ae_cfg = config["autoencoder_params"]
    train_cfg = config["train_params"]

    out_dir = Path(train_cfg.get("task_name", "outputs/default"))
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = out_dir / "vqvae_samples"
    sample_dir.mkdir(exist_ok=True)

    # Dataset
    dataset = build_dataset(dataset_cfg)
    loader = DataLoader(
        dataset,
        batch_size=train_cfg["autoencoder_batch_size"],
        shuffle=True,
        num_workers=train_cfg.get("num_workers", 2),
        pin_memory=torch.cuda.is_available(),
    )

    # Models
    model = VQVAE(
        im_channels=dataset_cfg["im_channels"],
        model_config=ae_cfg,
    ).to(device)

    discriminator = Discriminator(
        im_channels=dataset_cfg["im_channels"],
    ).to(device)

    lpips_model = LPIPS().eval().to(device)

    # Separate optimizers for the VQ-VAE and the discriminator
    optimizer_g = Adam(model.parameters(), lr=train_cfg["autoencoder_lr"], betas=(0.5, 0.999))
    optimizer_d = Adam(discriminator.parameters(), lr=train_cfg["autoencoder_lr"], betas=(0.5, 0.999))

    # Loss & hyperparams
    recon_criterion = torch.nn.MSELoss()
    disc_criterion = torch.nn.MSELoss()

    num_epochs = train_cfg["autoencoder_epochs"]
    disc_step_start = train_cfg.get("disc_start", 5000)
    codebook_weight = train_cfg.get("codebook_weight", 1.0)
    commitment_beta = train_cfg.get("commitment_beta", 0.2)
    perceptual_weight = train_cfg.get("perceptual_weight", 1.0)
    disc_weight = train_cfg.get("disc_weight", 0.5)
    acc_steps = train_cfg.get("autoencoder_acc_steps", 1)
    image_save_steps = train_cfg.get("autoencoder_img_save_steps", 64)

    # AMP (mixed precision)
    amp_enabled = bool(train_cfg.get("amp", False) and device.type == "cuda")
    scaler_g = GradScaler(enabled=amp_enabled)
    scaler_d = GradScaler(enabled=amp_enabled)
    if amp_enabled:
        print("AMP enabled (mixed precision)")

    # Resume from checkpoint
    vqvae_ckpt_path = out_dir / train_cfg.get("vqvae_autoencoder_ckpt_name", "vqvae_ckpt.pth")
    disc_ckpt_path = out_dir / train_cfg.get("vqvae_discriminator_ckpt_name", "vqvae_disc_ckpt.pth")

    step_count = 0
    start_epoch = 0
    img_save_count = 0

    state_path = out_dir / "vqvae_training_state.pth"
    if state_path.exists():
        state = torch.load(state_path, map_location=device)
        model.load_state_dict(state["model"])
        discriminator.load_state_dict(state["discriminator"])
        optimizer_g.load_state_dict(state["optimizer_g"])
        optimizer_d.load_state_dict(state["optimizer_d"])
        start_epoch = state["epoch"] + 1
        step_count = state.get("step_count", 0)
        img_save_count = state.get("img_save_count", 0)
        if amp_enabled and "scaler_g" in state:
            scaler_g.load_state_dict(state["scaler_g"])
            scaler_d.load_state_dict(state["scaler_d"])
        print(f"Resuming VQVAE training from epoch {start_epoch}, step {step_count}")
    elif vqvae_ckpt_path.exists():
        model.load_state_dict(torch.load(vqvae_ckpt_path, map_location=device))
        if disc_ckpt_path.exists():
            discriminator.load_state_dict(torch.load(disc_ckpt_path, map_location=device))
        print(f"Loaded weights from {vqvae_ckpt_path} (no optimizer state, restarting from epoch 0)")

    # Training loop
    for epoch in range(start_epoch, num_epochs):
        recon_losses = []
        codebook_losses = []
        perceptual_losses = []
        disc_losses = []
        gen_losses = []
        losses = []

        optimizer_g.zero_grad()
        optimizer_d.zero_grad()

        loop = tqdm(loader, desc=f"VQVAE Epoch {epoch + 1}/{num_epochs}")
        for images in loop:
            step_count += 1
            images = images.float().to(device)

            with autocast(enabled=amp_enabled):
                output, z, quantize_losses = model(images)

            # Save sample reconstructions periodically
            if step_count % image_save_steps == 0 or step_count == 1:
                sample_size = min(8, images.shape[0])
                save_output = torch.clamp(output[:sample_size], -1., 1.).detach().cpu()
                save_output = (save_output + 1) / 2
                save_input = ((images[:sample_size] + 1) / 2).detach().cpu()
                grid = make_grid(torch.cat([save_input, save_output], dim=0), nrow=sample_size)
                img = transforms.ToPILImage()(grid)
                img.save(sample_dir / f"recon_{img_save_count:04d}.png")
                img.close()
                img_save_count += 1

            # Generator losses
            with autocast(enabled=amp_enabled):
                recon_loss = recon_criterion(output, images)

                g_loss = recon_loss / acc_steps
                g_loss = g_loss + (codebook_weight * quantize_losses['codebook_loss'] / acc_steps)
                g_loss = g_loss + (commitment_beta * quantize_losses['commitment_loss'] / acc_steps)

                lpips_loss = torch.mean(lpips_model(output, images))
                g_loss = g_loss + perceptual_weight * lpips_loss / acc_steps

                # The adversarial loss starts after the VQ-VAE has learned basic reconstruction.
                if step_count > disc_step_start:
                    disc_fake_pred = discriminator(output)
                    disc_fake_loss = disc_criterion(
                        disc_fake_pred,
                        torch.ones(disc_fake_pred.shape, device=device),
                    )
                    gen_losses.append(disc_weight * disc_fake_loss.item())
                    g_loss = g_loss + disc_weight * disc_fake_loss / acc_steps

            recon_losses.append(recon_loss.item())
            codebook_losses.append(codebook_weight * quantize_losses['codebook_loss'].item())
            perceptual_losses.append(perceptual_weight * lpips_loss.item())
            losses.append(g_loss.item())

            scaler_g.scale(g_loss).backward()

            # Discriminator loss
            if step_count > disc_step_start:
                fake = output.detach()
                with autocast(enabled=amp_enabled):
                    disc_fake_pred = discriminator(fake)
                    disc_real_pred = discriminator(images)
                    disc_fake_loss = disc_criterion(
                        disc_fake_pred,
                        torch.zeros(disc_fake_pred.shape, device=device),
                    )
                    disc_real_loss = disc_criterion(
                        disc_real_pred,
                        torch.ones(disc_real_pred.shape, device=device),
                    )
                    disc_loss = disc_weight * (disc_fake_loss + disc_real_loss) / 2
                disc_losses.append(disc_loss.item())
                disc_loss = disc_loss / acc_steps
                scaler_d.scale(disc_loss).backward()

                if step_count % acc_steps == 0:
                    scaler_d.step(optimizer_d)
                    scaler_d.update()
                    optimizer_d.zero_grad()

            if step_count % acc_steps == 0:
                scaler_g.step(optimizer_g)
                scaler_g.update()
                optimizer_g.zero_grad()

            loop.set_postfix(
                recon=np.mean(recon_losses[-50:]),
                perceptual=np.mean(perceptual_losses[-50:]),
            )

        # Apply the gradients left over from an incomplete accumulation step.
        scaler_g.step(optimizer_g)
        scaler_g.update()
        optimizer_g.zero_grad()
        scaler_d.step(optimizer_d)
        scaler_d.update()
        optimizer_d.zero_grad()

        # Logging
        msg = (f"Epoch {epoch + 1} | Recon: {np.mean(recon_losses):.4f} "
               f"| Perceptual: {np.mean(perceptual_losses):.4f} "
               f"| Codebook: {np.mean(codebook_losses):.4f}")
        if disc_losses:
            msg += (f" | G: {np.mean(gen_losses):.4f}"
                    f" | D: {np.mean(disc_losses):.4f}")
        print(msg)

        # Save checkpoints (weights + full training state for resume)
        torch.save(model.state_dict(), vqvae_ckpt_path)
        torch.save(discriminator.state_dict(), disc_ckpt_path)
        torch.save({
            "model": model.state_dict(),
            "discriminator": discriminator.state_dict(),
            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": optimizer_d.state_dict(),
            "scaler_g": scaler_g.state_dict(),
            "scaler_d": scaler_d.state_dict(),
            "epoch": epoch,
            "step_count": step_count,
            "img_save_count": img_save_count,
        }, state_path)

    print("VQVAE training complete!")


def main():
    parser = argparse.ArgumentParser(description="Train the VQ-VAE")
    parser.add_argument("--config", dest="config_path",
                        default="configs/ldm/garfield.yaml", type=str)
    args = parser.parse_args()
    train(args.config_path)


if __name__ == "__main__":
    main()
