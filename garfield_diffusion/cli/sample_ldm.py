"""Sample images from the latent diffusion model trained from scratch.

Noise is denoised in latent space and the result is decoded with the VQ-VAE.

Usage:
    python -m garfield_diffusion.cli.sample_ldm --config configs/ldm/garfield.yaml
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torchvision.utils import make_grid
from torchvision import transforms
from tqdm import tqdm

from garfield_diffusion.models.unet import UNet
from garfield_diffusion.models.vqvae import VQVAE
from garfield_diffusion.models.scheduler import NoiseScheduler


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample(config_path: str, ckpt_path: str | None = None, output_dir: str | None = None):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    set_seed(config.get("seed"))
    device = get_device()
    print(f"Device: {device}")

    diffusion_cfg = config["diffusion_params"]
    ldm_cfg = config["ldm_params"]
    ae_cfg = config["autoencoder_params"]
    dataset_cfg = config["dataset_params"]
    train_cfg = config["train_params"]

    out_dir = Path(output_dir) if output_dir else Path(train_cfg.get("task_name", "outputs/default")) / "ldm_samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    # UNet
    model = UNet(ldm_cfg).to(device)
    model.eval()

    ldm_ckpt = Path(ckpt_path) if ckpt_path else Path(train_cfg.get("task_name", "outputs/default")) / train_cfg.get("ldm_ckpt_name", "ldm_unet_ckpt.pth")
    if ldm_ckpt.exists():
        model.load_state_dict(torch.load(ldm_ckpt, map_location=device))
        print(f"Loaded UNet from {ldm_ckpt}")
    else:
        raise FileNotFoundError(f"UNet checkpoint not found at {ldm_ckpt}")

    # VQ-VAE decoder
    vae = VQVAE(
        im_channels=dataset_cfg["im_channels"],
        model_config=ae_cfg,
    ).to(device)
    vae.eval()

    vqvae_ckpt = Path(train_cfg.get("task_name", "outputs/default")) / train_cfg.get("vqvae_autoencoder_ckpt_name", "vqvae_ckpt.pth")
    if vqvae_ckpt.exists():
        vae.load_state_dict(torch.load(vqvae_ckpt, map_location=device))
        print(f"Loaded VQVAE from {vqvae_ckpt}")
    else:
        raise FileNotFoundError(f"VQVAE checkpoint not found at {vqvae_ckpt}")

    # Scheduler
    scheduler = NoiseScheduler(
        num_timesteps=diffusion_cfg["num_timesteps"],
        beta_start=diffusion_cfg.get("beta_start", 1e-4),
        beta_end=diffusion_cfg.get("beta_end", 2e-2),
        schedule=diffusion_cfg.get("schedule", "linear"),
    ).to(device)

    # Generate
    num_samples = train_cfg.get("num_samples", 4)
    grid_rows = train_cfg.get("num_grid_rows", 2)

    # Latent side = image side / 2^(number of downsampling blocks)
    num_downsamples = sum(ae_cfg["down_sample"])
    latent_size = dataset_cfg["im_size"] // (2 ** num_downsamples)

    xt = torch.randn(
        (num_samples, ae_cfg["z_channels"], latent_size, latent_size),
        device=device,
    )

    print(f"Generating {num_samples} samples...")
    print(f"  Latent shape: {xt.shape}")
    print(f"  Output size:  {dataset_cfg['im_size']}x{dataset_cfg['im_size']}")

    with torch.no_grad():
        for i in tqdm(reversed(range(diffusion_cfg["num_timesteps"])), desc="Denoising"):
            t = torch.full((xt.shape[0],), i, device=device, dtype=torch.long)
            noise_pred = model(xt, t)
            xt, _ = scheduler.sample_prev_timestep(xt, noise_pred, i)

        generated = vae.decode(xt)

    # Save results
    ims = torch.clamp(generated, -1., 1.).cpu()
    ims = (ims + 1) / 2

    for idx, im in enumerate(ims):
        img = transforms.ToPILImage()(im)
        img.save(out_dir / f"sample_{idx:04d}.png")
        img.close()

    grid = make_grid(ims, nrow=grid_rows)
    grid_img = transforms.ToPILImage()(grid)
    grid_img.save(out_dir / "samples.png")
    grid_img.close()

    print(f"Saved {num_samples} samples to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Sample from Latent Diffusion Model")
    parser.add_argument("--config", dest="config_path",
                        default="configs/ldm/garfield.yaml", type=str)
    parser.add_argument("--ckpt", dest="ckpt_path", default=None, type=str,
                        help="Path to UNet checkpoint")
    parser.add_argument("--out-dir", dest="output_dir", default=None, type=str,
                        help="Directory for generated samples")
    args = parser.parse_args()
    sample(args.config_path, args.ckpt_path, args.output_dir)


if __name__ == "__main__":
    main()
