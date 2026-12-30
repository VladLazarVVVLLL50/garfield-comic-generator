"""Compare original panels with their VQ-VAE reconstructions.

The quality of the reconstruction is the upper limit of what the latent diffusion model
can generate. Saves a grid with the originals above the reconstructions.

Usage:
    python scripts/figures/vqvae_reconstruction.py --config configs/ldm/garfield.yaml
"""

import argparse
import random
from pathlib import Path

import torch
import yaml
from torchvision.utils import make_grid
from torchvision import transforms

from garfield_diffusion.data.garfield_panels import GarfieldPanels, GarfieldPanelsDir
from garfield_diffusion.models.vqvae import VQVAE


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_dataset(cfg):
    name = cfg.get("name")
    if name == "garfield":
        return GarfieldPanels(
            manifest_path=cfg["manifest_path"],
            image_root=cfg.get("image_root", Path(cfg["manifest_path"]).parent),
            size=cfg.get("im_size", cfg.get("size", 256)),
        )
    if name == "garfield_panels_dir":
        return GarfieldPanelsDir(
            root_dir=cfg["root_dir"],
            size=cfg.get("im_size", cfg.get("size", 256)),
        )
    raise ValueError(f"Unsupported dataset: {name}")


def main():
    parser = argparse.ArgumentParser(description="VQ-VAE reconstruction of random panels")
    parser.add_argument("--config", default="configs/ldm/garfield.yaml")
    parser.add_argument("--num", type=int, default=8, help="Number of panels to test")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    dataset_cfg = config["dataset_params"]
    ae_cfg = config["autoencoder_params"]
    train_cfg = config["train_params"]

    out_dir = Path(train_cfg.get("task_name", "outputs/default")) / "vqvae_recon"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset(dataset_cfg)
    indices = random.sample(range(len(dataset)), args.num)
    print(f"Sampling {args.num} panels from {len(dataset)} total")
    images = torch.stack([dataset[i] for i in indices]).to(device)

    vae = VQVAE(im_channels=dataset_cfg["im_channels"], model_config=ae_cfg).to(device)
    vae.eval()
    ckpt_path = Path(train_cfg["task_name"]) / train_cfg.get("vqvae_autoencoder_ckpt_name", "vqvae_ckpt.pth")
    vae.load_state_dict(torch.load(ckpt_path, map_location=device))
    print(f"Loaded VQVAE from {ckpt_path}")

    with torch.no_grad():
        latents, _ = vae.encode(images)
        recons = vae.decode(latents)

    both = torch.cat([images, recons], dim=0)
    both = torch.clamp(both, -1.0, 1.0).cpu()
    both = (both + 1) / 2

    grid = make_grid(both, nrow=args.num)
    grid_img = transforms.ToPILImage()(grid)
    out_path = out_dir / "reconstruction_grid.png"
    grid_img.save(out_path)
    grid_img.close()

    print(f"Saved grid to {out_path}")


if __name__ == "__main__":
    main()
