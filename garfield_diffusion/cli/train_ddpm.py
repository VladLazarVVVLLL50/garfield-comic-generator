"""Train a pixel-space DDPM on MNIST or on Garfield panels.

The model and an exponential moving average of its weights are saved after every
epoch. Running the same command again resumes from the last epoch.

Usage:
    python -m garfield_diffusion.cli.train_ddpm --config configs/ddpm/mnist.yaml
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import optim
from torch.cuda.amp import GradScaler, autocast
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

from garfield_diffusion.data.garfield_panels import GarfieldPanels, GarfieldPanelsDir
from garfield_diffusion.data.mnist import MnistDataset
from garfield_diffusion.models.scheduler import NoiseScheduler
from garfield_diffusion.models.unet import UNet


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


def build_dataset(cfg):
    name = cfg.get("name")
    if name == "mnist":
        return MnistDataset(split=cfg.get("split", "train"), size=cfg.get("size", 28), channels=cfg.get("channels", 1))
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


class EMA:
    """Exponential moving average of the trainable parameters."""

    def __init__(self, model, decay: float = 0.999):
        self.decay = decay
        self.shadow = [p.detach().clone() for p in model.parameters() if p.requires_grad]

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow, [p for p in model.parameters() if p.requires_grad]):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def state_dict(self, model):
        ema_state = {}
        for (name, p), s in zip(
            [(n, p) for n, p in model.named_parameters() if p.requires_grad],
            self.shadow
        ):
            ema_state[name] = s.clone()
        return ema_state


def train(config_path: str):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    device = get_device()
    print(device)
    seed = config.get("seed", 42)
    set_seed(seed)

    diffusion_cfg = config["diffusion_params"]
    dataset_cfg = config["dataset_params"]
    model_cfg = config["model_params"]
    train_cfg = config["train_params"]

    out_dir = Path(train_cfg.get("task_name", "outputs/default"))
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset(dataset_cfg)
    loader = DataLoader(
        dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg.get("num_workers", 4),
        pin_memory=torch.cuda.is_available(),
    )

    model = UNet(model_cfg).to(device)
    model.train()

    scheduler = NoiseScheduler(
        num_timesteps=diffusion_cfg["num_timesteps"],
        beta_start=diffusion_cfg.get("beta_start", 1e-4),
        beta_end=diffusion_cfg.get("beta_end", 2e-2),
        schedule=diffusion_cfg.get("schedule", "linear"),
    ).to(device)

    ckpt_path = out_dir / train_cfg.get("ckpt_name", "model.pth")
    ema_path = out_dir / train_cfg.get("ema_ckpt_name", "model_ema.pth")

    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_cfg.get("lr", 2e-4),
        weight_decay=train_cfg.get("weight_decay", 0.01),
    )

    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_cfg.get("num_epochs", 100)
    )

    start_epoch = 0
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resuming from epoch {start_epoch}")

    ema = EMA(model, decay=train_cfg.get("ema_decay", 0.999))
    scaler = GradScaler(enabled=train_cfg.get("amp", True))
    grad_clip = train_cfg.get("grad_clip", 1.0)

    criterion = torch.nn.MSELoss()
    num_epochs = train_cfg["num_epochs"]

    for epoch in range(start_epoch, num_epochs):
        losses = []
        loop = tqdm(loader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        for images in loop:
            images = images.to(device)

            optimizer.zero_grad(set_to_none=True)

            noise = torch.randn_like(images)
            t = torch.randint(0, diffusion_cfg["num_timesteps"], (images.shape[0],), device=device)

            with autocast(enabled=train_cfg.get("amp", True)):
                noisy = scheduler.add_noise(images, noise, t)
                noise_pred = model(noisy, t)
                loss = criterion(noise_pred, noise)

            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            ema.update(model)
            losses.append(loss.item())

            loop.set_postfix(loss=np.mean(losses[-50:]))

        lr_scheduler.step()
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "epoch": epoch,
        }, ckpt_path)
        torch.save(ema.state_dict(model), ema_path)

    print("Finished training!")


def main():
    parser = argparse.ArgumentParser(description="Train DDPM on Garfield panels or MNIST")
    parser.add_argument("--config", dest="config_path", default="configs/ddpm/mnist.yaml", type=str)
    args = parser.parse_args()
    train(args.config_path)


if __name__ == "__main__":
    main()
