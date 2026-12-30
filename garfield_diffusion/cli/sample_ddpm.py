"""Sample images from a trained pixel-space DDPM.

Without --ckpt, the averaged (EMA) weights in the output folder of the config are used
if they exist, otherwise the last training checkpoint.

Usage:
    python -m garfield_diffusion.cli.sample_ddpm --config configs/ddpm/mnist.yaml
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
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_checkpoint(train_cfg, ckpt_path: str | None):
    if ckpt_path:
        candidate = Path(ckpt_path)
        if not candidate.exists():
            raise FileNotFoundError(f"Checkpoint not found: {candidate}")
        return candidate

    task_dir = Path(train_cfg.get("task_name", "outputs/default"))
    candidates = [
        task_dir / train_cfg.get("ema_ckpt_name", "model_ema.pth"),
        task_dir / train_cfg.get("ckpt_name", "model.pth"),
        Path("checkpoints/ddpm_garfield_ckpt.pth")
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No checkpoint found. Pass --ckpt or place a file at "
        f"{task_dir / train_cfg.get('ema_ckpt_name', 'model_ema.pth')} "
        f"or {task_dir / train_cfg.get('ckpt_name', 'model.pth')}."
    )


def load_checkpoint(model, ckpt_file, device):
    ckpt = torch.load(ckpt_file, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        print("Loaded full training checkpoint (model weights extracted)")
    else:
        model.load_state_dict(ckpt)
        print("Loaded plain state dict (EMA or older checkpoint)")


def sample(config_path: str, ckpt_path: str | None = None, output_dir: str | None = None):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    set_seed(config.get("seed"))

    device = get_device()
    print(device)

    diffusion_cfg = config["diffusion_params"]
    model_cfg = config["model_params"]
    train_cfg = config["train_params"]

    out_dir = Path(output_dir) if output_dir else Path(train_cfg.get("task_name", "outputs/default")) / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_steps = bool(train_cfg.get("save_steps", False))
    save_every = int(train_cfg.get("save_every", 1))

    model = UNet(model_cfg).to(device)
    ckpt_file = resolve_checkpoint(train_cfg, ckpt_path)
    print(f"Loading checkpoint: {ckpt_file}")
    print(f"Saving samples to: {out_dir}")

    load_checkpoint(model, ckpt_file, device)
    model.eval()

    scheduler = NoiseScheduler(
        num_timesteps=diffusion_cfg["num_timesteps"],
        beta_start=diffusion_cfg.get("beta_start", 1e-4),
        beta_end=diffusion_cfg.get("beta_end", 2e-2),
        schedule=diffusion_cfg.get("schedule", "linear"),
    ).to(device)

    num_samples = train_cfg.get("num_samples", 4)
    grid_rows = train_cfg.get("num_grid_rows", 2)

    im_size = model_cfg.get("im_size")

    xt = torch.randn((num_samples, model_cfg["im_channels"], im_size, im_size), device=device)

    with torch.no_grad():
        for i in tqdm(reversed(range(diffusion_cfg["num_timesteps"]))):
            t = torch.full((xt.shape[0],), i, device=device, dtype=torch.long)
            noise_pred = model(xt, t)
            xt, _ = scheduler.sample_prev_timestep(xt, noise_pred, i)

            if save_steps and (i % save_every == 0 or i == diffusion_cfg["num_timesteps"] - 1 or i == 0):
                ims_step = torch.clamp(xt, -1., 1.).cpu()
                ims_step = (ims_step + 1) / 2
                grid_step = make_grid(ims_step, nrow=grid_rows)
                grid_img = transforms.ToPILImage()(grid_step)
                grid_img.save(out_dir / f"x0_{i:04d}.png")
                grid_img.close()

    ims = torch.clamp(xt, -1., 1.).cpu()
    ims = (ims + 1) / 2

    for idx, im in enumerate(ims):
        sample_img = transforms.ToPILImage()(im)
        sample_img.save(out_dir / f"sample_{idx:04d}.png")
        sample_img.close()

    grid = make_grid(ims, nrow=grid_rows)
    grid_img = transforms.ToPILImage()(grid)
    grid_img.save(out_dir / "samples.png")
    grid_img.close()


def main():
    parser = argparse.ArgumentParser(description="Sample images from a trained DDPM model")
    parser.add_argument("--config", dest="config_path", default="configs/ddpm/mnist.yaml", type=str)
    parser.add_argument("--ckpt", dest="ckpt_path", default=None, type=str, help="Path to a .pth checkpoint")
    parser.add_argument("--out-dir", dest="output_dir", default=None, type=str, help="Directory for generated samples")
    parser.add_argument("--save-steps", dest="save_steps", action="store_true", help="Save grid at each diffusion step")
    parser.add_argument("--save-every", dest="save_every", type=int, default=1,
                        help="Save every N steps when --save-steps is used")
    args = parser.parse_args()

    if args.save_steps:
        cfg = yaml.safe_load(open(args.config_path, "r"))
        cfg.setdefault("train_params", {})
        cfg["train_params"]["save_steps"] = True
        cfg["train_params"]["save_every"] = args.save_every
        tmp_path = Path(".sample_tmp.yaml")
        with tmp_path.open("w") as f:
            yaml.safe_dump(cfg, f)
        sample(str(tmp_path), args.ckpt_path, args.output_dir)
        tmp_path.unlink(missing_ok=True)
    else:
        sample(args.config_path, args.ckpt_path, args.output_dir)


if __name__ == "__main__":
    main()
