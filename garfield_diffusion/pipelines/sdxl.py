"""Shared helpers for SDXL inference: loading, seeding and strip composition."""

import random

import numpy as np
import torch
from PIL import Image

from diffusers import StableDiffusionXLPipeline


SDXL_BASE = "stabilityai/stable-diffusion-xl-base-1.0"

DEFAULT_NEGATIVE = (
    "monochrome, grayscale, black and white, newspaper, collage, multiple panels, "
    "blurry, low quality, deformed, mutated, extra limbs, melting, photographic, "
    "3d render, text, watermark, signature"
)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compose_strip(panels, gutter=12, bg=(255, 255, 255)):
    """Place panels side by side on one canvas, separated by a gutter."""
    h = max(p.height for p in panels)
    w = sum(p.width for p in panels) + gutter * (len(panels) + 1)
    canvas = Image.new("RGB", (w, h + 2 * gutter), bg)
    x = gutter
    for p in panels:
        canvas.paste(p, (x, gutter))
        x += p.width + gutter
    return canvas


def load_pipe(model_id, device):
    """Load SDXL on `device`.

    CUDA runs in bfloat16: unlike float16, it does not overflow in the SDXL VAE
    (which would produce black images). The "fp16" variant only selects the
    smaller checkpoint files; if it is missing, the full weights are loaded.
    """
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_id, torch_dtype=dtype, variant="fp16",
            use_safetensors=True, low_cpu_mem_usage=True,
        )
    except Exception as e:
        print(f"  (fp16 variant unavailable: {e}; loading default weights)")
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_id, torch_dtype=dtype,
            use_safetensors=True, low_cpu_mem_usage=True,
        )
    return pipe.to(device)
