"""Figure with three training panels and the caption each one is trained with.

Usage:
    python scripts/figures/caption_examples.py
"""
from __future__ import annotations

import argparse
import json
import random
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from garfield_diffusion.data.caption_builder import build_caption

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data/sdxl_panels"
SEED = 7

# One character, two characters, and a rare character.
EXAMPLES = ["images/1988-05-24_p1.png", "images/1999-12-14_p3.png", "images/1983-10-10_p3.png"]


def main():
    ap = argparse.ArgumentParser(description="Training panels with their captions")
    ap.add_argument("--out", default=str(ROOT / "figures/caption_examples.png"))
    out = Path(ap.parse_args().out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = {json.loads(l)["file_name"]: json.loads(l)
            for l in open(DATASET / "metadata.full.jsonl", encoding="utf-8") if l.strip()}

    fig, axes = plt.subplots(1, 3, figsize=(13, 5.6))
    for ax, fname in zip(axes, EXAMPLES):
        r = rows[fname]
        img = Image.open(DATASET / fname).convert("RGB")
        prompt = build_caption(r["text"], random.Random(SEED))
        ax.imshow(img)
        ax.axis("off")
        wrapped = "\n".join(textwrap.wrap(prompt, width=46))
        ax.set_title(", ".join(r["characters"]) or "(fără personaje din distribuție)",
                     fontsize=10, pad=4)
        ax.text(0.5, -0.04, wrapped, transform=ax.transAxes, ha="center", va="top",
                fontsize=8.5, family="monospace", wrap=True,
                bbox=dict(boxstyle="round,pad=0.5", fc="#F4F1E8", ec="#C9BFA6"))
        print(f"{fname}\n  {prompt}\n")

    fig.suptitle("Cadre exemplu și promptul final cu care este condiționat modelul SDXL",
                 fontsize=12, y=0.99)
    fig.subplots_adjust(top=0.90, bottom=0.30, left=0.02, right=0.98, wspace=0.06)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
