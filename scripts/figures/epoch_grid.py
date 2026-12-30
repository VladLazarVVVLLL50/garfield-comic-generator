"""Grid that shows how the same prompts look after each training epoch.

Each row is one prompt and each column one epoch. The samples are written by
slurm/sample_all_epochs.sbatch, with the same prompts and seeds for every epoch.

Usage:
    python scripts/figures/epoch_grid.py --samples-dir samples/v2 --epochs 0 1 2 3 4 5
    python scripts/figures/epoch_grid.py --samples-dir samples/v2 --rows 0 1 2
"""
from __future__ import annotations

import argparse
import json
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


def short_label(prompt: str) -> str:
    """Names of the characters in the prompt, e.g. 'Garfield + Jon'."""
    body = re.sub(r"^grfld,\s*", "", prompt)
    names = re.findall(
        r"(?:^|;\s*)(Garfield|Jon|Odie|Liz|Arlene|Nermal|Pooky)\b", body)
    return " + ".join(dict.fromkeys(names)) or body[:30]


def load_panels(samples_dir: Path, epoch: int) -> list[dict]:
    d = samples_dir / f"samples_cast_e{epoch}"
    records = json.loads((d / "prompts.json").read_text(encoding="utf-8"))
    for r in records:
        r["path"] = d / r["file"]
    return records


def build_grid(samples_dir: Path, epochs: list[int], rows: list[int] | None, out: Path,
               cell: float = 2.6) -> None:
    per_epoch = {e: load_panels(samples_dir, e) for e in epochs}
    rows = rows or list(range(len(per_epoch[epochs[0]])))
    fig, axes = plt.subplots(
        len(rows), len(epochs),
        figsize=(len(epochs) * cell, len(rows) * (cell + 0.25)), squeeze=False)
    for ri, panel_idx in enumerate(rows):
        for ci, e in enumerate(epochs):
            ax = axes[ri][ci]
            rec = per_epoch[e][panel_idx]
            ax.imshow(Image.open(rec["path"]))
            ax.set_xticks([])
            ax.set_yticks([])
            if ri == 0:
                ax.set_title(f"epoch {e}", fontsize=11)
            if ci == 0:
                label = textwrap.fill(
                    f"{panel_idx:02d} {short_label(rec['prompt'])}", 16)
                ax.set_ylabel(label, fontsize=8, rotation=0,
                              ha="right", va="center", labelpad=4)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare samples of all training epochs")
    ap.add_argument("--samples-dir", type=Path, default=Path("samples/v3"),
                    help="folder with one samples_cast_e<epoch> folder per epoch")
    ap.add_argument("--epochs", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--rows", type=int, nargs="+", default=None,
                    help="prompt numbers to show (default: all)")
    ap.add_argument("--out", type=Path, default=Path("figures/epoch_grid.png"))
    args = ap.parse_args()
    build_grid(args.samples_dir, args.epochs, args.rows, args.out)


if __name__ == "__main__":
    main()
