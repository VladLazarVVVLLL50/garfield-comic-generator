"""Figure that compares strips with and without Consistent Self-Attention.

Reads the images written by `garfield_diffusion.cli.sample_strip` and the YAML file they
were made from. In "compare" mode each strip has two rows, generated from the same
starting noise: independent panels on top, shared attention below. In "single" mode only
one of the two versions is shown.

Usage:
    python scripts/figures/consistency_demo.py \
        --strips configs/prompts/strips_thesis.yaml \
        --img-dir samples/strips_thesis_demo \
        --out figures/csa_demo_compare.png
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from PIL import Image


def panel_caption(panel, wrap=46):
    """Expressions of the characters and the scene of one panel."""
    who = "    ".join(f"{name}: {expr}" for name, expr in panel["chars"].items())
    body = f"{who}\n{panel['scene']}"
    return "\n".join(textwrap.fill(line, wrap) for line in body.split("\n"))


def identity_label(strip, wrap=24):
    """Character descriptions shared by all panels of the strip."""
    ids = "\n".join(f"{n}: {d}" for n, d in strip["cast"].items())
    return "\n".join(textwrap.fill(line, wrap) for line in ids.split("\n"))


def _blank(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def _show(ax, img_dir, name, kind, c):
    path = img_dir / f"{name}_{kind}_p{c}.png"
    if path.exists():
        ax.imshow(Image.open(path).convert("RGB"))
    else:
        ax.text(0.5, 0.5, f"missing\n{path.name}", ha="center", va="center",
                fontsize=8, color="crimson")


def build_compare(strips, img_dir, out):
    n_cols = max(len(s["panels"]) for s in strips)
    n_rows = 2 * len(strips)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(3.4 * n_cols + 2.0, 3.7 * n_rows))
    axes = axes.reshape(n_rows, n_cols)
    fig.suptitle("Consistent Self-Attention — same starting noise, baseline vs CSA\n"
                 "(SDXL LoRA v3/epoch_5 + StoryDiffusion)", fontsize=14, y=0.997)

    for s, strip in enumerate(strips):
        base_r, cons_r = 2 * s, 2 * s + 1
        for c in range(n_cols):
            for r, kind in ((base_r, "baseline"), (cons_r, "consistent")):
                ax = axes[r][c]
                _blank(ax)
                if c < len(strip["panels"]):
                    _show(ax, img_dir, strip["name"], kind, c)
                else:
                    ax.axis("off")
            if c < len(strip["panels"]):
                axes[cons_r][c].set_xlabel(panel_caption(strip["panels"][c]),
                                           fontsize=8, labelpad=6, linespacing=1.3)
        axes[base_r][0].set_ylabel(f"{strip['name']}\n\n{identity_label(strip)}",
                                   fontsize=9, rotation=0, ha="right", va="center",
                                   labelpad=14, fontweight="bold")
        axes[base_r][-1].text(1.01, 0.5, "same-noise\nbaseline", transform=axes[base_r][-1].transAxes,
                              fontsize=8, color="dimgray", rotation=270, va="center", ha="left")
        axes[cons_r][-1].text(1.01, 0.5, "CSA\nconsistent", transform=axes[cons_r][-1].transAxes,
                              fontsize=8, color="seagreen", rotation=270, va="center", ha="left",
                              fontweight="bold")
    fig.tight_layout(rect=[0.05, 0, 0.98, 0.985])
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"wrote {out}  (compare: {len(strips)} strips, baseline vs consistent)")


def build_single(strips, img_dir, out, kind):
    n_cols = max(len(s["panels"]) for s in strips)
    fig, axes = plt.subplots(len(strips), n_cols,
                             figsize=(3.4 * n_cols + 1.6, 4.1 * len(strips)))
    axes = axes.reshape(len(strips), n_cols)
    fig.suptitle(f"Consistent Self-Attention — {kind} strips "
                 "(SDXL LoRA v3/epoch_5 + CSA)", fontsize=14, y=0.995)
    for r, strip in enumerate(strips):
        for c in range(n_cols):
            ax = axes[r][c]
            _blank(ax)
            if c < len(strip["panels"]):
                _show(ax, img_dir, strip["name"], kind, c)
                ax.set_xlabel(panel_caption(strip["panels"][c]), fontsize=8,
                              labelpad=6, linespacing=1.3)
            else:
                ax.axis("off")
        axes[r][0].set_ylabel(f"{strip['name']}\n\n{identity_label(strip)}",
                              fontsize=9, rotation=0, ha="right", va="center",
                              labelpad=14, fontweight="bold")
    fig.tight_layout(rect=[0.05, 0, 1, 0.98])
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"wrote {out}  (single: {len(strips)} strips, kind={kind})")


def main():
    ap = argparse.ArgumentParser(description="Compare strips with and without Consistent Self-Attention")
    ap.add_argument("--strips", default="configs/prompts/strips_thesis.yaml")
    ap.add_argument("--img-dir", default="samples/strips_thesis_demo")
    ap.add_argument("--out", default="figures/csa_demo_compare.png")
    ap.add_argument("--mode", choices=["compare", "single"], default="compare")
    ap.add_argument("--kind", choices=["consistent", "baseline"], default="consistent",
                    help="version shown in single mode")
    ap.add_argument("--only", default=None, help="comma-separated strip names to include")
    args = ap.parse_args()

    strips = yaml.safe_load(open(args.strips))
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        strips = [s for s in strips if s["name"] in keep]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "compare":
        build_compare(strips, Path(args.img_dir), args.out)
    else:
        build_single(strips, Path(args.img_dir), args.out, args.kind)


if __name__ == "__main__":
    main()
