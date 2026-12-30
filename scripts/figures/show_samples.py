"""Show generated panels together with their prompts.

Reads a folder written by `garfield_diffusion.cli.sample_sdxl_lora`
(panel_*.png and prompts.json).

Usage:
    python scripts/figures/show_samples.py --dir outputs/garfield_sdxl_lora_v3/samples
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

DEFAULT_DIR = Path("outputs/garfield_sdxl_lora_v3/samples")


def load_records(samples_dir: Path) -> list[dict]:
    """[{file, prompt}, ...] from prompts.json, or all panels without prompts."""
    sidecar = samples_dir / "prompts.json"
    if sidecar.exists():
        records = json.loads(sidecar.read_text(encoding="utf-8"))
        return [r for r in records if (samples_dir / r["file"]).exists()]
    print(f"No prompts.json in {samples_dir} -- showing images without captions.")
    return [{"file": p.name, "prompt": ""} for p in sorted(samples_dir.glob("panel_*.png"))]


def main():
    p = argparse.ArgumentParser(description="Show generated panels with their prompts")
    p.add_argument("--dir", default=str(DEFAULT_DIR), help="folder with panel_*.png and prompts.json")
    p.add_argument("--cols", type=int, default=3)
    p.add_argument("--width", type=int, default=48, help="characters per caption line")
    p.add_argument("--save", default="samples_preview.png", help="output image path")
    p.add_argument("--per-page", type=int, default=None,
                   help="write pages of N panels: <save>_p1.png, <save>_p2.png, ...")
    p.add_argument("--no-show", action="store_true", help="only save the image")
    args = p.parse_args()

    samples_dir = Path(args.dir)
    if not samples_dir.exists():
        print(f"{samples_dir} not found.")
        return
    records = load_records(samples_dir)
    if not records:
        print(f"No panel_*.png in {samples_dir}.")
        return

    def render(chunk, save_path):
        cols = min(args.cols, len(chunk))
        nrows = (len(chunk) + cols - 1) // cols
        fig, axes = plt.subplots(nrows, cols, figsize=(cols * 4.2, nrows * 4.8))
        axes = [axes] if len(chunk) == 1 else axes.ravel()
        for ax, rec in zip(axes, chunk):
            try:
                ax.imshow(Image.open(samples_dir / rec["file"]).convert("RGB"))
            except Exception as e:
                ax.text(0.5, 0.5, f"missing image\n{e}", ha="center", va="center")
            ax.set_title(Path(rec["file"]).stem, fontsize=9)
            ax.set_xlabel("\n".join(textwrap.wrap(rec["prompt"], args.width)), fontsize=8, loc="left")
            ax.set_xticks([])
            ax.set_yticks([])
            print(f"\n{rec['file']}: {rec['prompt']!r}")
        for ax in axes[len(chunk):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"\nSaved -> {save_path}  ({len(chunk)} panels from {samples_dir})")

    per = args.per_page if args.per_page else len(records)
    if len(records) <= per:
        render(records, args.save)
    else:
        stem, ext = (args.save.rsplit(".", 1) + ["png"])[:2]
        for i in range(0, len(records), per):
            render(records[i:i + per], f"{stem}_p{i // per + 1}.{ext}")
    if not args.no_show:
        try:
            plt.show()
        except Exception:
            pass


if __name__ == "__main__":
    main()
