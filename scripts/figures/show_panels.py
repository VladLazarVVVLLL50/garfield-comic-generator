"""Show dataset panels together with their captions.

Usage:
    python scripts/figures/show_panels.py --n 9 --seed 0
    python scripts/figures/show_panels.py --character arlene,liz
    python scripts/figures/show_panels.py --only 1988-05-24_p1,2022-09-07_p3
"""
from __future__ import annotations

import argparse
import json
import random
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

DATASET = Path("data/sdxl_panels")


def load_rows(meta_path: Path) -> list[dict]:
    return [json.loads(l) for l in open(meta_path, encoding="utf-8") if l.strip()]


def caption_block(row: dict, width: int = 48) -> str:
    """Text shown under a panel: characters, caption and dialogue."""
    chars = row.get("characters") or []
    dialogue = (row.get("dialogue") or "").strip()
    text = row.get("text") or row.get("visual") or ""
    lines = [f"[{', '.join(chars) if chars else '-'}]"]
    lines += textwrap.wrap(text, width)
    if dialogue:
        lines.append("")
        lines += textwrap.wrap(f'“{dialogue}”', width)
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Show dataset panels with their captions")
    p.add_argument("--dataset", default=str(DATASET))
    p.add_argument("--metadata", default=None,
                   help="caption file (default: metadata.full.jsonl, or metadata.jsonl if missing)")
    p.add_argument("--n", type=int, default=9, help="number of random panels")
    p.add_argument("--cols", type=int, default=3)
    p.add_argument("--seed", type=int, default=None, help="seed of the random selection")
    p.add_argument("--only", default=None,
                   help="comma-separated panel names, instead of random panels")
    p.add_argument("--only-file", default=None,
                   help="file with one panel name per line")
    p.add_argument("--character", default=None,
                   help="only panels with one of these characters (comma-separated)")
    p.add_argument("--save", default="panel_preview.png", help="output image path")
    p.add_argument("--per-page", type=int, default=None,
                   help="write pages of N panels: <save>_p1.png, <save>_p2.png, ...")
    p.add_argument("--no-show", action="store_true", help="only save the image")
    args = p.parse_args()

    dataset = Path(args.dataset)
    meta_path = Path(args.metadata) if args.metadata else dataset / "metadata.full.jsonl"
    if not meta_path.exists():
        fallback = dataset / "metadata.jsonl"
        print(f"{meta_path} not found, using {fallback}")
        meta_path = fallback
    rows = load_rows(meta_path)

    if args.only or args.only_file:
        wanted = [s.strip() for s in args.only.split(",")] if args.only else []
        if args.only_file:
            wanted += [l.strip() for l in open(args.only_file, encoding="utf-8") if l.strip()]
        by_stem = {Path(r["file_name"]).stem: r for r in rows}
        missing = [s for s in wanted if s not in by_stem]
        if missing:
            print(f"{len(missing)} not in {meta_path.name} (e.g. {', '.join(missing[:5])})")
        picked = [by_stem[s] for s in wanted if s in by_stem]
    else:
        if args.character:
            wanted = {c.strip().lower() for c in args.character.split(",")}
            rows = [r for r in rows if wanted & {c.lower() for c in (r.get("characters") or [])}]
            print(f"{len(rows)} panels tagged with {sorted(wanted)}")
        if not rows:
            print("No panels matched.")
            return
        if args.seed is not None:
            random.seed(args.seed)
        picked = random.sample(rows, min(args.n, len(rows)))

    if not picked:
        print("Nothing to show.")
        return

    def render(chunk, save_path):
        cols = min(args.cols, len(chunk))
        nrows = (len(chunk) + cols - 1) // cols
        fig, axes = plt.subplots(nrows, cols, figsize=(cols * 4.2, nrows * 4.6))
        axes = [axes] if len(chunk) == 1 else axes.ravel()
        for ax, row in zip(axes, chunk):
            img_path = dataset / row["file_name"]
            try:
                ax.imshow(Image.open(img_path).convert("RGB"))
            except Exception as e:
                ax.text(0.5, 0.5, f"missing image\n{e}", ha="center", va="center")
            ax.set_title(Path(row["file_name"]).stem, fontsize=9)
            ax.set_xlabel(caption_block(row), fontsize=8, loc="left", wrap=True)
            ax.set_xticks([])
            ax.set_yticks([])
            print(f"\n{Path(row['file_name']).stem}  chars={row.get('characters')}")
            print(f"  TEXT:     {row.get('text')!r}")
            print(f"  DIALOGUE: {(row.get('dialogue') or '')!r}")
        for ax in axes[len(chunk):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"\nSaved -> {save_path}  ({len(chunk)} panels from {meta_path.name})")

    per = args.per_page if args.per_page else len(picked)
    if len(picked) <= per:
        render(picked, args.save)
    else:
        stem, ext = (args.save.rsplit(".", 1) + ["png"])[:2]
        for i in range(0, len(picked), per):
            render(picked[i:i + per], f"{stem}_p{i // per + 1}.{ext}")
    if not args.no_show:
        try:
            plt.show()
        except Exception:
            pass


if __name__ == "__main__":
    main()
