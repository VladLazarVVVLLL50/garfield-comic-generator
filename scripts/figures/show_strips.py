"""Show generated strips together with the prompt of every panel.

Reads a folder written by `garfield_diffusion.cli.sample_strip` and saves one
<name>_overview.png per strip.

Usage:
    python scripts/figures/show_strips.py outputs/strips
    python scripts/figures/show_strips.py outputs/strips --strip fence --with-baseline
"""
from __future__ import annotations

import argparse
import json
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

FILE_RE = re.compile(r"(.+)_consistent_p(\d+)\.png")


def caption_lines(prompt: str, width: int = 38) -> str:
    """One line per character with its expression, followed by the scene."""
    body = re.sub(r"^grfld,\s*", "", prompt)
    clauses = [c.strip() for c in body.split(";")]
    lines = []
    for c in clauses:
        m = re.match(r"(\w+), .*?, (?:looks|with) (.+)", c)
        if m:
            lines.append(f"{m.group(1)}: {m.group(2)}")
        else:
            lines.append(textwrap.fill(c, width))
    return "\n".join(lines)


def discover_strips(d: Path) -> dict[str, list[dict]]:
    """{strip name: [{idx, prompt}, ...]} from prompts.json."""
    records = json.loads((d / "prompts.json").read_text(encoding="utf-8"))
    strips: dict[str, list[dict]] = {}
    for r in records:
        m = FILE_RE.match(r["file"])
        if m:
            strips.setdefault(m.group(1), []).append(
                {"idx": int(m.group(2)), "prompt": r["prompt"]})
    for panels in strips.values():
        panels.sort(key=lambda p: p["idx"])
    return strips


def show_strip(d: Path, name: str, panels: list[dict], out_dir: Path,
               show: bool, with_baseline: bool) -> None:
    rows = [("consistent", "consistent")]
    if with_baseline and (d / f"{name}_baseline_p0.png").exists():
        rows.insert(0, ("baseline", "baseline"))
    n = len(panels)
    fig, axes = plt.subplots(len(rows), n,
                             figsize=(n * 3.4, len(rows) * 4.1), squeeze=False)
    for ri, (label, kind) in enumerate(rows):
        for ci, panel in enumerate(panels):
            ax = axes[ri][ci]
            ax.imshow(Image.open(d / f"{name}_{kind}_p{panel['idx']}.png"))
            ax.set_xticks([])
            ax.set_yticks([])
            if ci == 0 and len(rows) > 1:
                ax.set_ylabel(label, fontsize=11)
            if ri == len(rows) - 1:
                ax.set_xlabel(caption_lines(panel["prompt"]), fontsize=8,
                              loc="left")
    fig.suptitle(name, fontsize=15, fontweight="bold")
    fig.tight_layout()
    out = out_dir / f"{name}_overview.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved {out}")
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Show generated strips with their prompts")
    ap.add_argument("dir", nargs="?", default="outputs/strips",
                    help="folder written by sample_strip (default: outputs/strips)")
    ap.add_argument("--strip", default=None, help="show only the strip with this name")
    ap.add_argument("--out-dir", default=None,
                    help="output folder (default: the input folder)")
    ap.add_argument("--show", action="store_true", help="also open a window")
    ap.add_argument("--with-baseline", action="store_true",
                    help="also show the independently generated panels")
    args = ap.parse_args()

    d = Path(args.dir)
    out_dir = Path(args.out_dir) if args.out_dir else d
    out_dir.mkdir(parents=True, exist_ok=True)
    strips = discover_strips(d)
    if args.strip:
        strips = {k: v for k, v in strips.items() if k == args.strip}
        if not strips:
            raise SystemExit(f"no strip {args.strip!r} in {d}")
    print(f"{d}: {len(strips)} strip(s) -- {', '.join(strips)}")
    for name, panels in strips.items():
        show_strip(d, name, panels, out_dir, args.show, args.with_baseline)


if __name__ == "__main__":
    main()
