"""Build the whole-strip dataset used to fine-tune Stable Diffusion 1.5.

Every strip becomes one 1088x320 image with two captions made from the output of the
captioning model: a visual one, in which dialogue is replaced by "speech bubble", and
a full one, in which the dialogue is kept.

Output (default data/sd_dataset/):
    images/<date>.png
    metadata.jsonl   {file_name, text, text_full, cluster, date}
    dialogue.jsonl   {file_name, date, panels: [text, text, text]}

Usage:
    python scripts/dataset/build_strip_dataset.py --dry-run --limit 6
    python scripts/dataset/build_strip_dataset.py
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from PIL import Image


# Start of every caption; used at inference to select the fine-tuned style.
DEFAULT_TRIGGER = "grfld comic strip"

# "Panel N: ..." up to the next panel or the end of the text
PANEL_RE = re.compile(
    r"Panel\s*([123])\s*:\s*(.+?)(?=\s*Panel\s*[123]\s*:|$)",
    re.IGNORECASE | re.DOTALL,
)
# Dialogue appears between double quotes.
QUOTE_RE = re.compile(r'"[^"]*"')

# Removing a quote can leave fragments such as "is written on the wall"; sentences
# that start like this are dropped.
SPEECH_STUB_RE = re.compile(
    r"^(is|are|was|were)\s+(spoken|said|written|reads?|thinking|thought|"
    r"shouted|whispered|yelled|asked|exclaimed|heard|printed)\b",
    re.IGNORECASE,
)

# A shortened caption should not end with one of these words.
TRAILING_STOPWORDS = {
    "and", "or", "but", "are", "is", "was", "were", "be", "the", "a", "an",
    "to", "of", "with", "in", "on", "at", "his", "her", "their", "as", "for",
}

csv.field_size_limit(10**7)


def est_clip_tokens(text: str) -> int:
    """Rough number of CLIP tokens, without loading the tokenizer."""
    return round(len(text.split()) * 1.35) + 2


def open_strip(path: Path) -> Image.Image:
    """Open an image (first frame if it's an animated GIF) as RGB."""
    img = Image.open(path)
    if getattr(img, "is_animated", False):
        img.seek(0)
    return img.convert("RGB")


def fit_pad(img: Image.Image, width: int, height: int,
            bg=(255, 255, 255)) -> Image.Image:
    """Resize to fit width x height without distortion and center on a plain background."""
    w, h = img.size
    scale = min(width / w, height / h)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (width, height), bg)
    canvas.paste(resized, ((width - new_w) // 2, (height - new_h) // 2))
    return canvas


def clean_visual(visual: str) -> str:
    """Remove sentence fragments left after deleting the dialogue and fix the spacing."""
    chunks = [c.strip() for c in re.split(r"(?<=[.!?])\s+|\.\s*", visual)]
    kept = [c for c in chunks if c and not SPEECH_STUB_RE.match(c)]
    out = ". ".join(kept)
    out = re.sub(r"\s+", " ", out)
    out = re.sub(r"\s+([.,!?])", r"\1", out)
    return out.strip(" .,;:-")


def split_panel(text: str) -> tuple[str, str]:
    """Split the text of one panel into (visual description, dialogue)."""
    text = " ".join(text.split())
    dialogue = " ".join(m.group(0).strip('"').strip()
                        for m in QUOTE_RE.finditer(text)).strip()
    visual = clean_visual(QUOTE_RE.sub("", text))
    return visual, dialogue


def cap_words(s: str, n: int) -> str:
    """Keep at most `n` words, without ending on a stopword."""
    words = s.split()
    if len(words) <= n:
        return s
    words = words[:n]
    while words and words[-1].lower().strip(",.;:") in TRAILING_STOPWORDS:
        words.pop()
    return " ".join(words)


def parse_caption(caption_raw: str, fallback_caption: str):
    """Parse a model caption into [(panel number, visual description, dialogue)].

    If the "Panel N:" markers are missing, the whole caption is returned as panel 0.
    """
    panels = []
    for m in PANEL_RE.finditer(caption_raw or ""):
        idx = int(m.group(1))
        visual, dialogue = split_panel(m.group(2))
        panels.append((idx, visual, dialogue))

    if not panels:
        visual, dialogue = split_panel(fallback_caption or "")
        visual = re.sub(r"^a Garfield comic strip,?\s*three panels\.?\s*",
                        "", visual, flags=re.IGNORECASE)
        panels = [(0, visual, dialogue)]
    return panels


def build_prompts(panels, trigger: str, max_panel_words: int):
    """Build the visual and the full caption.

        visual: "<trigger>. Panel 1: <description>, speech bubble. Panel 2: ..."
        full:   '<trigger>. Panel 1: <description>. "<dialogue>". Panel 2: ...'
    """
    vis_parts, full_parts = [], []
    for idx, visual, dialogue in panels:
        v = cap_words(visual, max_panel_words)
        label = f"Panel {idx}: " if idx else ""
        marker = ", speech bubble" if dialogue else ""
        vis_parts.append(f"{label}{v}{marker}.")
        if dialogue:
            full_parts.append(f'{label}{v}. "{dialogue}".')
        else:
            full_parts.append(f"{label}{v}.")

    prompt_visual = f"{trigger}. " + " ".join(vis_parts)
    prompt_full = f"{trigger}. " + " ".join(full_parts)
    return prompt_visual.strip(), prompt_full.strip()


def iter_rows(captions_csv: Path, clusters: set[str] | None):
    with open(captions_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if clusters and row["cluster"] not in clusters:
                continue
            yield row


def main():
    p = argparse.ArgumentParser(description="Build the whole-strip dataset")
    p.add_argument("--captions", default="data/captions_strips_qwen.csv")
    p.add_argument("--data-root", default="data",
                   help="folder that contains the strip paths of the captions file")
    p.add_argument("--out-dir", default="data/sd_dataset")
    p.add_argument("--cluster", action="append", default=None,
                   help="use only this cluster; repeatable (default: all)")
    p.add_argument("--width", type=int, default=1088)
    p.add_argument("--height", type=int, default=320)
    p.add_argument("--trigger", default=DEFAULT_TRIGGER)
    p.add_argument("--max-panel-words", type=int, default=15,
                   help="maximum number of words per panel")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="print the captions, write nothing")
    p.add_argument("--overwrite", action="store_true",
                   help="write images that already exist again")
    args = p.parse_args()

    captions_csv = Path(args.captions)
    if not captions_csv.exists():
        sys.exit(f"captions file not found: {captions_csv}")

    clusters = set(args.cluster) if args.cluster else None
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"

    rows = list(iter_rows(captions_csv, clusters))
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} strips to process "
          f"(clusters={clusters or 'all'}, bucket={args.width}x{args.height})")

    if args.dry_run:
        tok_visual, tok_full = [], []
        for row in rows:
            panels = parse_caption(row["caption_raw"], row["caption"])
            pv, pf = build_prompts(panels, args.trigger, args.max_panel_words)
            tok_visual.append(est_clip_tokens(pv))
            tok_full.append(est_clip_tokens(pf))
            src = Path(args.data_root) / row["strip_path"]
            try:
                size = open_strip(src).size
            except Exception:
                size = "??"
            print("\n" + "=" * 78)
            print(f"{row['date']}  [{row['cluster']}]  src={size} -> "
                  f"{args.width}x{args.height}")
            for idx, vis, dlg in panels:
                print(f"  P{idx}: visual={vis!r}")
                print(f"      dialogue={dlg!r}")
            print(f"  VISUAL prompt (~{est_clip_tokens(pv)} tok): {pv}")
            print(f"  FULL   prompt (~{est_clip_tokens(pf)} tok): {pf}")
        n = len(tok_visual)
        over = sum(t > 77 for t in tok_visual)
        print("\n" + "-" * 78)
        print(f"visual prompt tokens: avg {sum(tok_visual)/n:.0f}, "
              f"max {max(tok_visual)}, over-77: {over}/{n}")
        print(f"full   prompt tokens: avg {sum(tok_full)/n:.0f}, "
              f"max {max(tok_full)}, over-77: {sum(t>77 for t in tok_full)}/{n}")
        print("(dry run — nothing written)")
        return

    img_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.jsonl"
    dlg_path = out_dir / "dialogue.jsonl"

    written = skipped = failed = 0
    with open(meta_path, "w", encoding="utf-8") as meta_f, \
         open(dlg_path, "w", encoding="utf-8") as dlg_f:
        for i, row in enumerate(rows):
            src = Path(args.data_root) / row["strip_path"]
            out_name = f"images/{row['date']}.png"
            out_path = out_dir / out_name

            try:
                if args.overwrite or not out_path.exists():
                    img = fit_pad(open_strip(src), args.width, args.height)
                    img.save(out_path)
                else:
                    skipped += 1
            except Exception as e:
                print(f"  skip {src}: {e}")
                failed += 1
                continue

            panels = parse_caption(row["caption_raw"], row["caption"])
            pv, pf = build_prompts(panels, args.trigger, args.max_panel_words)
            dlgs = [d for _, _, d in panels]
            dlgs = (dlgs + ["", "", ""])[:3]

            meta_f.write(json.dumps({
                "file_name": out_name,
                "text": pv,
                "text_full": pf,
                "cluster": row["cluster"],
                "date": row["date"],
            }) + "\n")
            dlg_f.write(json.dumps({
                "file_name": out_name,
                "date": row["date"],
                "panels": dlgs,
            }) + "\n")
            written += 1

            if (i + 1) % 500 == 0:
                print(f"  ...{i + 1}/{len(rows)}")

    print(f"done: {written} written, {skipped} skipped (existing), "
          f"{failed} failed")
    print(f"  images   -> {img_dir}")
    print(f"  metadata -> {meta_path}")
    print(f"  dialogue -> {dlg_path}")


if __name__ == "__main__":
    main()
