"""Build the panel dataset used to fine-tune SDXL.

Every three-panel strip is cut into three square images. File names, panel numbers and
dates are fixed here; the captions written by this script come from the strip captions
and are replaced later by `scripts/captioning/caption_panels_qwen3vl.py`.

Output (default data/sdxl_panels/):
    images/<date>_p<1-3>.png
    metadata.jsonl   {file_name, text, visual, dialogue, characters, n_characters,
                      panel, cluster, date}
    dialogue.jsonl   {file_name, date, panel, dialogue, characters}

Usage:
    python scripts/dataset/build_panel_dataset.py --dry-run --limit 8
    python scripts/dataset/build_panel_dataset.py --size 768
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

import build_strip_dataset as bsd

# Trigger word. "comic strip" is avoided because SDXL answers it with several panels.
DEFAULT_TRIGGER = "grfld"

CHARACTERS = {
    "garfield": "Garfield", "jon": "Jon", "odie": "Odie", "arlene": "Arlene",
    "nermal": "Nermal", "pooky": "Pooky", "liz": "Liz",
}


def detect_characters(text: str) -> list[str]:
    """Names of the characters mentioned in a description."""
    t = (text or "").lower()
    return [name for key, name in CHARACTERS.items() if key in t]


def slice_panels(img: Image.Image, n: int) -> list[Image.Image]:
    """Cut a strip into `n` panels of equal width."""
    w, h = img.size
    edges = [round(i * w / n) for i in range(n + 1)]
    return [img.crop((edges[i], 0, edges[i + 1], h)) for i in range(n)]


def locate_strip(row: dict, source: str, data_root: Path, strips_dir: Path) -> Path:
    """Path of the strip image of a caption row."""
    if source == "raw":
        return data_root / row["strip_path"]
    return strips_dir / f"{row['date']}.png"


def main():
    p = argparse.ArgumentParser(description="Build the panel dataset")
    p.add_argument("--captions", default="data/captions_strips_qwen.csv")
    p.add_argument("--source", choices=["strips", "raw"], default="strips",
                   help="cut the images of the strip dataset (default) or the original files")
    p.add_argument("--data-root", default="data", help="folder that contains the original files (--source raw)")
    p.add_argument("--strips-dir", default="data/sd_dataset/images",
                   help="folder with the images of the strip dataset (--source strips)")
    p.add_argument("--out-dir", default="data/sdxl_panels")
    p.add_argument("--cluster", action="append", default=None,
                   help="use only this cluster; repeatable (default: all)")
    p.add_argument("--panels", type=int, default=3, help="panels per strip")
    p.add_argument("--size", type=int, default=1024, help="panel side in pixels")
    p.add_argument("--trigger", default=DEFAULT_TRIGGER)
    p.add_argument("--max-panel-words", type=int, default=40,
                   help="maximum number of words per caption")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="print the captions, write nothing")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    captions_csv = Path(args.captions)
    if not captions_csv.exists():
        sys.exit(f"captions file not found: {captions_csv}")

    clusters = set(args.cluster) if args.cluster else None
    data_root, strips_dir = Path(args.data_root), Path(args.strips_dir)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"

    rows = list(bsd.iter_rows(captions_csv, clusters))
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} strips (clusters={clusters or 'all'}, source={args.source}, "
          f"{args.panels} panels @ {args.size}^2)")

    written = skipped = missing = malformed = 0
    char_hist: dict[int, int] = {}   # characters per panel -> panels
    name_hist: dict[str, int] = {}   # character -> panels

    if not args.dry_run:
        img_dir.mkdir(parents=True, exist_ok=True)
        meta_f = open(out_dir / "metadata.jsonl", "w", encoding="utf-8")
        dlg_f = open(out_dir / "dialogue.jsonl", "w", encoding="utf-8")

    for i, row in enumerate(rows):
        panels = bsd.parse_caption(row["caption_raw"], row["caption"])
        if len(panels) != args.panels:
            malformed += 1
            continue

        src = locate_strip(row, args.source, data_root, strips_dir)
        try:
            strip_img = bsd.open_strip(src)
        except Exception:
            missing += 1
            continue
        crops = slice_panels(strip_img, args.panels)

        for (idx, visual, dialogue), crop in zip(panels, crops):
            chars = detect_characters(visual)
            char_hist[len(chars)] = char_hist.get(len(chars), 0) + 1
            for c in chars:
                name_hist[c] = name_hist.get(c, 0) + 1

            visual_capped = bsd.cap_words(visual, args.max_panel_words)
            text = f"{args.trigger}, {visual_capped}"
            file_name = f"images/{row['date']}_p{idx}.png"

            if args.dry_run:
                if i < 8:
                    print(f"  {row['date']} P{idx} [{','.join(chars) or '-'}] "
                          f"(~{bsd.est_clip_tokens(text)} tok): {text}")
                    print(f"      dialogue={dialogue!r}")
                continue

            out_path = out_dir / file_name
            if args.overwrite or not out_path.exists():
                bsd.fit_pad(crop, args.size, args.size).save(out_path)
            else:
                skipped += 1
            meta_f.write(json.dumps({
                "file_name": file_name, "text": text, "visual": visual_capped,
                "dialogue": dialogue, "characters": chars, "n_characters": len(chars),
                "panel": idx, "cluster": row["cluster"], "date": row["date"],
            }) + "\n")
            dlg_f.write(json.dumps({
                "file_name": file_name, "date": row["date"], "panel": idx,
                "dialogue": dialogue, "characters": chars,
            }) + "\n")
            written += 1

        if not args.dry_run and (i + 1) % 500 == 0:
            print(f"  ...{i + 1}/{len(rows)}  ({written} panels)")

    if not args.dry_run:
        meta_f.close()
        dlg_f.close()

    print("\n" + "-" * 70)
    print(f"strips: {len(rows)} | malformed(!= {args.panels} panels): {malformed} | "
          f"missing image: {missing}")
    print(f"panels written: {written}  (skipped existing: {skipped})")
    print("characters-per-panel:", dict(sorted(char_hist.items())))
    print("character frequency:", dict(sorted(name_hist.items(), key=lambda kv: -kv[1])))
    multi = sum(v for k, v in char_hist.items() if k >= 2)
    total = sum(char_hist.values()) or 1
    print(f"multi-character panels (>=2): {multi}/{total} ({100*multi/total:.0f}%)")
    if args.dry_run:
        print("(dry run -- nothing written)")
    else:
        print(f"  -> {out_dir}/  (images/, metadata.jsonl, dialogue.jsonl)")


if __name__ == "__main__":
    main()
