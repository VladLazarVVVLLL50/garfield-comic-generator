"""Caption whole strips with Qwen2-VL: one line per panel, with short dialogue quotes.

The output CSV contains the raw answer (`caption_raw`) and the same text on one line
(`caption`). It is the input of `scripts/dataset/build_strip_dataset.py`.

Usage:
    python scripts/captioning/caption_strips_qwen2vl.py --limit 10
    python scripts/captioning/caption_strips_qwen2vl.py --resume
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


ARCHIVE_ROOT = Path("data/raw/garfield_archive")
OUTPUT_CSV = Path("data/captions_strips_qwen.csv")

SYSTEM = (
    "You are a precise visual annotator for comic strips. "
    "You always follow the requested output format exactly, with no preamble."
)

PROMPT = (
    "This is a Garfield comic strip with three panels read left to right.\n"
    "Characters: Garfield (orange cat), Jon Arbuckle (human), Odie (yellow dog).\n"
    "For each panel, describe in 8-15 words: who is present, their facial "
    "expression, their action, and any key object. "
    "If a panel contains readable dialogue, quote a short snippet (<= 6 words).\n"
    "Output exactly three lines and nothing else, in this format:\n"
    "Panel 1: ...\n"
    "Panel 2: ...\n"
    "Panel 3: ..."
)

STYLE_ANCHOR = "a Garfield comic strip, three panels."

CLUSTERS = ["cluster_0", "cluster_1"]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collect_strips(archive_root: Path, clusters: list[str]) -> list[dict]:
    strips = []
    for cluster in clusters:
        cluster_dir = archive_root / cluster
        if not cluster_dir.exists():
            print(f"Warning: {cluster_dir} not found, skipping")
            continue
        for path in sorted(cluster_dir.iterdir()):
            if path.suffix.lower() in {".gif", ".png", ".jpg", ".jpeg", ".webp"}:
                strips.append({
                    "date": path.stem,
                    "cluster": cluster,
                    "strip_path": str(path.relative_to(archive_root.parent.parent)),
                    "abs_path": str(path),
                })
    return strips


def load_already_captioned(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    done = set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done.add(row["strip_path"])
    return done


def open_strip(path: str) -> Image.Image:
    img = Image.open(path)
    if getattr(img, "is_animated", False):
        img.seek(0)
    return img.convert("RGB")


def to_sd_caption(raw: str) -> str:
    """Join the panel lines into a single caption."""
    panels = re.findall(r"Panel\s*[123]\s*:\s*[^\n]+", raw)
    if not panels:
        flat = " ".join(line.strip() for line in raw.splitlines() if line.strip())
        return f"{STYLE_ANCHOR} {flat}".strip()
    cleaned = " ".join(p.strip() for p in panels)
    return f"{STYLE_ANCHOR} {cleaned}"


def caption_strips(
    archive_root: Path,
    output_csv: Path,
    clusters: list[str],
    prompt: str,
    model_name: str = "Qwen/Qwen2-VL-7B-Instruct",
    batch_size: int = 4,
    max_new_tokens: int = 200,
    limit: int | None = None,
    resume: bool = False,
):
    device = get_device()
    print(f"Device: {device}")

    strips = collect_strips(archive_root, clusters)
    print(f"Found {len(strips)} strips across {clusters}")

    if resume:
        done = load_already_captioned(output_csv)
        strips = [s for s in strips if s["strip_path"] not in done]
        print(f"Skipping {len(done)} already captioned, {len(strips)} remaining")

    if limit:
        strips = strips[:limit]
        print(f"Limited to {limit} strips")

    if not strips:
        print("Nothing to caption.")
        return

    print(f"Loading {model_name}...")
    processor = AutoProcessor.from_pretrained(model_name)
    if device.type == "cuda":
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=torch.float32
        ).to(device)
    model.eval()
    print("Model loaded.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not (resume and output_csv.exists())
    mode = "a" if resume and output_csv.exists() else "w"
    fieldnames = ["date", "cluster", "strip_path", "caption", "caption_raw"]

    with open(output_csv, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for batch_start in tqdm(range(0, len(strips), batch_size), desc="Captioning"):
            batch = strips[batch_start : batch_start + batch_size]

            images = []
            valid_entries = []
            for entry in batch:
                try:
                    images.append(open_strip(entry["abs_path"]))
                    valid_entries.append(entry)
                except Exception as e:
                    print(f"Warning: skipping {entry['abs_path']}: {e}")

            if not images:
                continue

            messages_list = [
                [
                    {"role": "system", "content": SYSTEM},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": prompt},
                        ],
                    },
                ]
                for _ in images
            ]
            texts = [
                processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                for m in messages_list
            ]

            inputs = processor(
                text=texts,
                images=images,
                padding=True,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )

            trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            raw_texts = processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            for entry, raw in zip(valid_entries, raw_texts):
                raw = raw.strip()
                writer.writerow({
                    "date": entry["date"],
                    "cluster": entry["cluster"],
                    "strip_path": entry["strip_path"],
                    "caption": to_sd_caption(raw),
                    "caption_raw": raw,
                })

            f.flush()

    print(f"Done. Captions saved to {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="Caption Garfield strips with Qwen2-VL")
    parser.add_argument("--archive-root", type=str, default=str(ARCHIVE_ROOT))
    parser.add_argument("--output", type=str, default=str(OUTPUT_CSV))
    parser.add_argument("--clusters", nargs="+", default=CLUSTERS)
    parser.add_argument("--prompt", type=str, default=PROMPT)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--limit", type=int, default=None, help="Caption only first N strips")
    parser.add_argument("--resume", action="store_true", help="Skip already captioned strips")
    parser.add_argument("--cluster", type=int, default=None, help="Only this cluster (0 or 1)")
    args = parser.parse_args()

    clusters = args.clusters
    if args.cluster is not None:
        clusters = [f"cluster_{args.cluster}"]

    caption_strips(
        archive_root=Path(args.archive_root),
        output_csv=Path(args.output),
        clusters=clusters,
        prompt=args.prompt,
        model_name=args.model,
        batch_size=args.batch_size,
        max_new_tokens=args.max_tokens,
        limit=args.limit,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
