"""Caption whole strips with LLaVA 1.5: one short sentence per strip.

First captioning experiment; replaced by the per-panel captions of
`caption_strips_qwen2vl.py`.

Usage:
    python scripts/captioning/caption_strips_llava.py --limit 10
    python scripts/captioning/caption_strips_llava.py --resume
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoProcessor, LlavaForConditionalGeneration


ARCHIVE_ROOT = Path("data/raw/garfield_archive")
OUTPUT_CSV = Path("data/captions_strips.csv")

PROMPT = (
    "USER: <image>\n"
    "This is a Garfield comic strip. The main characters are:\n"
    "- Garfield: an orange cat (lazy, grumpy, loves food)\n"
    "- Jon Arbuckle: a human, Garfield's owner\n"
    "- Odie: a yellow dog with a long red tongue\n"
    "Describe what is visible in the strip in ONE concise sentence "
    "(maximum 30 words). Use the character names. "
    "List visible elements: characters, their actions, objects, setting. "
    "Do not describe panels separately, do not narrate.\n"
    "ASSISTANT:"
)

CLUSTERS = ["cluster_0", "cluster_1"]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collect_strips(archive_root: Path, clusters: list[str]) -> list[dict]:
    """All strip images of the given clusters."""
    strips = []
    for cluster in clusters:
        cluster_dir = archive_root / cluster
        if not cluster_dir.exists():
            print(f"Warning: {cluster_dir} not found, skipping")
            continue
        for path in sorted(cluster_dir.iterdir()):
            if path.suffix.lower() in {".gif", ".png", ".jpg", ".jpeg", ".webp"}:
                date = path.stem
                strips.append({
                    "date": date,
                    "cluster": cluster,
                    "strip_path": str(path.relative_to(archive_root.parent.parent)),
                    "abs_path": str(path),
                })
    return strips


def load_already_captioned(csv_path: Path) -> set[str]:
    """Strips that already have a caption in the output file."""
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


def caption_strips(
    archive_root: Path,
    output_csv: Path,
    clusters: list[str],
    prompt: str,
    model_name: str = "llava-hf/llava-1.5-7b-hf",
    batch_size: int = 4,
    max_new_tokens: int = 80,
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
        model = LlavaForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
    else:
        model = LlavaForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=torch.float32
        ).to(device)
    model.eval()
    print("Model loaded.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_csv.exists() or not resume
    mode = "a" if resume and output_csv.exists() else "w"

    with open(output_csv, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["date", "cluster", "strip_path", "caption"])
        if write_header:
            writer.writeheader()

        for batch_start in tqdm(range(0, len(strips), batch_size), desc="Captioning"):
            batch = strips[batch_start : batch_start + batch_size]

            images = []
            valid_entries = []
            for entry in batch:
                try:
                    img = open_strip(entry["abs_path"])
                    images.append(img)
                    valid_entries.append(entry)
                except Exception as e:
                    print(f"Warning: skipping {entry['abs_path']}: {e}")

            if not images:
                continue

            inputs = processor(
                images=images,
                text=[prompt] * len(images),
                return_tensors="pt",
                padding=True,
            ).to(device)

            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)

            full_texts = processor.batch_decode(outputs, skip_special_tokens=True)

            for entry, full_text in zip(valid_entries, full_texts):
                caption = full_text.split("ASSISTANT:")[-1].strip()
                writer.writerow({
                    "date": entry["date"],
                    "cluster": entry["cluster"],
                    "strip_path": entry["strip_path"],
                    "caption": caption,
                })

            f.flush()

    print(f"Done. Captions saved to {output_csv}")


def main():
    parser = argparse.ArgumentParser(description="Caption Garfield strips with LLaVA 1.5")
    parser.add_argument("--archive-root", type=str, default=str(ARCHIVE_ROOT))
    parser.add_argument("--output", type=str, default=str(OUTPUT_CSV))
    parser.add_argument("--clusters", nargs="+", default=CLUSTERS)
    parser.add_argument("--prompt", type=str, default=PROMPT)
    parser.add_argument("--model", type=str, default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=80)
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
