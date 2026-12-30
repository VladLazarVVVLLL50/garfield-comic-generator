"""Caption single panels with Qwen3-VL-8B. This script produced the final captions.

For each panel the model returns JSON with four fields: every visible figure, the known
characters among them with their expressions, the dialogue and the action. The figures
are listed first so that the model describes what it sees before naming anyone, and
people who are not part of the cast stay in that list.

Characters are described in text only. Adding reference images of the characters was
tested and did not improve the captions.

Expressions are mapped to the closed menu of
`garfield_diffusion.data.expression_taxonomy`.

Usage:
    python scripts/captioning/caption_panels_qwen3vl.py --limit 20 --all --print
    python scripts/captioning/caption_panels_qwen3vl.py --all --resume --out-suffix .full

    --num-shards N --shard I    split the dataset over N parallel jobs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from garfield_diffusion.data import caption_parser as rc
from garfield_diffusion.data.expression_taxonomy import EYES, MOUTH, snap_expression

# Placed at the end of the prompt, so that it does not interrupt the character rules.
EXPR_MENU = (
    "For EACH character, look at THAT character's OWN eyes and mouth (not another character's) and "
    "report the drawn shape as \"<eyes>, <mouth>\" -- never a mood word. "
    "EYES: " + ", ".join(EYES) + ". "
    "MOUTH: " + ", ".join(MOUTH) + " (angry = frown, scowl or gritted teeth; "
    "use hidden if that eye or mouth is not visible). "
    "Pick the closest one of each.\n"
)

DATASET = Path("data/sdxl_panels")
DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"

SYSTEM = (
    "You are a careful visual annotator for Garfield comic panels. Report only what is actually drawn "
    "in the panel. Reply with one JSON object and nothing else."
)

# Features that tell the characters apart.
ROSTER = (
    "The main cast, and how to tell them apart:\n"
    "- Garfield: a fat ORANGE cat (the star; almost always present)\n"
    "- Jon: a man with CURLY BROWN hair -- Garfield's owner\n"
    "- Liz: a woman with BLACK hair and RED lips -- Jon's girlfriend and Garfield's vet\n"
    "- Odie: a small YELLOW dog with long floppy BROWN ears\n"
    "- Arlene: a PINK cat with red lips\n"
    "- Nermal: a small GREY kitten\n"
)

# Names without descriptions, for comparison (--roster none).
NAMES_ONLY = "The named Garfield cast you may use: Garfield, Jon, Liz, Odie, Arlene, Nermal.\n"


def build_prompt(roster: str) -> str:
    """User prompt with the given description of the cast."""
    match_rule = (
        "2. \"characters\": from those figures, the ones that clearly match a cast member above, each as "
        "{\"name\": <cast name>, \"expression\": \"<eyes>, <mouth>\"}. Match by SPECIES FIRST, then COLOUR: "
        "a HUMAN can only be Jon or Liz (never a pet); a DOG can only be Odie; the CATS are Garfield "
        "(orange), Arlene (pink) and Nermal (grey kitten). Check EACH figure's own species and colour "
        "separately -- do not swap two characters. Garfield comics are full of non-cast people (waitresses, "
        "strangers, delivery men) and ordinary animals: when a figure does not clearly fit one cast member "
        "and its description (species, colour, etc.), keep it in \"figures\" and skip it here. Read names "
        "from the drawing only, never from the dialogue. Use [] if no cast member is clearly present.\n"
    )
    return (
        "Describe this Garfield comic panel.\n\n"
        f"{roster}\n"
        "Give ONE JSON object with exactly these four keys:\n"
        "1. \"figures\": every person, animal and teddy bear you can see, each as a short look -- type, "
        "colour and one distinctive detail (e.g. \"orange cat\", \"woman with brown hair\", \"yellow dog\").\n"
        f"{match_rule}"
        f"\n{EXPR_MENU}\n"
        "3. \"dialogue\": the text in each speech balloon and thought bubble, copied EXACTLY, one string "
        "per bubble in reading order. Use [] if there is no text.\n"
        "4. \"action\": a short phrase, at most 16 words -- the GESTURE or pose (pointing, leaning, "
        "arms crossed, hand on chin, lying down, tongue out), the OBJECTS they hold or use and distinctive "
        "props (phone, paper, lasagna, bowl, mug, TV, sign, teddy bear), and the SETTING named from what is "
        "actually drawn -- at a table or kitchen counter, watching TV, in bed, or outdoors (grass, sky, "
        "fence); if none is clearly visible, just say indoors. "
        "Name gestures and props before generic furniture; a lolling "
        "tongue is Odie's alone (Liz and Arlene have red LIPS, not a tongue) and is a POSE -- put it here, "
        "not in the expression. Do NOT put the eye/mouth expression here or repeat the dialogue.\n\n"
        "Example: {\"figures\": [\"orange cat\", \"man with big nose\"], \"characters\": [{\"name\": "
        "\"Garfield\", \"expression\": \"half-lidded, neutral\"}, {\"name\": \"Jon\", \"expression\": "
        "\"wide-eyed, angry\"}], \"dialogue\": [\"I'M STARVING!\"], \"action\": \"Jon pointing at "
        "Garfield, sitting at the kitchen table\"}"
    )


def build_inputs(processor, prompt: str, target_img):
    """Chat message with one image and the prompt."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text, [target_img]


def main():
    p = argparse.ArgumentParser(description="Caption single panels with Qwen3-VL")
    p.add_argument("--dataset", default=str(DATASET))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--roster", choices=["text", "none"], default="text",
                   help="text: names with descriptions (default); none: names only")
    p.add_argument("--only-file", default=None, help="file with one panel name per line (default: <dataset>/val100.txt)")
    p.add_argument("--only", default=None, help="comma-separated panel names")
    p.add_argument("--out-suffix", default=".qwen3val", help="output files: metadata<suffix>.jsonl and dialogue<suffix>.jsonl")
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--all", action="store_true",
                   help="caption the whole dataset")
    p.add_argument("--num-shards", type=int, default=1,
                   help="number of parallel jobs")
    p.add_argument("--shard", type=int, default=0, help="index of this job, starting at 0")
    p.add_argument("--print", dest="show", action="store_true")
    args = p.parse_args()

    dataset = Path(args.dataset)
    only = set()
    if args.only:
        only |= {s.strip() for s in args.only.split(",") if s.strip()}
    # Without --all, only the validation subset is captioned.
    only_file = args.only_file
    if only_file is None and not args.all and not args.only:
        only_file = dataset / "val100.txt"
    if only_file and Path(only_file).exists() and not args.only:
        only |= {l.strip() for l in open(only_file, encoding="utf-8") if l.strip()}
    rows = rc.load_index(dataset, only or None, args.limit)

    if args.num_shards > 1:
        if not (0 <= args.shard < args.num_shards):
            p.error(f"--shard must be in [0, {args.num_shards})")
        rows = rows[args.shard::args.num_shards]
        print(f"Shard {args.shard}/{args.num_shards}: {len(rows)} panels (of this shard)")

    meta_out = dataset / f"metadata{args.out_suffix}.jsonl"
    dlg_out = dataset / f"dialogue{args.out_suffix}.jsonl"
    if args.resume:
        done = rc.load_done(meta_out)
        rows = [r for r in rows if r["file_name"] not in done]
        print(f"Resume: {len(done)} done, {len(rows)} remaining")
    if not rows:
        print("Nothing to caption.")
        return

    prompt = build_prompt(ROSTER if args.roster == "text" else NAMES_ONLY)
    device = rc.get_device()
    print(f"Device: {device} | {len(rows)} panels | model={args.model} | roster={args.roster}")
    processor = AutoProcessor.from_pretrained(args.model)
    if device.type == "cuda":
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto")
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.float32).to(device)
    model.eval()
    print("Model loaded.")

    mode = "a" if (args.resume and meta_out.exists()) else "w"
    mf = open(meta_out, mode, encoding="utf-8")
    df = open(dlg_out, mode, encoding="utf-8")
    n_flagged = 0

    for r in tqdm(rows, desc=f"Captioning (roster={args.roster})"):
        try:
            target = Image.open(dataset / r["file_name"]).convert("RGB")
        except Exception as e:
            print(f"  skip {r['file_name']}: {e}")
            continue
        text, images = build_inputs(processor, prompt, target)
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=False)
        trimmed = gen[0][inputs.input_ids.shape[1]:]
        raw = processor.batch_decode([trimmed], skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)[0]

        chars, dialogue, scene, ok = rc.parse_output(raw.strip(), expr_fn=snap_expression)
        visual = rc.cap_words(scene, rc.MAX_VISUAL_WORDS)
        if not ok:
            n_flagged += 1
            print(f"  FLAG (no usable caption) {r['file_name']}: {raw[:120]!r}")
        caption = f"{rc.TRIGGER}, {visual}"
        if dialogue and rc.BUBBLE_TAG:
            caption += f", {rc.BUBBLE_TAG}"
        mf.write(json.dumps({
            "file_name": r["file_name"], "text": caption, "visual": visual,
            "dialogue": dialogue, "characters": chars, "n_characters": len(chars),
            "panel": r["panel"], "cluster": r["cluster"], "date": r["date"], "parse_ok": ok,
        }) + "\n")
        df.write(json.dumps({
            "file_name": r["file_name"], "date": r["date"], "panel": r["panel"],
            "dialogue": dialogue, "characters": chars,
        }) + "\n")
        if args.show:
            print(f"  {r['file_name']}  chars={chars}\n     TEXT: {caption!r}\n     DLG:  {dialogue!r}")
        mf.flush()
        df.flush()

    mf.close()
    df.close()
    print(f"\nDone -> {meta_out}\n        {dlg_out}")
    if n_flagged:
        print(f"WARNING: {n_flagged} panel(s) had no usable caption (parse_ok=False).")


if __name__ == "__main__":
    main()
