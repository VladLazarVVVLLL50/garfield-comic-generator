"""Caption single panels with Qwen2-VL.

Captions made from whole strips lost part of the dialogue and assigned characters to the
wrong panel. This script captions every panel image on its own and asks for JSON with the
visible figures, the characters and their expressions, the dialogue and the action.

The final dataset uses `caption_panels_qwen3vl.py`, which has the same output format.

Usage:
    python scripts/captioning/caption_panels_qwen2vl.py --limit 20 --print
    python scripts/captioning/caption_panels_qwen2vl.py --resume
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from garfield_diffusion.data.caption_parser import (
    BUBBLE_TAG,
    MAX_VISUAL_WORDS,
    TRIGGER,
    cap_words,
    load_done,
    load_index,
    parse_output,
)

DATASET = Path("data/sdxl_panels")

SYSTEM = (
    "You are a precise visual annotator for comic panels. You transcribe text exactly "
    "as written, and you follow the requested output format with no preamble."
)

PROMPT = (
    "You are labelling ONE panel of a Garfield comic to build a text-to-image training caption. "
    "Look ONLY at this image and reason from what is actually DRAWN -- identify every character from the "
    "drawing, NEVER from the dialogue.\n"
    "Recurring cast, matched by how they are drawn:\n"
    "  Jon = a man with reddish-brown hair, Garfield's owner. He is the DEFAULT human -- almost every "
    "human in these strips is Jon; assume a man is Jon UNLESS clearly someone else (a costumed figure "
    "like Santa, or an unfamiliar stranger).\n"
    "  Liz = a woman with straight BLACK hair, Jon's girlfriend and Garfield's veterinarian. Map a woman "
    "to Liz ONLY if she has black hair AND is plainly that recurring vet/girlfriend.\n"
    "  Garfield = an orange cat with black stripes ; Arlene = a pink cat ; Odie = a yellow dog with brown "
    "ears ; Nermal = a small grey kitten ; Pooky = a teddy bear.\n"
    "  NON-CAST people also appear and must NOT be forced onto the cast: a one-off woman (a waitress, a "
    "stranger, Jon's mother) is NOT Liz; an extra man is just a stranger. Put such a person "
    "in `figures` (e.g. \"woman\") but do NOT add them to `characters`.\n"
    "  Many panels follow NO usual pattern: they may show a non-cast figure (Santa, a bird, a mouse), a "
    "generic CROWD (several plain cats are NOT Arlene/Nermal/Pooky), a character only inside a "
    "PICTURE/photo/TV, or no living thing at all. Do NOT complete the cast from memory -- name a cast "
    "member ONLY if you can point to that exact character drawn in THIS panel; otherwise characters is [].\n"
    "Return ONE JSON object and nothing else, with exactly these keys:\n"
    "  \"figures\": the living things you literally SEE drawn, by generic type (e.g. \"orange cat\", "
    "\"yellow dog\", \"man\", \"woman\"). This is your evidence -- list only a figure you can point to. "
    "Decide a human's sex from hair and features, not from their role or the dialogue.\n"
    "  \"characters\": for each visible figure mapped to the cast, an object {\"name\": <cast name>, "
    "\"expression\": <that character's facial expression and emotion, 2-5 words read from its face and "
    "body, e.g. happy, sad, annoyed, cunning, tired, smug, bored, surprised, deadpan>}. The "
    "expression is REQUIRED and important -- it carries the character's mood. An animal is never Jon or "
    "Liz; a human is never Garfield/Odie/Arlene. Map only figures you listed. NEVER add or rename a "
    "character from the dialogue: a name spoken in a bubble (e.g. \"Irma\") does NOT make a figure that "
    "person, and a profession mentioned in speech (a vet phone call) does NOT place that character on the "
    "panel. Use [] if none.\n"
    "  \"dialogue\": every speech-balloon and thought-bubble text, transcribed VERBATIM, one string "
    "per bubble in reading order. Use [] if there is no readable text.\n"
    "  \"action\": a SHORT phrase, max 14 words -- what the characters are DOING and, importantly, the "
    "OBJECTS they HOLD or USE and any distinctive props (phone, paper, lasagna, bowl, TV, book, sign...); "
    "name those before generic furniture. Do NOT describe expressions or restate the dialogue; "
    "no comic-style words.\n"
    "Example: {\"figures\": [\"orange cat\", \"man\"], \"characters\": [{\"name\": \"Garfield\", "
    "\"expression\": \"smug, half-lidded\"}, {\"name\": \"Jon\", \"expression\": \"annoyed, frowning\"}], "
    "\"dialogue\": [\"I'M STARVING!\"], \"action\": \"sitting at the kitchen table\"}"
)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    p = argparse.ArgumentParser(description="Caption single panels with Qwen2-VL")
    p.add_argument("--dataset", default=str(DATASET))
    p.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct",
                   help="captioning model")
    p.add_argument("--out-suffix", default=".recap",
                   help="output files: metadata<suffix>.jsonl and dialogue<suffix>.jsonl")
    p.add_argument("--batch-size", type=int, default=4, help="panels per batch")
    p.add_argument("--max-tokens", type=int, default=384,
                   help="maximum number of generated tokens")
    p.add_argument("--bubble-tag", default=BUBBLE_TAG,
                   help="tag added to the caption of panels with text (empty string: no tag)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only", default=None, help="comma-separated panel names, e.g. 1988-05-24_p1")
    p.add_argument("--only-file", default=None,
                   help="file with one panel name per line")
    p.add_argument("--resume", action="store_true", help="skip panels already in the output file")
    p.add_argument("--print", dest="show", action="store_true", help="print each panel's parsed result")
    args = p.parse_args()

    dataset = Path(args.dataset)
    only = set()
    if args.only:
        only |= {s.strip() for s in args.only.split(",") if s.strip()}
    if args.only_file:
        only |= {l.strip() for l in open(args.only_file, encoding="utf-8") if l.strip()}
    only = only or None
    rows = load_index(dataset, only, args.limit)

    meta_out = dataset / f"metadata{args.out_suffix}.jsonl"
    dlg_out = dataset / f"dialogue{args.out_suffix}.jsonl"
    if args.resume:
        done = load_done(meta_out)
        rows = [r for r in rows if r["file_name"] not in done]
        print(f"Resume: {len(done)} already done, {len(rows)} remaining")
    if not rows:
        print("Nothing to caption.")
        return

    device = get_device()
    print(f"Device: {device} | {len(rows)} panels | model={args.model}")
    processor = AutoProcessor.from_pretrained(args.model)
    if device.type == "cuda":
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto")
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            args.model, torch_dtype=torch.float32).to(device)
    model.eval()
    print("Model loaded.")

    mode = "a" if (args.resume and meta_out.exists()) else "w"
    mf = open(meta_out, mode, encoding="utf-8")
    df = open(dlg_out, mode, encoding="utf-8")
    n_flagged = 0

    for start in tqdm(range(0, len(rows), args.batch_size), desc="Captioning"):
        batch = rows[start:start + args.batch_size]
        images, valid = [], []
        for r in batch:
            try:
                images.append(Image.open(dataset / r["file_name"]).convert("RGB"))
                valid.append(r)
            except Exception as e:
                print(f"  skip {r['file_name']}: {e}")
        if not images:
            continue

        messages = [[{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
                    for _ in images]
        texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages]
        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
        raws = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)

        for r, raw in zip(valid, raws):
            chars, dialogue, scene, ok = parse_output(raw.strip())
            visual = cap_words(scene, MAX_VISUAL_WORDS)
            if not ok:
                n_flagged += 1
                print(f"  FLAG (no usable caption) {r['file_name']}: {raw[:120]!r}")
            caption = f"{TRIGGER}, {visual}"
            if dialogue and args.bubble_tag:
                caption += f", {args.bubble_tag}"
            mf.write(json.dumps({
                "file_name": r["file_name"], "text": caption, "visual": visual,
                "dialogue": dialogue, "characters": chars, "n_characters": len(chars),
                "panel": r["panel"], "cluster": r["cluster"], "date": r["date"],
                "parse_ok": ok,
            }) + "\n")
            df.write(json.dumps({
                "file_name": r["file_name"], "date": r["date"], "panel": r["panel"],
                "dialogue": dialogue, "characters": chars,
            }) + "\n")
            if args.show:
                print(f"  {r['file_name']}  chars={chars}\n     TEXT:     {caption!r}\n     DIALOGUE: {dialogue!r}")
        mf.flush()
        df.flush()

    mf.close()
    df.close()
    print(f"\nDone -> {meta_out}\n        {dlg_out}")
    if n_flagged:
        print(f"WARNING: {n_flagged} panel(s) had no usable caption (parse_ok=False).")


if __name__ == "__main__":
    main()