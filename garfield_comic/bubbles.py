"""Add dialogue to generated panels.

The image model draws panels without text; the dialogue is added here so that it is
always readable. As in the original comic, animals get thought bubbles and people get
speech bubbles.

The speaker is located with CLIPSeg, a text-guided segmentation model, by searching
the finished panel for a short description such as "an orange cat". The peak of the
resulting map is where the tail of the bubble points. Without CLIPSeg, characters are
assumed to stand in evenly spaced columns.

Usage:
    python -m garfield_comic.bubbles --schema comic.json \
        --images-dir outputs/strips --out-dir outputs/comics
    python -m garfield_comic.bubbles --self-test
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BALLOON_KIND = {
    "Garfield": "thought", "Odie": "thought", "Arlene": "thought", "Nermal": "thought",
    "Jon": "speech", "Liz": "speech",
}
# CLIPSeg works best with short descriptions.
SPECIES = {
    "Garfield": "an orange cat", "Odie": "a yellow dog", "Nermal": "a grey kitten",
    "Arlene": "a pink cat", "Jon": "a man", "Liz": "a woman",
}

WHITE, BLACK = (255, 255, 255), (0, 0, 0)
DEFAULT_FONT = Path(__file__).resolve().parents[1] / "assets/fonts/DejaVuSans.ttf"


def load_font(path: str | None, size: int) -> ImageFont.FreeTypeFont:
    """Load `path`, or the first available fallback font."""
    candidates = [path] if path else []
    candidates += ["/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
                   str(DEFAULT_FONT)]
    for c in candidates:
        if c and Path(c).exists():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


def wrap_text(draw, text, font, max_w):
    """Wrap upper-cased text to `max_w` pixels; returns (lines, width, height)."""
    words, lines, cur = text.upper().split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    asc, desc = font.getmetrics()
    lh = asc + desc
    width = max((draw.textlength(l, font=font) for l in lines), default=0)
    return lines, int(width), lh * len(lines)


def _draw_text(draw, box, lines, font):
    x0, y0, x1, y1 = box
    asc, desc = font.getmetrics()
    lh = asc + desc
    cy = y0 + ((y1 - y0) - lh * len(lines)) / 2
    for line in lines:
        w = draw.textlength(line, font=font)
        draw.text(((x0 + x1) / 2 - w / 2, cy), line, font=font, fill=BLACK)
        cy += lh


def draw_speech(draw, box, tail, lines, font, lw=3):
    x0, y0, x1, y1 = box
    r = min(22, (x1 - x0) // 4, (y1 - y0) // 2)
    # The tail is drawn first, so the outline of the bubble covers its base.
    tx = min(max(tail[0], x0 + r + 6), x1 - r - 6)
    draw.polygon([(tx - 14, y1 - 2), (tx + 14, y1 - 2), tail], fill=WHITE, outline=BLACK, width=lw)
    draw.rounded_rectangle(box, radius=r, fill=WHITE, outline=BLACK, width=lw)
    _draw_text(draw, box, lines, font)


def draw_thought(draw, box, tail, lines, font, lw=3):
    x0, y0, x1, y1 = box
    # Trail of shrinking circles toward the speaker.
    bx, by = (x0 + x1) / 2, y1
    for t, rad in ((0.45, 9), (0.75, 6), (1.0, 4)):
        cx = bx + (tail[0] - bx) * t
        cy = by + (tail[1] - by) * t
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=WHITE, outline=BLACK, width=lw)
    # Cloud: an ellipse with smaller circles along its edge.
    draw.ellipse(box, fill=WHITE, outline=BLACK, width=lw)
    a, b = (x1 - x0) / 2, (y1 - y0) / 2
    cx0, cy0 = (x0 + x1) / 2, (y0 + y1) / 2
    bumps = max(10, int((x1 - x0) / 26))
    br = max(8, int(min(a, b) / 3))
    for i in range(bumps):
        ang = 2 * math.pi * i / bumps
        px, py = cx0 + a * math.cos(ang), cy0 + b * math.sin(ang)
        draw.ellipse([px - br, py - br, px + br, py + br], fill=WHITE, outline=BLACK, width=lw)
    draw.ellipse([x0 + br * 0.7, y0 + br * 0.7, x1 - br * 0.7, y1 - br * 0.7], fill=WHITE)
    _draw_text(draw, box, lines, font)


_CLIPSEG = {}


def _clipseg_point(image, prompt):
    """Peak of the CLIPSeg map for `prompt`, normalized to [0, 1]; None if CLIPSeg fails."""
    try:
        import numpy as np
        import torch
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        if "model" not in _CLIPSEG:
            mid = "CIDAS/clipseg-rd64-refined"
            _CLIPSEG["proc"] = CLIPSegProcessor.from_pretrained(mid)
            _CLIPSEG["model"] = CLIPSegForImageSegmentation.from_pretrained(mid).eval()
        proc, model = _CLIPSEG["proc"], _CLIPSEG["model"]
        inp = proc(text=[prompt], images=[image], return_tensors="pt")
        with torch.no_grad():
            logits = model(**inp).logits           # (H', W')
        heat = torch.sigmoid(logits).cpu().numpy()
        idx = np.unravel_index(int(heat.argmax()), heat.shape)
        return (idx[1] / heat.shape[1], idx[0] / heat.shape[0])
    except Exception as e:
        print(f"  CLIPSeg unavailable ({e}); using heuristic placement")
        return None


def localize(image, names, use_clipseg):
    """Pixel position (x, head height) of each named character."""
    W, H = image.size
    pts = {}
    if use_clipseg:
        for nm in names:
            p = _clipseg_point(image, SPECIES.get(nm, nm))
            if p is None:
                pts = {}
                break
            pts[nm] = (p[0] * W, max(p[1] * H - 0.08 * H, 0.05 * H))   # move up toward the head
    if not pts:
        n = max(len(names), 1)
        pts = {nm: ((i + 0.5) * W / n, 0.30 * H) for i, nm in enumerate(names)}
    return pts


def inject_panel(image, dialogue, font, use_clipseg=True):
    """Draw every dialogue line on a copy of the panel."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    W, H = img.size
    present = list({d.get("speaker") for d in dialogue if d.get("speaker")})
    loc = localize(img, present, use_clipseg)

    placed = []
    margin, max_w = int(0.03 * W), int(0.46 * W)
    for d in dialogue:
        text, spk = d.get("text", "").strip(), d.get("speaker")
        if not text:
            continue
        lines, tw, th = wrap_text(draw, text, font, max_w)
        pad = int(0.02 * W)
        bw, bh = tw + 2 * pad + 12, th + 2 * pad
        cx, head_y = loc.get(spk, (W / 2, 0.3 * H))
        bx0 = min(max(cx - bw / 2, margin), W - bw - margin)
        by0 = margin
        for (px0, py0, px1, py1) in placed:         # move below overlapping bubbles
            if not (bx0 + bw < px0 or bx0 > px1 or by0 + bh < py0):
                by0 = max(by0, py1 + int(0.02 * H))
        box = (bx0, by0, bx0 + bw, by0 + bh)
        placed.append(box)
        # Keep the target below the bubble; otherwise the tail would be hidden behind it.
        tail = (cx, max(head_y, box[3] + int(0.08 * H)))
        kind = BALLOON_KIND.get(spk, "speech")
        (draw_thought if kind == "thought" else draw_speech)(draw, box, tail, lines, font)
    return img


def compose_strip(panels, gutter=10):
    """Place the panels side by side, each with a black border."""
    h = max(p.height for p in panels)
    w = sum(p.width for p in panels) + gutter * (len(panels) + 1)
    strip = Image.new("RGB", (w, h + 2 * gutter), WHITE)
    d = ImageDraw.Draw(strip)
    x = gutter
    for p in panels:
        strip.paste(p, (x, gutter))
        d.rectangle([x, gutter, x + p.width, gutter + p.height], outline=BLACK, width=3)
        x += p.width + gutter
    return strip


def run(schema_path, images_dir, out_dir, font, use_clipseg):
    schema = json.load(open(schema_path, encoding="utf-8"))
    stem = Path(schema_path).stem
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    panels = []
    for i, p in enumerate(schema["panels"]):
        img_path = Path(images_dir) / f"{stem}_consistent_p{i}.png"
        if not img_path.exists():
            print(f"  missing panel image {img_path}; skipping")
            continue
        f = load_font(font, size=max(18, int(0.045 * Image.open(img_path).width)))
        out_img = inject_panel(Image.open(img_path), p.get("dialogue", []), f, use_clipseg)
        out_img.save(out / f"{stem}_p{i}_bubbled.png")
        panels.append(out_img)
        spk = [(d["speaker"], BALLOON_KIND.get(d["speaker"], "speech")) for d in p.get("dialogue", [])]
        print(f"  panel {i}: {spk}")
    if panels:
        compose_strip(panels).save(out / f"{stem}_final.png")
        print(f"\nDone -> {out}/{stem}_final.png")


def _self_test(font):
    """Draw one thought and one speech bubble without loading any model."""
    img = Image.new("RGB", (768, 768), (200, 220, 200))
    f = load_font(font, size=max(18, int(0.05 * img.width)))
    dialogue = [{"speaker": "Garfield", "text": "I am not a morning person."},
                {"speaker": "Jon", "text": "Get up, you lazy cat!"}]
    out = inject_panel(img, dialogue, f, use_clipseg=False)
    Path("outputs/comics").mkdir(parents=True, exist_ok=True)
    p = "outputs/comics/_selftest_bubbled.png"
    out.save(p)
    print(f"self-test rendered (Garfield=thought, Jon=speech) -> {p}")


def main():
    ap = argparse.ArgumentParser(description="Add dialogue bubbles to generated panels")
    ap.add_argument("--schema", help="JSON file written by garfield_comic.schema")
    ap.add_argument("--images-dir", default="outputs/strips", help="folder with <schema name>_consistent_p<i>.png")
    ap.add_argument("--out-dir", default="outputs/comics")
    ap.add_argument("--font", default=None, help="TrueType font of the dialogue")
    ap.add_argument("--no-clipseg", action="store_true", help="place bubbles without CLIPSeg")
    ap.add_argument("--self-test", action="store_true", help="draw a test panel and exit")
    args = ap.parse_args()

    if args.self_test:
        _self_test(args.font)
        return
    if not args.schema:
        ap.error("--schema is required (or use --self-test)")
    run(args.schema, args.images_dir, args.out_dir, args.font, not args.no_clipseg)


if __name__ == "__main__":
    main()