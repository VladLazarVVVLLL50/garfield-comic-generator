#!/usr/bin/env python3
"""Closed menu of facial expressions used in captions and prompts.

An expression is one eye state plus one mouth state:
    eyes   closed | wide-eyed | half-lidded
    mouth  smiling | neutral | angry | open
("hidden" marks a face that is not visible.)

Free-text expressions from the captioning model were too varied to learn from: 2,785
different descriptions for Garfield alone. `snap_expression` maps any text to the
menu. It looks for drawn features first ("raised eyebrows"), then for mood words
("smug"), and otherwise returns "wide-eyed, neutral".

Run `python -m garfield_diffusion.data.expression_taxonomy` for the self-test.
"""
from __future__ import annotations

import re

EYES = ["closed", "wide-eyed", "half-lidded", "hidden"]
MOUTH = ["smiling", "neutral", "angry", "open", "hidden"]
DEFAULT_EYE, DEFAULT_MOUTH = "wide-eyed", "neutral"

# Description of each option.
EYE_GLOSS = {
    "closed":      "eyes shut (asleep, content, wincing)",
    "wide-eyed":   "eyes open -- normal, alert, or wide with surprise",
    "half-lidded": "droopy / lowered lids (bored, sleepy, smug, deadpan, narrowed)",
    "hidden":      "eyes not visible (face turned away, behind something, off-panel)",
}
MOUTH_GLOSS = {
    "smiling": "smile or grin (happy, amused)",
    "neutral": "closed or flat mouth (calm, deadpan, sly)",
    "angry":   "frown, scowl, grimace, bared or gritted teeth (angry, annoyed, displeased)",
    "open":    "mouth open (shouting, gasping, surprise, or panting)",
    "hidden":  "mouth not visible (face turned away, behind something, off-panel)",
}

# Drawn features, most specific class first.
_EYE_PATS = [
    ("hidden",     [r"hidden", r"not\s*(visible|shown|drawn|seen)", r"obscured", r"off[\s-]*panel",
                    r"out\s*of\s*(view|frame)", r"turned\s*away", r"facing\s*away", r"back\s*of\s*head",
                    r"can'?t\s*see", r"cannot\s*see", r"no\s*face"]),
    ("closed",     [r"closed\s*eyes", r"eyes?\s*(are\s*)?closed", r"eyes?\s*shut", r"\bshut\b", r"\basleep"]),
    ("half-lidded",[r"half[\s-]*lid", r"\blidded", r"droop", r"heavy[\s-]*lid", r"half[\s-]*clos",
                    r"half[\s-]*asleep", r"hooded", r"\bnarrow", r"\bsquint", r"furrow", r"\bscowl",
                    r"\bglar", r"lowered\s*(eye)?brow", r"\bv[\s-]*shap"]),
    ("wide-eyed",  [r"wide", r"eyes?\s*wide", r"bulging", r"bug[\s-]*eyed", r"raised\s*(eye)?brow",
                    r"eyes?\s*pop", r"\bopen\s*eyes", r"normal\s*eyes", r"neutral\s*eyes"]),
]
_MOUTH_PATS = [
    ("hidden",     [r"hidden", r"not\s*(visible|shown|drawn|seen)", r"obscured", r"off[\s-]*panel",
                    r"out\s*of\s*(view|frame)", r"turned\s*away", r"facing\s*away", r"back\s*of\s*head",
                    r"can'?t\s*see", r"cannot\s*see", r"no\s*face"]),
    ("open",       [r"\btongue", r"\bdrool", r"\bpant", r"slobber", r"lolling", r"\bslurp",
                    r"open\s*mouth", r"mouth\s*(is\s*)?open", r"agape", r"\bgasp", r"shout", r"yell",
                    r"scream", r"jaw\s*drop", r"\bhowl"]),
    ("angry",      [r"\bangry", r"\bmad\b", r"\bfrown", r"\bscowl", r"\bgrimac", r"\bsnarl",
                    r"\bsneer", r"\bpout", r"downturned", r"grit", r"clench", r"bared\s*teeth", r"gnash"]),
    ("smiling",    [r"\bsmil", r"\bgrin", r"\bbeam", r"toothy", r"\bcheery", r"\blaugh"]),
    ("neutral",    [r"neutral\s*mouth", r"closed\s*mouth", r"straight\s*mouth", r"\bflat\b",
                    r"\bsmirk", r"\bsmug"]),
]
_EYE_RE = [(c, [re.compile(p, re.I) for p in pats]) for c, pats in _EYE_PATS]
_MOUTH_RE = [(c, [re.compile(p, re.I) for p in pats]) for c, pats in _MOUTH_PATS]

# Mood words, used when a feature is not described.
_MOOD = {
    "smug": ("half-lidded", "neutral"), "self-satisfied": ("half-lidded", "neutral"),
    "bored": ("half-lidded", "neutral"), "unimpressed": ("half-lidded", "neutral"),
    "uninterested": ("half-lidded", "neutral"), "unbothered": ("half-lidded", "neutral"),
    "deadpan": ("half-lidded", "neutral"), "lazy": ("half-lidded", "neutral"),
    "sleepy": ("half-lidded", "neutral"), "tired": ("half-lidded", "neutral"),
    "relaxed": ("half-lidded", "neutral"), "content": ("closed", "smiling"),
    "thoughtful": ("half-lidded", "neutral"), "thinking": ("half-lidded", "neutral"),
    "dismissive": ("half-lidded", "neutral"), "sly": ("half-lidded", "neutral"),
    "surprised": ("wide-eyed", "open"), "shocked": ("wide-eyed", "open"),
    "startled": ("wide-eyed", "open"), "scared": ("wide-eyed", "open"),
    "afraid": ("wide-eyed", "open"), "alarmed": ("wide-eyed", "open"),
    "curious": ("wide-eyed", "neutral"), "eager": ("wide-eyed", "smiling"),
    "excited": ("wide-eyed", "smiling"), "worried": ("wide-eyed", "angry"),
    "confused": ("wide-eyed", "neutral"), "pleading": ("wide-eyed", "angry"),
    "annoyed": ("half-lidded", "angry"), "angry": ("half-lidded", "angry"),
    "mad": ("half-lidded", "angry"), "irritated": ("half-lidded", "angry"),
    "frustrated": ("half-lidded", "angry"), "grumpy": ("half-lidded", "angry"),
    "disgusted": ("half-lidded", "angry"), "determined": ("half-lidded", "angry"),
    "skeptical": ("half-lidded", "neutral"), "suspicious": ("half-lidded", "neutral"),
    "happy": ("wide-eyed", "smiling"), "pleased": ("wide-eyed", "smiling"),
    "amused": ("wide-eyed", "smiling"), "cheerful": ("wide-eyed", "smiling"),
    "confident": ("half-lidded", "neutral"), "grinning": ("wide-eyed", "smiling"),
    "sad": ("half-lidded", "angry"), "disappointed": ("half-lidded", "angry"),
    "concerned": ("wide-eyed", "angry"), "neutral": ("wide-eyed", "neutral"),
    "calm": ("wide-eyed", "neutral"), "blank": ("wide-eyed", "neutral"),
}


def _match(text, table):
    for cls, pats in table:
        if any(p.search(text) for p in pats):
            return cls
    return None


def snap_axes(expr: str):
    """Map any expression text to an (eyes, mouth) pair from the menu.

    A valid "<eyes>, <mouth>" pair is returned unchanged.
    """
    s = (expr or "").lower()
    parts = [p.strip() for p in s.split(",")]
    if len(parts) == 2 and parts[0] in EYES and parts[1] in MOUTH:
        return parts[0], parts[1]
    eye = _match(s, _EYE_RE)
    mouth = _match(s, _MOUTH_RE)
    if eye is None or mouth is None:
        for w in re.split(r"[^a-z]+", s):
            if w in _MOOD:
                me, mm = _MOOD[w]
                eye = eye or me
                mouth = mouth or mm
                if eye and mouth:
                    break
    return eye or DEFAULT_EYE, mouth or DEFAULT_MOUTH


def snap_expression(expr: str) -> str:
    """Same as `snap_axes`, formatted as "<eyes>, <mouth>"."""
    eye, mouth = snap_axes(expr)
    return f"{eye}, {mouth}"


if __name__ == "__main__":
    import sys

    cases = {
        "half-lidded, smirk": ("half-lidded", "neutral"),
        "bored, unimpressed": ("half-lidded", "neutral"),
        "surprised, wide-eyed": ("wide-eyed", "open"),
        "angry, shouting": ("half-lidded", "open"),
        "annoyed": ("half-lidded", "angry"),
        "furrowed, frowning": ("half-lidded", "angry"),
        "excited, tongue out": ("wide-eyed", "open"),
        "eyes closed": ("closed", "neutral"),
        "smiling, confident": ("half-lidded", "smiling"),
        "scowl, narrowed eyes": ("half-lidded", "angry"),
        "face turned away": ("hidden", "hidden"),
        # valid menu pairs stay unchanged
        "closed, neutral": ("closed", "neutral"),
        "closed, smiling": ("closed", "smiling"),
        "wide-eyed, open": ("wide-eyed", "open"),
        "half-lidded, open": ("half-lidded", "open"),
        "": ("wide-eyed", "neutral"),
    }
    bad = 0
    for expr, want in cases.items():
        got = snap_axes(expr)
        ok = got == want
        bad += not ok
        print(f"  {'ok ' if ok else 'XX '} {expr!r:34s} -> {got}" + ("" if ok else f"  WANT {want}"))
    if bad:
        sys.exit(f"\n{bad} self-test failures")
    print("  all self-tests pass\n")

    # Distribution over the dataset, if it is available locally.
    from pathlib import Path
    ROOT = Path(__file__).resolve().parents[2]
    meta = ROOT / "data/sdxl_panels/metadata.full.jsonl"
    if meta.exists():
        import json
        from collections import Counter
        sys.path.insert(0, str(ROOT))
        from garfield_diffusion.data.caption_builder import parse_caption

        per_char = {}
        eye_marg, mouth_marg = Counter(), Counter()
        for line in open(meta, encoding="utf-8"):
            if not line.strip():
                continue
            chars, _a, _b = parse_caption(json.loads(line).get("text", ""))
            for name, expr in chars:
                if not expr:
                    continue
                eye, mouth = snap_axes(expr)
                per_char.setdefault(name, Counter())[(eye, mouth)] += 1
                eye_marg[eye] += 1
                mouth_marg[mouth] += 1
        tot = sum(eye_marg.values())
        print(f"Dataset distribution ({tot} expressions):")
        print("  EYES :", ", ".join(f"{e} {eye_marg[e]/tot*100:.0f}%" for e in EYES))
        print("  MOUTH:", ", ".join(f"{m} {mouth_marg[m]/tot*100:.0f}%" for m in MOUTH))
        for name in ("Garfield", "Jon", "Odie", "Liz", "Arlene", "Nermal"):
            c = per_char.get(name)
            if not c:
                continue
            top = ", ".join(f"{e}/{m} {n}" for (e, m), n in c.most_common(4))
            print(f"  {name:9s} top combos: {top}")
