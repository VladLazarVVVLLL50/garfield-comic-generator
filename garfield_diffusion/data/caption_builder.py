"""Caption format shared by training and inference.

The dataset stores captions as
    grfld, <Name> looks <expression>; ...; <action>[, speech bubble]
and `build_caption` turns them, once per training sample, into
    grfld, <Name>, <description>, with <eyes> eyes and <mouth>, <action>; ...; <scene>

* Each character is introduced with a fixed description. It is always present for the
  rare characters and present half of the time for Garfield and Jon.
* The order of the characters is shuffled, so position carries no meaning.
* Every character is named exactly once. Repeating a name in the action text was
  found to make the model draw the character twice.

`assemble_prompt` is also used at inference, so prompts match the training captions.
"""

from __future__ import annotations

import re
import random

TRIGGER = "grfld"
BUBBLE_TAG = "speech bubble"

EPITHETS = {
    "Garfield": "a fat orange cat",
    "Jon": "a man with curly brown hair",
    "Odie": "a yellow dog with long floppy brown ears",
    "Liz": "a woman with black hair and red lips",
    "Arlene": "a pink cat with red lips",
    "Nermal": "a small grey kitten",
}
CAST = set(EPITHETS)

# Rare characters always carry their description.
ALWAYS_EPITHET = {"Odie", "Liz", "Arlene", "Nermal"}
MAJOR_EPITHET_P = 0.5

_EXPR_RE = re.compile(r"^(\w+) looks (.+)$")

# Keeps captions inside the 77-token window of the CLIP text encoders.
MAX_EPITHETS = 3

# Generic phrases the captioning model may use instead of a character name.
_SPECIES_TO_NAME = [
    ("Garfield", re.compile(r"\b(?:the |an |a )?orange (?:tabby )?cat\b", re.I)),
    ("Arlene",   re.compile(r"\b(?:the |a )?pink cat\b", re.I)),
    ("Nermal",   re.compile(r"\b(?:the |a )?(?:small |little |tiny )?(?:grey|gray) kitten\b", re.I)),
    ("Nermal",   re.compile(r"\b(?:the |a )?kitten\b", re.I)),
    ("Odie",     re.compile(r"\b(?:the |a )?yellow dog\b", re.I)),
    ("Odie",     re.compile(r"\b(?:the |a )?(?<!hot )dog\b", re.I)),
    ("Liz",      re.compile(r"\b(?:the |a )?woman\b", re.I)),
    ("Jon",      re.compile(r"\b(?:the |a )?man\b", re.I)),
]
_FELINES = {"Garfield", "Arlene", "Nermal"}
_BARE_CAT = re.compile(r"\b(?:the |a )?cat\b", re.I)


_PREP = (r"at|to|of|with|toward|towards|into|onto|for|beside|behind|near|between|over|under|by|on|"
         r"against|from|about|around|through|above|below|across|along")


def _clean_clause(c: str, present: set):
    """Remove the names (and generic descriptions) of present characters from an action clause.

    Also removes prepositions and conjunctions left hanging. Returns None if nothing
    remains.
    """
    for name in present:
        c = re.sub(rf"\b{name}\b(?:'s)?", " ", c, flags=re.I)
    for name, pat in _SPECIES_TO_NAME:
        if name in present:
            c = pat.sub(" ", c)
    if present & _FELINES == {"Garfield"}:        # "cat" is unambiguous
        c = _BARE_CAT.sub(" ", c)
    c = re.sub(r"\s+", " ", c).strip()
    c = re.sub(r"^(?:(?:and|who|while|as|is|are)\b\s*)+", "", c, flags=re.I).strip()
    # Drop prepositions whose object was removed; run twice for chains of them.
    for _ in range(2):
        c = re.sub(rf"\b(?:{_PREP})\s+(?=(?:(?:while|and|as|but|then|or|{_PREP})\b|[;,]|$))",
                   "", c, flags=re.I)
    c = re.sub(rf"\b(?:{_PREP})\s*$", "", c, flags=re.I).strip(" ,;")
    c = re.sub(r"\b(?:and|but|then|or)\s*$", "", c, flags=re.I).strip(" ,;")
    c = re.sub(r"\s*;\s*", "; ", c).strip(" ,;")
    c = re.sub(r"\s+", " ", c).strip(" ,;")
    if not c or re.fullmatch(r"(?:is|are|the|a|an|both)?", c, flags=re.I):
        return None
    return c


def split_action(action: str, ordered: list):
    """Assign each comma-separated action clause to the character it names first.

    Returns ({name: [action, ...]}, [clauses that name no character]).
    """
    present = set(ordered)
    per_char = {n: [] for n in ordered}
    shared = []
    for raw in action.split(","):
        raw = raw.strip()
        if not raw:
            continue
        owner, pos = None, len(raw) + 1
        for n in present:
            m = re.search(rf"\b{n}\b", raw, re.I)
            if m and m.start() < pos:
                owner, pos = n, m.start()
        gesture = _clean_clause(raw, present)
        if not gesture:
            continue
        (per_char[owner] if owner else shared).append(gesture)
    return per_char, shared


def parse_caption(text: str):
    """Split a stored caption into ([(name, expression)], action or None, has "speech bubble" tag)."""
    t = re.sub(rf"^{TRIGGER},\s*", "", text.strip())
    bubble = bool(re.search(rf",?\s*{BUBBLE_TAG}\s*$", t, flags=re.IGNORECASE))
    if bubble:
        t = re.sub(rf",?\s*{BUBBLE_TAG}\s*$", "", t, flags=re.IGNORECASE)
    chars, actions = [], []
    for clause in (c.strip() for c in t.split(";") if c.strip()):
        m = _EXPR_RE.match(clause)
        if m and m.group(1) in CAST:
            chars.append((m.group(1), m.group(2).strip()))
        else:
            actions.append(clause)
    return chars, ("; ".join(actions) or None), bubble


# Wording of the closed expression menu (see expression_taxonomy.py). Only "open" keeps
# the word "mouth", because "open" alone could also refer to the eyes.
EYE_WORD = {"closed": "closed", "wide-eyed": "wide-open", "half-lidded": "half-lidded"}
MOUTH_WORD = {"smiling": "smiling", "neutral": "neutral", "angry": "angry", "open": "open mouth"}


def phrase_expression(expr: str):
    """Phrase a "<eyes>, <mouth>" label, e.g. "with wide-open eyes and smiling".

    A "hidden" part is left out; None is returned if both are hidden. Text outside the
    closed menu becomes "looks <text>".
    """
    parts = [p.strip() for p in expr.split(",")]
    if (len(parts) == 2 and (parts[0] in EYE_WORD or parts[0] == "hidden")
            and (parts[1] in MOUTH_WORD or parts[1] == "hidden")):
        eye, mouth = parts
        bits = []
        if eye != "hidden":
            bits.append(f"{EYE_WORD[eye]} eyes")
        if mouth != "hidden":
            bits.append(MOUTH_WORD[mouth])
        return ("with " + " and ".join(bits)) if bits else None
    return f"looks {expr}"


def assemble_prompt(chars, per_char=None, shared=None, bubble=False) -> str:
    """Build one prompt from its parts.

    chars     ordered list of (name, expression, include description?)
    per_char  {name: [action, ...]}
    shared    scene clauses that name no character, added at the end
    bubble    add the "speech bubble" tag; used for training captions only, since
              dialogue is drawn separately at inference
    """
    per_char = per_char or {}
    parts, n_epithets = [], 0
    for name, expr, want in chars:
        if want and n_epithets < MAX_EPITHETS:
            head, joiner = f"{name}, {EPITHETS[name]}", ", "
            n_epithets += 1
        else:
            head, joiner = name, " "
        phrase = phrase_expression(expr)
        bits = ([phrase] if phrase else []) + list(per_char.get(name, []))
        parts.append(f"{head}{joiner}{', '.join(bits)}" if bits else head)
    out = f"{TRIGGER}, " + "; ".join(parts)
    if shared:
        out += "; " + ", ".join(shared)
    if bubble:
        out += f", {BUBBLE_TAG}"
    return out


def build_caption(text: str, rng: random.Random) -> str:
    """Rebuild one stored caption for training (see the module docstring)."""
    chars, action, bubble = parse_caption(text)
    if not chars:                      # no known character in this panel
        return text
    rng.shuffle(chars)
    per_char, shared = split_action(action, [n for n, _ in chars]) if action else ({}, [])
    resolved = [(name, expr, name in ALWAYS_EPITHET or rng.random() < MAJOR_EPITHET_P)
                for name, expr in chars]
    return assemble_prompt(resolved, per_char, shared, bubble)


def character_weights(rows, cap: float = 15.0):
    """Sampling weight of each row: inverse frequency of its rarest character, capped."""
    from collections import Counter
    freq = Counter(c for r in rows for c in (r.get("characters") or []))
    ref = max(freq.values())
    weights = []
    for r in rows:
        chars = r.get("characters") or []
        w = max((ref / freq[c] for c in chars), default=1.0)
        weights.append(min(w, cap))
    return weights
