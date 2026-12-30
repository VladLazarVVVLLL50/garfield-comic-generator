"""Parsing of the captioning model output, and small helpers for the panel dataset files."""

from __future__ import annotations

import json
import re
from pathlib import Path

TRIGGER = "grfld"
MAX_VISUAL_WORDS = 45
BUBBLE_TAG = "speech bubble"    # added to the caption of every panel that contains text

CHARACTERS = {
    "garfield": "Garfield", "jon": "Jon", "odie": "Odie", "arlene": "Arlene",
    "nermal": "Nermal", "liz": "Liz",
}


def cap_words(text: str, n: int) -> str:
    words = (text or "").split()
    return " ".join(words[:n])


def grab(tag: str, raw: str) -> str:
    """Value of a "TAG: value" line."""
    m = re.search(rf"{tag}\s*\**\s*:\s*(.*)", raw, re.IGNORECASE)
    if not m:
        return ""
    return re.sub(r"\s+", " ", m.group(1)).strip().strip("*").strip()


def _match_cast(s: str) -> list[str]:
    """Names of known characters found in the text; anything else is ignored."""
    s = s.lower()
    return [name for key, name in CHARACTERS.items() if re.search(rf"\b{key}\b", s)]


def _extract_json(raw: str):
    """Parse the JSON object in the text.

    If the output was cut off, open strings and brackets are closed and a trailing key
    without a value is removed. Returns None if this still does not give valid JSON.
    """
    start = raw.find("{")
    if start < 0:
        return None
    body = raw[start:]
    end = body.rfind("}")
    if end != -1:
        try:
            return json.loads(body[:end + 1])
        except Exception:
            pass
    # The output was cut off: find out which strings and brackets are still open.
    out, stack, in_str, esc = [], [], False, False
    for ch in body:
        out.append(ch)
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
    if in_str:
        out.append('"')
    s = "".join(out)
    s = re.sub(r',?\s*"[^"]*"\s*:\s*$', "", s)
    s = re.sub(r"[,\s]+$", "", s)
    for ch in reversed(stack):
        s += "]" if ch == "[" else "}"
    try:
        return json.loads(s)
    except Exception:
        return None


def _from_obj(obj: dict, expr_fn=None):
    """(names, dialogue, visual description) from the JSON object, or None if it is empty."""
    raw_chars = obj.get("characters") or []
    if isinstance(raw_chars, str):
        raw_chars = [raw_chars]
    names, parts = [], []
    for c in raw_chars:
        if isinstance(c, dict):
            name_raw, expr = str(c.get("name", "")), str(c.get("expression", "")).strip()
        else:
            name_raw, expr = str(c), ""
        hit = _match_cast(name_raw)
        if not hit or hit[0] in names:
            continue
        if expr and expr_fn:
            expr = expr_fn(expr)
        names.append(hit[0])
        parts.append(f"{hit[0]} looks {expr}" if expr else hit[0])
    dlg = obj.get("dialogue") or []
    if isinstance(dlg, str):
        dlg = [dlg]
    dlg = [str(d).strip() for d in dlg if str(d).strip() and str(d).strip().lower() != "none"]
    action = str(obj.get("action") or obj.get("description") or "").strip()
    visual = "; ".join(parts)
    visual = (visual + "; " + action) if (visual and action) else (visual or action)
    if not visual and not dlg:
        return None
    return names, " / ".join(dlg), visual


def _regex_salvage(raw: str):
    """Read names, dialogue and action with regular expressions if the JSON is broken."""
    names = []
    for nm in re.findall(r'"name"\s*:\s*"([^"]+)"', raw):
        hit = _match_cast(nm)
        if hit and hit[0] not in names:
            names.append(hit[0])
    dlg = []
    md = re.search(r'"dialogue"\s*:\s*\[(.*)', raw, re.DOTALL)
    if md:
        seg = md.group(1).split("]", 1)[0]
        dlg = [d.strip() for d in re.findall(r'"((?:[^"\\]|\\.)*)"', seg)
               if d.strip() and d.strip().lower() != "none"]
    ma = re.search(r'"action"\s*:\s*"([^"]*)"', raw)
    action = ma.group(1).strip() if ma else ""
    visual = "; ".join(names)
    visual = (visual + "; " + action) if (visual and action) else (visual or action)
    if not visual and not dlg:
        return None
    return names, " / ".join(dlg), visual


def parse_output(raw: str, expr_fn=None):
    """Parse the answer of the captioning model.

    Returns (characters, dialogue, visual description, ok). `expr_fn` maps an expression
    to the closed menu. JSON is tried first, then regular expressions, then the older
    "CHARACTERS: / DIALOGUE: / SCENE:" format. `ok` is False if nothing could be read.
    """
    obj = _extract_json(raw)
    if isinstance(obj, dict):
        got = _from_obj(obj, expr_fn)
        if got is not None:
            names, dialogue, visual = got
            return names, dialogue, visual, True

    got = _regex_salvage(raw)
    if got is not None:
        names, dialogue, visual = got
        return names, dialogue, visual, True

    chars_line, dialogue, scene = grab("CHARACTERS", raw), grab("DIALOGUE", raw), grab("SCENE", raw)
    characters = _match_cast(chars_line) if chars_line.lower() not in ("", "none") else []
    if dialogue.lower() in ("none", "n/a", ""):
        dialogue = ""
    ok = bool(scene.strip() or dialogue or characters)
    return characters, dialogue, scene, ok


def load_index(dataset: Path, only: set[str] | None, limit: int | None) -> list[dict]:
    """Rows of metadata.jsonl to caption, optionally limited to some panels."""
    rows = [json.loads(l) for l in open(dataset / "metadata.jsonl", encoding="utf-8") if l.strip()]
    if only:
        rows = [r for r in rows if Path(r["file_name"]).stem in only]
    if limit:
        rows = rows[:limit]
    return rows


def load_done(path: Path) -> set[str]:
    """File names that already have a caption in `path`."""
    if not path.exists():
        return set()
    return {json.loads(l)["file_name"] for l in open(path, encoding="utf-8") if l.strip()}
