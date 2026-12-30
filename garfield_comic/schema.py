"""Turn an idea into the script of a three-panel strip.

The script is written by Qwen2.5-7B-Instruct, which runs locally, and returned as JSON
(called "schema" in this project). For every panel it contains:

    characters   names from the known cast
    dialogue     [{"speaker", "text"}]; the speaker is always present in the panel
    action       short phrase: pose, place and, optionally, an object
    prompt       prompt of the image model, in the training caption format

The image model only knows the vocabulary it was trained on, so the output of the
language model is never used directly. `validate_schema` removes unknown characters,
maps expressions to the closed menu and builds the prompt with the same code that
built the training captions.

Usage:
    python -m garfield_comic.schema --prompt "Garfield refuses to exercise" --out comic.json
    python -m garfield_comic.schema --self-test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from garfield_diffusion.data.caption_builder import EPITHETS, assemble_prompt, split_action
from garfield_diffusion.data.expression_taxonomy import EYES, MOUTH, snap_expression

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
CAST = list(EPITHETS)
_CANON = {c.lower(): c for c in CAST}

# Panels with four or more characters make up less than 0.1% of the training data.
MAX_PANEL_CHARS = 3

# Words that limit the cast to the characters named in the idea ("Garfield and Odie only").
_RESTRICT_RE = re.compile(r"\b(only|just|alone|solo|by (?:him|her|them)self|no(?:body| one) else)\b", re.I)


def parse_cast_request(idea: str) -> tuple[list[str], bool]:
    """Characters named in the idea, and whether the strip is limited to them.

    Without a limiting word, the named characters are featured but others may appear.
    """
    low = idea.lower()
    named = [c for c in CAST if re.search(rf"\b{re.escape(c.lower())}\b", low)]
    return named, bool(named) and bool(_RESTRICT_RE.search(idea))


# Frequent places, objects and poses in the training captions. They guide the language
# model, but are not enforced: an idea may bring its own objects.
SETTINGS = ["on the floor", "at the table", "at the kitchen table", "in a blue armchair",
            "on a blue couch", "in bed", "at the counter", "on a fence", "watching TV", "outdoors"]
PROPS = ["a phone", "a piece of paper", "a mug", "a food bowl", "a plate"]
POSES = ["sitting", "lying down", "lounging", "standing", "leaning over", "pointing at someone",
         "gesturing", "holding something", "arms crossed", "hand on chin"]

SYSTEM = (
    "You are a comic writer for a Garfield strip generator. Turn the user's idea into a short, funny "
    "THREE-panel Garfield comic with classic timing: panel 1 sets up, panel 2 builds, panel 3 is the "
    "punchline. Garfield is the lazy, sarcastic star. Keep the SAME small cast and the SAME setting in "
    "all three panels -- only the expressions, poses, and props change from panel to panel (a fixed "
    "camera). Reply with ONE JSON object and nothing else."
)


def build_user_prompt(idea: str, n_panels: int = 3, named: list[str] | None = None,
                      restrict: bool = False) -> str:
    """Instructions for the language model.

    The structure (small cast, one setting, short actions, closed expression menu) stays
    close to the training data so the image model can draw it, while unusual objects and
    places from the idea are kept. Two examples show both sides of this balance.
    """
    named = named or []
    roster_names = named if (restrict and named) else CAST
    roster = "\n".join(f"- {name}: {EPITHETS[name]}" for name in roster_names)
    if restrict and named:
        cast_line = "Use ONLY these characters -- NO ONE else may appear in any panel:\n"
    else:
        _star = " (Garfield is the star -- put him in almost every panel)" if "Garfield" in roster_names else ""
        cast_line = f"Use ONLY these characters{_star}:\n"
    feature_line = ""
    if named and not restrict:
        feature_line = (f"This comic is ABOUT {', '.join(named)} -- feature them; you MAY add at most "
                        "one other character from the list, only if it helps the joke.\n\n")
    if "Garfield" in roster_names:
        lead = ("Garfield is in almost every panel, usually with AT MOST one other character (most "
                "often Jon, sometimes Odie); Liz, Arlene and Nermal work best ALONGSIDE Garfield, "
                "never on their own. ")
    else:
        lead = "Keep the cast small -- usually one or two characters per panel. "
    size_line = (lead + "Use a third character only when it really lands the punchline, NEVER more "
                 "than three in a panel. Keep the SAME characters and the SAME setting across all "
                 "three panels -- only the expressions, poses, and props change.\n\n")
    creativity_line = (
        "Be funny and a little surprising. If the idea calls for something out of the ordinary -- "
        "costumes, props, or places like lightsabers, capes, a beach, a spaceship -- KEEP it; that is "
        "what makes the comic fun. Put the novel thing in the action as one concrete object or place "
        "(\"holding a lightsaber\", \"on a sunny beach\") and keep everything else in the usual shape, "
        "so the strip still looks like a Garfield comic.\n\n")
    example_everyday = {
        "panels": [
            {"characters": [{"name": "Jon", "expression": "wide-eyed, smiling"},
                            {"name": "Garfield", "expression": "half-lidded, neutral"}],
             "action": "Jon holding a jump rope at the kitchen table, Garfield lying on the table",
             "dialogue": [{"speaker": "Jon", "text": "Time to exercise, Garfield!"}]},
            {"characters": [{"name": "Jon", "expression": "wide-eyed, angry"},
                            {"name": "Garfield", "expression": "half-lidded, neutral"}],
             "action": "Jon pointing at Garfield, Garfield lying on the kitchen table",
             "dialogue": [{"speaker": "Garfield", "text": "I prefer to watch."}]},
            {"characters": [{"name": "Garfield", "expression": "half-lidded, smiling"},
                            {"name": "Jon", "expression": "wide-eyed, open"}],
             "action": "Garfield holding a plate of lasagna at the kitchen table",
             "dialogue": [{"speaker": "Garfield", "text": "Exercise builds an appetite."}]},
        ]
    }
    example_creative = {
        "panels": [
            {"characters": [{"name": "Garfield", "expression": "half-lidded, neutral"},
                            {"name": "Odie", "expression": "wide-eyed, open"}],
             "action": "Garfield holding a lightsaber on the living room floor, Odie holding a lightsaber",
             "dialogue": [{"speaker": "Garfield", "text": "Odie, prepare to lose."}]},
            {"characters": [{"name": "Garfield", "expression": "wide-eyed, open"},
                            {"name": "Odie", "expression": "wide-eyed, smiling"}],
             "action": "Garfield and Odie clashing lightsabers on the living room floor",
             "dialogue": [{"speaker": "Odie", "text": "Woof!"}]},
            {"characters": [{"name": "Garfield", "expression": "half-lidded, smiling"},
                            {"name": "Odie", "expression": "closed, neutral"}],
             "action": "Garfield lounging on the living room floor holding two lightsabers, Odie lying on the floor",
             "dialogue": [{"speaker": "Garfield", "text": "I fight dirty."}]},
        ]
    }
    return (
        f"Write a {n_panels}-panel Garfield comic for this idea:\n\"{idea}\"\n\n"
        + cast_line + f"{roster}\n\n" + feature_line + size_line + creativity_line
        + f"Give ONE JSON object: {{\"panels\": [ ... {n_panels} panels ... ]}}. Each panel has:\n"
        "1. \"characters\": list of {\"name\": <one of the cast>, \"expression\": \"<eyes>, <mouth>\"}. "
        "The expression is a DRAWN SHAPE, never a mood word -- pick one of each:\n"
        f"   EYES: {', '.join(EYES)}.   MOUTH: {', '.join(MOUTH)} (angry = frown/scowl; hidden = not visible).\n"
        "2. \"action\": a SHORT phrase (under ~12 words) in this shape -- a POSE, WHERE they are, and "
        "optionally what they HOLD: \"<pose> <where>[, holding <prop>]\".\n"
        f"   Poses: {', '.join(POSES)}.\n"
        f"   Settings the strip draws well: {', '.join(SETTINGS)}.\n"
        f"   Everyday props: {', '.join(PROPS)}.\n"
        "   If the idea has its OWN distinctive prop, place, or costume, use that instead -- just keep "
        "the phrase short and concrete, and do not mention the expression here.\n"
        "3. \"dialogue\": list of {\"speaker\": <a character IN this panel>, \"text\": <short line that "
        "fits a speech bubble>}. Use [] for a silent panel, but most panels have a line. Keep the same "
        "characters across panels.\n\n"
        "Two examples (study the STRUCTURE, not the content):\n"
        f"Idea \"Garfield refuses to exercise\":\n{json.dumps(example_everyday, ensure_ascii=False)}\n\n"
        f"Idea \"Garfield and Odie have a lightsaber duel\":\n{json.dumps(example_creative, ensure_ascii=False)}"
    )


def extract_json(raw: str):
    """Parse the first JSON object in the text, closing it if the output was cut off."""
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
    # The output was cut off: close open strings and brackets.
    stack, in_str, esc, out = [], False, False, []
    for ch in body:
        out.append(ch)
        if in_str:
            esc = (ch == "\\" and not esc)
            if ch == '"' and not esc:
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]" and stack:
            stack.pop()
    s = "".join(out)
    if in_str:
        s += '"'
    s = re.sub(r"[,\s]+$", "", s)
    for ch in reversed(stack):
        s += "]" if ch == "[" else "}"
    try:
        return json.loads(s)
    except Exception:
        return None


def _canon_name(raw) -> str | None:
    """Name as written in the cast list, or None for an unknown character."""
    return _CANON.get(str(raw).strip().lower())


def validate_schema(obj: dict, n_panels: int = 3, allowed: set | None = None,
                    max_chars: int = MAX_PANEL_CHARS) -> dict:
    """Clean the output of the language model and add the image prompt of each panel.

    `allowed` limits the cast, `max_chars` limits the characters per panel (Garfield is
    kept first). A line without a valid speaker goes to the first character present.
    """
    panels_in = (obj or {}).get("panels") or []
    panels = []
    for p in panels_in[:n_panels]:
        seen, chars = set(), []
        for c in (p.get("characters") or []):
            name = _canon_name(c.get("name") if isinstance(c, dict) else c)
            if not name or name in seen:
                continue
            if allowed is not None and name not in allowed:
                continue
            seen.add(name)
            expr = snap_expression(str(c.get("expression", "")) if isinstance(c, dict) else "")
            chars.append({"name": name, "expression": expr})
        if len(chars) > max_chars:
            garf = [c for c in chars if c["name"] == "Garfield"]
            chars = (garf + [c for c in chars if c["name"] != "Garfield"])[:max_chars]
        present = {c["name"] for c in chars}

        dialogue = []
        for d in (p.get("dialogue") or []):
            if isinstance(d, dict):
                text = str(d.get("text", "")).strip()
                spk = _canon_name(d.get("speaker"))
            else:
                text, spk = str(d).strip(), None
            if not text:
                continue
            if spk not in present:
                spk = chars[0]["name"] if chars else None
            dialogue.append({"speaker": spk, "text": text})

        action = re.sub(r"\s+", " ", str(p.get("action", "")).strip())
        panels.append({
            "characters": [c["name"] for c in chars],
            "dialogue": dialogue,
            "action": action,
            "prompt": panel_to_prompt(chars, action),
        })
    return {"panels": panels}


def panel_to_prompt(chars: list[dict], action: str) -> str:
    """Image prompt of one panel, in the training caption format.

    Descriptions are always included, and the "speech bubble" tag is left out so the
    panel is drawn without text.
    """
    ordered = [(c["name"], c["expression"]) for c in chars]
    per_char, shared = split_action(action, [n for n, _ in ordered]) if action else ({}, [])
    resolved = [(name, expr, True) for name, expr in ordered]
    return assemble_prompt(resolved, per_char, shared, bubble=False)


_QWEN = {}  # loaded models by name


def _load_qwen(model_id):
    """Load the tokenizer and model once and reuse them."""
    if model_id not in _QWEN:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=(torch.float16 if device == "cuda" else torch.float32),
            device_map="auto" if device == "cuda" else None)
        if device != "cuda":
            model = model.to(device)
        model.eval()
        _QWEN[model_id] = (tok, model)
    return _QWEN[model_id]


def generate(idea: str, model_id: str, n_panels: int, seed: int, max_new_tokens: int,
             named: list[str] | None = None, restrict: bool = False) -> str:
    """Run the language model and return its raw text."""
    import torch
    tok, model = _load_qwen(model_id)
    torch.manual_seed(seed)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": build_user_prompt(idea, n_panels, named, restrict)}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok([text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                             temperature=0.8, top_p=0.9)
    return tok.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]


def make_schema(idea: str, model_id: str = DEFAULT_MODEL, n_panels: int = 3, seed: int = 0,
                max_new_tokens: int = 1536) -> dict:
    """Idea -> validated schema.

    If the output is not valid JSON (usually because it was cut off), generation is
    repeated once with a different seed and a larger token limit.
    """
    named, restrict = parse_cast_request(idea)
    allowed = set(named) if (restrict and named) else None
    for attempt in range(2):
        raw = generate(idea, model_id, n_panels, seed + attempt,
                       max_new_tokens if attempt == 0 else int(max_new_tokens * 1.5),
                       named=named, restrict=restrict)
        obj = extract_json(raw)
        if obj is not None:
            break
    if obj is None:
        raise ValueError(f"Qwen output did not parse to JSON: {raw[:300]!r}")
    schema = validate_schema(obj, n_panels, allowed=allowed)
    schema["user_prompt"] = idea
    schema["cast_request"] = {"named": named, "restrict": restrict}
    return schema


def _self_test():
    """Check parsing, validation and prompt assembly without loading a model."""
    raw = """Sure! Here you go:
    {"panels": [
      {"characters": [{"name": "garfield", "expression": "smug"},
                      {"name": "Mailman", "expression": "scared"}],
       "action": "Garfield lying on the kitchen table holding a remote",
       "dialogue": [{"speaker": "Garfield", "text": "Mondays."},
                    {"speaker": "Liz", "text": "this speaker is not here"}]},
      {"characters": [{"name": "Jon", "expression": "wide-eyed, angry"}],
       "action": "Jon pointing, indoors",
       "dialogue": [{"speaker": "Jon", "text": "Get off the table!"}]}
    ]}"""
    schema = validate_schema(extract_json(raw))
    p0, p1 = schema["panels"]
    assert p0["characters"] == ["Garfield"], p0["characters"]          # unknown character removed
    # the prompt uses the training wording
    assert p0["prompt"].startswith("grfld, Garfield, a fat orange cat, with "), p0["prompt"]
    assert " eyes and " in p0["prompt"], p0["prompt"]
    assert "looks " not in p0["prompt"], p0["prompt"]
    # every character is named exactly once and keeps its action
    assert p0["prompt"].count("Garfield") == 1, p0["prompt"]
    assert "remote" in p0["prompt"], p0["prompt"]
    # same result as calling the training caption builder directly
    from garfield_diffusion.data.caption_builder import assemble_prompt as _asm
    calib = panel_to_prompt([{"name": "Jon", "expression": "wide-eyed, angry"},
                             {"name": "Garfield", "expression": "half-lidded, neutral"}],
                            "Jon pointing at Garfield at the kitchen table")
    assert calib == _asm([("Jon", "wide-eyed, angry", True),
                          ("Garfield", "half-lidded, neutral", True)],
                         {"Jon": ["pointing at the kitchen table"]}, [], bubble=False), calib
    assert "with wide-open eyes and angry" in calib and "with half-lidded eyes and neutral" in calib, calib
    assert p0["dialogue"][0]["speaker"] == "Garfield"
    assert p0["dialogue"][1]["speaker"] == "Garfield", "absent speaker should fall back to present char"
    assert p1["dialogue"][0]["speaker"] == "Jon"
    # requested cast and maximum number of characters
    assert parse_cast_request("Garfield and Odie only") == (["Garfield", "Odie"], True)
    assert parse_cast_request("just Garfield and Jon") == (["Garfield", "Jon"], True)
    assert parse_cast_request("Garfield steals lasagna") == (["Garfield"], False)
    assert parse_cast_request("a quiet rainy afternoon") == ([], False)
    crowd = validate_schema({"panels": [{"characters": [
        {"name": "Jon", "expression": "wide-eyed, neutral"},
        {"name": "Liz", "expression": "wide-eyed, smiling"},
        {"name": "Arlene", "expression": "wide-eyed, smiling"},
        {"name": "Garfield", "expression": "half-lidded, neutral"}],
        "action": "standing together indoors", "dialogue": []}]})["panels"][0]["characters"]
    assert len(crowd) == MAX_PANEL_CHARS and "Garfield" in crowd, crowd
    restr = validate_schema({"panels": [{"characters": [
        {"name": "Garfield", "expression": "half-lidded, neutral"},
        {"name": "Jon", "expression": "wide-eyed, neutral"}],
        "action": "at the kitchen table", "dialogue": []}]},
        allowed={"Garfield", "Odie"})["panels"][0]["characters"]
    assert restr == ["Garfield"], restr
    print("self-test passed\n")
    for i, p in enumerate(schema["panels"], 1):
        print(f"panel {i}: {p['prompt']}")
        for d in p["dialogue"]:
            print(f"   [{d['speaker']}] {d['text']}")


def main():
    ap = argparse.ArgumentParser(description="Write the script of a three-panel strip")
    ap.add_argument("--prompt", help="idea of the strip")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n-panels", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--out", default=None, help="output JSON file")
    ap.add_argument("--self-test", action="store_true", help="run the checks and exit")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return
    if not args.prompt:
        ap.error("--prompt is required (or use --self-test)")

    try:
        schema = make_schema(args.prompt, args.model, args.n_panels, args.seed, args.max_tokens)
    except ValueError as e:
        print("FAILED:", e)
        sys.exit(1)

    for i, p in enumerate(schema["panels"], 1):
        print(f"\npanel {i}: {p['prompt']}")
        for d in p["dialogue"]:
            print(f"   [{d['speaker']}] {d['text']}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
