"""Collect the vocabulary of the training captions and check strip prompts against it.

Prompts work best when they reuse expressions and scene descriptions that occur in the
training captions. The script counts both, writes them to a JSON file and, with --lint,
reports every part of a strips file that is rare or missing in the captions.

Usage:
    python scripts/analysis/mine_prompt_bank.py
    python scripts/analysis/mine_prompt_bank.py --lint configs/prompts/strips_v3.yaml
"""

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

from garfield_diffusion.data.caption_builder import EPITHETS, parse_caption

DEFAULT_METADATA = "data/sdxl_panels/metadata.full.jsonl"
DEFAULT_BANK = "outputs/prompt_bank.json"
MIN_COUNT = 5          # occurrences needed for an expression or a scene
TAIL_FRACTION = 0.05   # rare characters: share of their own panels instead

# Expressions that describe something drawn, as opposed to a mood.
GEOM_RE = re.compile(
    r"wide-eyed|wide eyed|half-lidded|eyes? (?:half-)?closed|half-closed eyes|closed eyes|"
    r"mouth open|open mouth|mouth wide|tongue (?:out|sticking)|point|"
    r"arms? (?:crossed|raised|outstretched|up|spread)|hand on chin|hands? on hips|"
    r"grin|frown|shout|yell|drool|bark|pant|smirk|eyebrow|lips? (?:pursed|puckered)|"
    r"teeth|jaw|Zzz|sleeping|squint|glare|wink|gritted|scowl|gasp|crying|tears|"
    r"looking (?:up|down)|lying down|slumped|leaning", re.I)
GESTURE_RE = re.compile(
    r"\b(?:pointing|gesturing|leaning|waving|hugging|kicking|grabbing|reaching|"
    r"shouting|jumping|throwing)\b", re.I)


def mine(metadata_path):
    """Count expressions, actions and scenes in the captions.

    Also returns the expressions that describe drawn features, the actions that contain a
    gesture, and how moods and dialogue are distributed over the three panels.
    """
    rows = [json.loads(l) for l in open(metadata_path, encoding="utf-8")]
    expressions = {c: Counter() for c in EPITHETS}
    actions = Counter()
    pair_actions = {}
    char_rows = Counter()
    arc_mood = {c: {} for c in EPITHETS}  # name -> mood -> count per panel
    panel_totals = [0, 0, 0]
    dialogue_hits = [0, 0, 0]
    for r in rows:
        chars, action, _ = parse_caption(r["text"])
        names = sorted({n for n, _ in chars})
        pi = r.get("panel")
        if pi in (1, 2, 3):
            panel_totals[pi - 1] += 1
            if (r.get("dialogue") or "").strip():
                dialogue_hits[pi - 1] += 1
        for n, expr in chars:
            expressions[n][expr] += 1
            if pi in (1, 2, 3):
                mood = expr.split(",")[0].strip()
                arc_mood[n].setdefault(mood, [0, 0, 0])[pi - 1] += 1
        for n in names:
            char_rows[n] += 1
        if action:
            for clause in (c.strip() for c in action.split(";") if c.strip()):
                actions[clause] += 1
                if len(names) > 1:
                    key = "+".join(names)
                    pair_actions.setdefault(key, Counter())[clause] += 1
    trim = lambda cnt: {k: v for k, v in cnt.most_common() if v >= 2}
    top_moods = lambda d: dict(sorted(d.items(), key=lambda kv: -sum(kv[1]))[:10])
    return {
        "source": str(metadata_path),
        "n_rows": len(rows),
        "char_rows": dict(char_rows),
        "expressions": {c: trim(e) for c, e in expressions.items()},
        "geom_expressions": {c: {e: n for e, n in trim(e_).items() if GEOM_RE.search(e)}
                             for c, e_ in expressions.items()},
        "actions": trim(actions),
        "gesture_actions": {a: n for a, n in trim(actions).items() if GESTURE_RE.search(a)},
        "pair_actions": {k: trim(v) for k, v in pair_actions.items()},
        "arc": {
            "mood_by_panel": {c: top_moods(m) for c, m in arc_mood.items() if m},
            "panel_totals": panel_totals,
            "dialogue_rate": [round(h / max(t, 1), 3)
                              for h, t in zip(dialogue_hits, panel_totals)],
        },
    }


def expr_threshold(bank, name):
    """Occurrences needed for an expression; lower for characters with few panels."""
    rows = bank["char_rows"].get(name, 0)
    return min(MIN_COUNT, max(2, math.ceil(TAIL_FRACTION * rows)))


def lint(bank, strips_path):
    """Check a strips file; returns (errors, notes)."""
    strips = yaml.safe_load(open(strips_path))
    bad, notes = [], []
    for strip in strips:
        sname = strip["name"]
        for cname, epithet in strip["cast"].items():
            if cname not in EPITHETS:
                bad.append(f"[{sname}] unknown character {cname!r}")
            elif epithet != EPITHETS[cname]:
                bad.append(f"[{sname}] {cname} epithet differs from training "
                           f"({epithet!r} != {EPITHETS[cname]!r})")
        for i, panel in enumerate(strip["panels"]):
            for cname, expr in panel["chars"].items():
                n = bank["expressions"].get(cname, {}).get(expr, 0)
                need = expr_threshold(bank, cname)
                if n < need:
                    bad.append(f"[{sname} p{i}] {cname} expression {expr!r}: "
                               f"{n} occurrences in data (need >={need})")
                elif not GEOM_RE.search(expr):
                    notes.append(f"[{sname} p{i}] {cname} {expr!r}: no drawn "
                                 f"feature, may have no effect on the image")
            scene = panel["scene"]
            n = bank["actions"].get(scene, 0)
            if n < MIN_COUNT:
                bad.append(f"[{sname} p{i}] scene {scene!r}: {n} occurrences "
                           f"in data (need >={MIN_COUNT})")
    return bad, notes


def main():
    p = argparse.ArgumentParser(description="Collect the caption vocabulary and check strip prompts")
    p.add_argument("--metadata", default=DEFAULT_METADATA)
    p.add_argument("--bank", default=DEFAULT_BANK, help="output JSON path")
    p.add_argument("--lint", default=None, metavar="STRIPS_YAML",
                   help="also check this strips file")
    args = p.parse_args()

    bank = mine(args.metadata)
    Path(args.bank).parent.mkdir(parents=True, exist_ok=True)
    with open(args.bank, "w", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=1)
    print(f"bank: {args.bank} ({bank['n_rows']} rows; "
          f"{sum(len(v) for v in bank['expressions'].values())} expressions, "
          f"{len(bank['actions'])} action clauses)")

    if args.lint:
        bad, notes = lint(bank, args.lint)
        for note in notes:
            print(f"  note: {note}")
        if bad:
            print(f"\n{args.lint}: {len(bad)} part(s) not found in the captions:")
            for b in bad:
                print(f"  {b}")
            sys.exit(1)
        print(f"{args.lint}: all parts occur in the captions.")


if __name__ == "__main__":
    main()