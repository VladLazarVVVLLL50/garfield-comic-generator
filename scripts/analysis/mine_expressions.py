"""Measure how varied the free-text facial expressions of a caption file are.

This analysis led to the closed expression menu. For every character it prints the number
of different expression texts, the most frequent ones, and the share that describes a
drawn feature (eyes, mouth, brows) instead of only a mood.

Usage:
    python scripts/analysis/mine_expressions.py --metadata data/sdxl_panels/metadata.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from garfield_diffusion.data.caption_builder import parse_caption

# Drawn features and the words that describe them. Mood words are left out on purpose.
TAXONOMY = {
    "eyes-closed": [r"eyes?\s*(are\s*)?closed", r"closed\s*eyes", r"eyes?\s*shut", r"\bsquint"],
    "half-lidded": [r"half[\s-]*lidded", r"\blidded\b", r"heavy[\s-]*lidded", r"droopy[\s-]*eyed", r"half[\s-]*closed"],
    "wide-eyed":   [r"wide[\s-]*eyed", r"eyes?\s*wide", r"wide[\s-]*open\s*eyes", r"bulging\s*eyes", r"\bbug[\s-]*eyed"],
    "mouth-open":  [r"mouth\s*(is\s*)?open", r"open\s*mouth", r"mouth\s*agape", r"\bagape", r"\bgasp", r"shout", r"yell", r"scream", r"jaw\s*drop"],
    "grin":        [r"\bgrin", r"\bsmil", r"\bsmirk", r"\bbeaming", r"toothy", r"\bcheery\s*smile"],
    "frown":       [r"\bfrown", r"\bscowl", r"\bgrimac", r"\bpout", r"downturned", r"\bglar", r"\bsneer"],
    "tongue-out":  [r"\btongue", r"\bdrool", r"\bpant", r"slobber", r"lolling", r"\bslurp"],
    "raised-brow": [r"raised\s*(eye)?brow", r"\beyebrow", r"\bquizzic", r"\bskeptic", r"\barched\s*brow"],
    "teeth-bared": [r"gritted\s*teeth", r"bared\s*teeth", r"clenched\s*teeth", r"\bsnarl", r"gnash", r"teeth\s*show"],
}
_TAX = {cls: [re.compile(p, re.I) for p in pats] for cls, pats in TAXONOMY.items()}


def classify(expr: str) -> set[str]:
    """Drawn features mentioned in the expression."""
    return {cls for cls, pats in _TAX.items() if any(p.search(expr) for p in pats)}


def sub_labels(expr: str):
    """Split 'smug, half-lidded' into its parts."""
    return [s.strip().lower() for s in expr.split(",") if s.strip()]


def main():
    ap = argparse.ArgumentParser(description="Measure the variety of free-text expressions")
    ap.add_argument("--metadata", default="data/sdxl_panels/metadata.full.jsonl")
    meta = Path(ap.parse_args().metadata)
    if not meta.exists():
        sys.exit(f"missing {meta}")
    rows = [json.loads(l) for l in open(meta, encoding="utf-8") if l.strip()]

    raw_by_char = defaultdict(Counter)
    sub_by_char = defaultdict(Counter)
    sub_global = Counter()
    cls_by_char = defaultdict(Counter)
    unmapped_by_char = defaultdict(Counter)
    n_inst = Counter()

    for r in rows:
        chars, _action, _bubble = parse_caption(r.get("text", ""))
        for name, expr in chars:
            if not expr:
                continue
            n_inst[name] += 1
            raw_by_char[name][expr.lower()] += 1
            for s in sub_labels(expr):
                sub_by_char[name][s] += 1
                sub_global[s] += 1
            hits = classify(expr)
            if hits:
                for c in hits:
                    cls_by_char[name][c] += 1
            else:
                unmapped_by_char[name][expr.lower()] += 1

    order = [c for c, _ in n_inst.most_common()]

    print(f"\n{'='*78}\n{len(rows)} panels | expressions: {sum(n_inst.values())}\n{'='*78}")
    print("\nDifferent expression texts per character:")
    for c in order:
        print(f"  {c:9s} {n_inst[c]:6d} instances | {len(raw_by_char[c]):5d} distinct "
              f"({len(raw_by_char[c])/max(n_inst[c],1)*100:4.1f}% unique)")

    print(f"\n{'='*78}\nMost frequent parts of expressions\n{'='*78}")
    for lbl, n in sub_global.most_common(60):
        print(f"  {n:6d}  {lbl}")

    print(f"\n{'='*78}\nExpressions that describe a drawn feature\n{'='*78}")
    for c in order:
        tot = n_inst[c]
        mapped = tot - sum(unmapped_by_char[c].values())
        print(f"\n  -- {c} ({tot} instances) -- drawn feature: {mapped/max(tot,1)*100:4.1f}%")
        for cls, n in cls_by_char[c].most_common():
            print(f"       {cls:12s} {n:6d}  ({n/max(tot,1)*100:4.1f}%)")
        top_unmapped = unmapped_by_char[c].most_common(8)
        if top_unmapped:
            print("       mood only: " +
                  ", ".join(f"{lbl}×{n}" for lbl, n in top_unmapped))

    print(f"\n{'='*78}\nMost frequent expressions per character\n{'='*78}")
    for c in order:
        print(f"\n  -- {c} --")
        for expr, n in raw_by_char[c].most_common(15):
            print(f"     {n:5d}  {expr}")


if __name__ == "__main__":
    main()
