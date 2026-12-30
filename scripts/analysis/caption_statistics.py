"""Statistics and charts of the final panel captions.

Reads data/sdxl_panels/metadata.full.jsonl, prints the numbers and writes four charts to
figures/: character frequency, characters per panel, most frequent words and the
distribution of the expression menu. Chart labels are in Romanian, as in the thesis.

Usage:
    python scripts/analysis/caption_statistics.py
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from garfield_diffusion.data.caption_builder import parse_caption
from garfield_diffusion.data.expression_taxonomy import EYES, MOUTH, snap_axes

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "data/sdxl_panels/metadata.full.jsonl"

CAST_ORDER = ["Garfield", "Jon", "Odie", "Liz", "Arlene", "Nermal"]

# Words that belong to the caption format or carry no content.
SCAFFOLD = {"grfld", "looks", "speech", "bubble"}
STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "at", "with", "for", "is",
    "are", "his", "her", "its", "their", "into", "onto", "up", "down", "over", "under",
    "by", "as", "from", "while", "both", "out", "off", "near", "next", "front", "behind",
}
WORD_RE = re.compile(r"[a-z][a-z'-]+")


def load_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def char_frequency(rows):
    freq = Counter(c for r in rows for c in (r.get("characters") or []))
    return freq


def chars_per_panel(rows):
    return Counter(r.get("n_characters", len(r.get("characters") or [])) for r in rows)


def common_words(rows):
    """Content words in the actions and expressions of all captions."""
    c = Counter()
    for r in rows:
        for w in WORD_RE.findall((r.get("visual") or "").lower()):
            if w in SCAFFOLD or w in STOP:
                continue
            c[w] += 1
    return c


def expression_marginals(rows):
    eye, mouth = Counter(), Counter()
    per_char = {}
    for r in rows:
        chars, _action, _bubble = parse_caption(r.get("text", ""))
        for name, expr in chars:
            if not expr:
                continue
            e, m = snap_axes(expr)
            eye[e] += 1
            mouth[m] += 1
            per_char.setdefault(name, Counter())[(e, m)] += 1
    return eye, mouth, per_char


def ro(n: int) -> str:
    """Romanian number format: 20445 -> '20.445'."""
    return f"{n:,}".replace(",", ".")


def barh(ax, labels, values, title, color="#E8A33D"):
    y = range(len(labels))
    ax.barh(list(y), values, color=color)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_title(title)
    for i, v in enumerate(values):
        ax.text(v, i, f" {ro(v)}", va="center", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description="Statistics and charts of the panel captions")
    ap.add_argument("--metadata", default=str(META))
    ap.add_argument("--out-dir", default=str(ROOT / "figures"))
    args = ap.parse_args()
    figs = Path(args.out_dir)
    figs.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.metadata)
    n = len(rows)
    ok = sum(1 for r in rows if r.get("parse_ok", True))
    bubble = sum(1 for r in rows if (r.get("dialogue") or "").strip())
    print(f"\n{n:,} captions | parse_ok {ok:,} ({ok/n*100:.1f}%) | "
          f"dialogue present {bubble:,} ({bubble/n*100:.1f}%)\n")

    freq = char_frequency(rows)
    print("Panels with each character:")
    for name in CAST_ORDER:
        print(f"  {name:9s} {freq.get(name,0):6,d}  ({freq.get(name,0)/n*100:4.1f}% of panels)")
    other = sum(v for k, v in freq.items() if k not in CAST_ORDER)
    if other:
        print(f"  (other    {other:6,d})")

    cpp = chars_per_panel(rows)
    print("\nCharacters per panel:")
    for k in sorted(cpp):
        print(f"  {k} char(s): {cpp[k]:6,d}  ({cpp[k]/n*100:4.1f}%)")

    words = common_words(rows)
    print("\nMost frequent words:")
    for w, c in words.most_common(25):
        print(f"  {w:14s} {c:6,d}")

    eye, mouth, per_char = expression_marginals(rows)
    etot, mtot = sum(eye.values()), sum(mouth.values())
    print(f"\nExpressions ({etot:,} faces):")
    print("  eyes: ", ", ".join(f"{e} {eye[e]/etot*100:.0f}%" for e in EYES if eye[e]))
    print("  mouth:", ", ".join(f"{m} {mouth[m]/mtot*100:.0f}%" for m in MOUTH if mouth[m]))
    for name in CAST_ORDER:
        c = per_char.get(name)
        if c:
            top = ", ".join(f"{e}/{m} {v}" for (e, m), v in c.most_common(3))
            print(f"  {name:9s} top: {top}")

    # Character frequency
    fig, ax = plt.subplots(figsize=(7, 3.2))
    names = [n_ for n_ in CAST_ORDER if freq.get(n_)]
    barh(ax, names, [freq[n_] for n_ in names],
         f"Apariții ale personajelor în cele {ro(n)} de cadre")
    ax.set_xlabel("cadre")
    fig.tight_layout()
    fig.savefig(figs / "char_frequency.png", dpi=150)
    plt.close(fig)

    # Characters per panel
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ks = sorted(k for k in cpp if k <= 4)
    vals = [cpp[k] for k in ks]
    ax.bar([str(k) for k in ks], vals, color="#5B8FB9")
    for i, v in enumerate(vals):
        ax.text(i, v, ro(v), ha="center", va="bottom", fontsize=8)
    ax.set_title("Personaje din distribuție per cadru")
    ax.set_xlabel("număr de personaje")
    ax.set_ylabel("cadre")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(figs / "chars_per_panel.png", dpi=150)
    plt.close(fig)

    # Most frequent words
    fig, ax = plt.subplots(figsize=(7, 6))
    top = words.most_common(25)
    barh(ax, [w for w, _ in top], [c for _, c in top],
         "Cele mai frecvente cuvinte de conținut din corpusul de descrieri", color="#8BBF6E")
    ax.set_xlabel("apariții")
    fig.tight_layout()
    fig.savefig(figs / "common_words.png", dpi=150)
    plt.close(fig)

    # Expression menu
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    es = [e for e in EYES if eye[e]]
    a1.bar(es, [eye[e] for e in es], color="#C97BB0")
    a1.set_title(f"Starea ochilor  (n={ro(etot)})")
    a1.set_ylabel("instanțe")
    ms = [m for m in MOUTH if mouth[m]]
    a2.bar(ms, [mouth[m] for m in ms], color="#E0995E")
    a2.set_title(f"Starea gurii  (n={ro(mtot)})")
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle("Taxonomia închisă a expresiilor (ochi × gură) — distribuția în corpus")
    fig.tight_layout()
    fig.savefig(figs / "expression_taxonomy.png", dpi=150)
    plt.close(fig)

    print(f"\nFigures written to {figs}/:")
    for f in ("char_frequency", "chars_per_panel", "common_words", "expression_taxonomy"):
        print(f"  {f}.png")


if __name__ == "__main__":
    main()
