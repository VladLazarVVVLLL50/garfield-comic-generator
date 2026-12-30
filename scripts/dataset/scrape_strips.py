"""Download the Garfield daily strips from the Garfield fan wiki.

The list of months is read from the wiki through the MediaWiki API, then every strip is
saved as <out-dir>/garfield_archive/images/<year>/<date>.<ext> and added to manifest.csv.
Files that already exist are skipped, so the script can be interrupted and restarted.

The strips are protected by copyright; use them for research only.

Usage:
    python scripts/dataset/scrape_strips.py --out-dir data/raw
"""

import argparse
import csv
import os
import re
from datetime import datetime
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://garfield.fandom.com"
API = urljoin(BASE, "/api.php")

OUT_ROOT = "garfield_archive"
IMG_ROOT = os.path.join(OUT_ROOT, "images")
MANIFEST = os.path.join(OUT_ROOT, "manifest.csv")


def api_parse_page_html(page_title: str, timeout: int = 30) -> str:
    """Rendered HTML of a wiki page, given its title (e.g. "January_1978")."""
    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text",
        "format": "json",
    }

    r = requests.get(API, params=params, timeout=timeout)
    r.raise_for_status()

    data = r.json()
    return data["parse"]["text"]["*"]


def get_garfield_month_links() -> list[tuple[str, str]]:
    """List of (month label, page URL) read from the Garfield table of the index page."""
    html = api_parse_page_html("List_of_comic_strip_pages")
    soup = BeautifulSoup(html, "html.parser")

    tables = soup.select("div.mw-parser-output table.wikitable")

    garfield_table = None
    for t in tables:
        text = t.get_text(" ", strip=True)
        # The index page lists several comics; Garfield starts in 1978.
        if "Garfield" in text and "1978" in text and t.select("ul li a[href^='/wiki/']"):
            garfield_table = t
            break

    if garfield_table is None:
        raise RuntimeError("Garfield table not found")

    month_links = []
    for a in garfield_table.select("ul li a[href^='/wiki/']"):
        label = a.get_text(" ", strip=True)
        full_url = urljoin(BASE, a["href"])
        month_links.append((label, full_url))

    return month_links


def wiki_url_to_title(wiki_url: str) -> str:
    """https://garfield.fandom.com/wiki/January_1978 -> January_1978"""
    return wiki_url.split("/wiki/", 1)[1]


def parse_month_page(month_page_title: str) -> list[tuple[str, str]]:
    """List of (date text, image URL) for one month.

    On the page, each date is a <dd> element followed by a <dd> with the image link.
    """
    html = api_parse_page_html(month_page_title)
    soup = BeautifulSoup(html, "html.parser")

    dds = soup.find_all("dd")
    pairs: list[tuple[str, str]] = []

    i = 0
    while i < len(dds) - 1:
        date_tag = dds[i].find("b")
        if date_tag:
            date_text = date_tag.get_text(strip=True).rstrip(":").strip()

            next_dd = dds[i + 1]
            file_link = next_dd.select_one("span[typeof='mw:File'] a[href]")

            if file_link:
                image_page_url = urljoin(BASE, file_link["href"])
                pairs.append((date_text, image_page_url))

            i += 2
        else:
            i += 1

    return pairs


def parse_date(date_text: str) -> datetime:
    m = re.search(r"([A-Za-z]+ \d{1,2}, \d{4})", date_text)
    if not m:
        raise ValueError(f"Could not parse date from: {date_text!r}")
    clean = m.group(1)
    return datetime.strptime(clean, "%B %d, %Y")


def guess_extension_from_url(url: str) -> str:
    m = re.search(r"\.(gif|png|jpg|jpeg|webp)(?:/|$|\?)", url, flags=re.IGNORECASE)
    if m:
        ext = m.group(1).lower()
        return "jpg" if ext == "jpeg" else ext
    return "img"


def download_file(url: str, out_path: str, timeout: int = 60) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(out_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)


def ensure_manifest_header():
    os.makedirs(IMG_ROOT, exist_ok=True)
    if not os.path.exists(MANIFEST):
        with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["date", "year", "local_path", "source_url"])


def append_manifest_row(date_iso: str, year: int, local_path: str, source_url: str):
    with open(MANIFEST, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([date_iso, year, local_path, source_url])


def build_archive():
    ensure_manifest_header()

    months = get_garfield_month_links()

    for label, month_url in months:
        month_title = wiki_url_to_title(month_url)
        print(f"\n== Month: {label} ({month_title}) ==")

        pairs = parse_month_page(month_title)
        print("pairs:", len(pairs))

        for date_text, image_url in pairs:
            dt = parse_date(date_text)
            date_iso = dt.strftime("%Y-%m-%d")
            year = dt.year

            ext = guess_extension_from_url(image_url)

            year_dir = os.path.join(IMG_ROOT, str(year))
            out_path = os.path.join(year_dir, f"{date_iso}.{ext}")

            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                continue

            try:
                download_file(image_url, out_path)
                append_manifest_row(date_iso, year, out_path, image_url)
                print("saved:", out_path)
            except Exception as e:
                print("FAILED:", date_iso, image_url, "->", e)


def main():
    ap = argparse.ArgumentParser(description="Download the Garfield daily strips")
    ap.add_argument("--out-dir", default="data/raw", help="folder that will contain garfield_archive/")
    args = ap.parse_args()

    # The paths in manifest.csv are relative to this folder.
    os.makedirs(args.out_dir, exist_ok=True)
    os.chdir(args.out_dir)
    build_archive()


if __name__ == "__main__":
    main()
