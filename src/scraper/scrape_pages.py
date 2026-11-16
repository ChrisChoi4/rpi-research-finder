"""Scrape faculty, lab, and department pages listed in data/seed_urls.txt.

Usage:
    python -m src.scraper.scrape_pages
    python -m src.scraper.scrape_pages --seeds data/seed_urls.txt --delay 2

Output: data/raw/pages.jsonl, one JSON record per page.

The scraper is polite on purpose: it checks robots.txt, identifies itself,
and waits between requests so it doesn't load RPI's servers.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from urllib import robotparser
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from src import config

OUTPUT_FILE = config.RAW_DIR / "pages.jsonl"
_robots_cache = {}


def allowed_by_robots(url):
    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    if base not in _robots_cache:
        rp = robotparser.RobotFileParser()
        rp.set_url(base + "/robots.txt")
        try:
            rp.read()
        except Exception:
            rp = None  # robots.txt unreachable; treat as allowed
        _robots_cache[base] = rp
    rp = _robots_cache[base]
    return True if rp is None else rp.can_fetch(config.USER_AGENT, url)


def extract_text(html):
    """Pull the readable text out of a page, skipping menus and footers."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    title = soup.title.get_text(strip=True) if soup.title else ""
    text = " ".join(main.get_text(separator=" ").split())
    return title, text


def parse_faculty_fields(url, title, text):
    """TODO: make this site-specific.

    Every department formats pages differently, so the professor's name and
    department usually need custom rules (for example a specific CSS class).
    For now this guesses from the page title and leaves department blank.
    Fill these in by hand for a first pass if that's faster.
    """
    professor = title.split("|")[0].split(" - ")[0].strip()
    return {"professor": professor, "department": ""}


def scrape(seed_file, delay):
    urls = [
        line.strip()
        for line in open(seed_file, encoding="utf-8")
        if line.strip() and not line.strip().startswith("#")
    ]
    if not urls:
        print(f"No URLs found in {seed_file}. Add some and run again.")
        return

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": config.USER_AGENT}
    saved = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        for i, url in enumerate(urls, 1):
            if not allowed_by_robots(url):
                print(f"[{i}/{len(urls)}] skipped (robots.txt): {url}")
                continue
            try:
                resp = requests.get(url, headers=headers, timeout=20)
                resp.raise_for_status()
            except requests.RequestException as e:
                print(f"[{i}/{len(urls)}] failed: {url} ({e})")
                continue

            title, text = extract_text(resp.text)
            record = {
                "doc_id": f"page-{i}",
                "source": "web",
                "url": url,
                "title": title,
                "text": text,
                "year": None,
                "scraped_at": datetime.now(timezone.utc).isoformat(),
                **parse_faculty_fields(url, title, text),
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            saved += 1
            print(f"[{i}/{len(urls)}] saved: {url} ({len(text)} chars)")
            time.sleep(delay)

    print(f"\nSaved {saved} pages to {OUTPUT_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default=str(config.DATA_DIR / "seed_urls.txt"))
    parser.add_argument("--delay", type=float, default=2.0, help="seconds to wait between requests")
    args = parser.parse_args()
    scrape(args.seeds, args.delay)
