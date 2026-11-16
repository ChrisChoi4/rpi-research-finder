"""Download recent publications by RPI-affiliated authors from OpenAlex.

OpenAlex (https://openalex.org) is a free, open index of research papers.
It's a cleaner source than scraping because every paper comes with authors,
affiliations, a year, and usually an abstract.

Usage:
    python -m src.scraper.openalex --since 2021-01-01 --max-results 2000

Output: data/raw/openalex.jsonl, one record per (paper, RPI author) pair.

Notes:
- Works without a key, but a free key (OPENALEX_API_KEY in .env) raises the
  rate limit. Get one at https://openalex.org/signup.
- Without a key, basic paging stops at 10,000 results, which is plenty here.
"""

import argparse
import json
import time

import requests

from src import config

API = "https://api.openalex.org"
OUTPUT_FILE = config.RAW_DIR / "openalex.jsonl"


def _get(path, params):
    params = dict(params)
    if config.OPENALEX_API_KEY:
        params["api_key"] = config.OPENALEX_API_KEY
    resp = requests.get(f"{API}{path}", params=params, headers={"User-Agent": config.USER_AGENT}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def find_rpi_institution_id():
    data = _get("/institutions", {"search": "Rensselaer Polytechnic Institute", "per_page": 5})
    for inst in data.get("results", []):
        if "rensselaer" in inst["display_name"].lower():
            print(f"Using institution: {inst['display_name']} ({inst['id']})")
            return inst["id"].rsplit("/", 1)[-1]  # e.g. "I123456789"
    raise RuntimeError("Couldn't find RPI in OpenAlex. Check the search term.")


def rebuild_abstract(inverted_index):
    """OpenAlex stores abstracts as {word: [positions]}. Turn that back into text."""
    if not inverted_index:
        return ""
    positions = [(pos, word) for word, spots in inverted_index.items() for pos in spots]
    return " ".join(word for _, word in sorted(positions))


def download(since, max_results):
    inst_id = find_rpi_institution_id()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    per_page = 100  # OpenAlex maximum
    page, fetched, written = 1, 0, 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:
        while fetched < max_results:
            data = _get("/works", {
                "filter": f"institutions.id:{inst_id},from_publication_date:{since},has_abstract:true",
                "select": "id,title,publication_year,abstract_inverted_index,authorships,primary_location",
                "per_page": per_page,
                "page": page,
            })
            works = data.get("results", [])
            if not works:
                break

            for w in works:
                abstract = rebuild_abstract(w.get("abstract_inverted_index"))
                landing = (w.get("primary_location") or {}).get("landing_page_url") or w["id"]
                # Keep only the authors affiliated with RPI.
                for a in w.get("authorships", []):
                    if not any(inst.get("id", "").endswith(inst_id) for inst in a.get("institutions", [])):
                        continue
                    record = {
                        "doc_id": f"{w['id'].rsplit('/', 1)[-1]}-{a['author']['id'].rsplit('/', 1)[-1]}",
                        "source": "openalex",
                        "url": landing,
                        "title": w.get("title") or "",
                        "text": f"{w.get('title') or ''}. {abstract}",
                        "year": w.get("publication_year"),
                        "professor": a["author"].get("display_name", ""),
                        "author_id": a["author"].get("id", ""),
                        # OpenAlex doesn't reliably give departments. Fill these in
                        # by joining with your scraped faculty list.
                        "department": "",
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1

            fetched += len(works)
            print(f"page {page}: {fetched} papers fetched, {written} records written")
            page += 1
            time.sleep(0.2)

    print(f"\nSaved {written} records to {OUTPUT_FILE}")
    print("Heads up: RPI authors include grad students and postdocs. Filter to faculty "
          "by matching names against your scraped faculty list.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", default="2021-01-01", help="earliest publication date (YYYY-MM-DD)")
    parser.add_argument("--max-results", type=int, default=2000)
    args = parser.parse_args()
    download(args.since, args.max_results)
