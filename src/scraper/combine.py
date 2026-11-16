"""Merge everything in data/raw/*.jsonl into data/processed/documents.jsonl.

Usage:
    python -m src.scraper.combine

Every record needs at least: doc_id, professor, department, title, text, url, year, source.
Records with no text or no professor are dropped.
"""

import json

from src import config

REQUIRED = ["doc_id", "professor", "department", "title", "text", "url", "year", "source"]


def combine():
    raw_files = sorted(config.RAW_DIR.glob("*.jsonl"))
    if not raw_files:
        print(f"No .jsonl files in {config.RAW_DIR}. Run a scraper first.")
        return

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    seen, kept, dropped = set(), 0, 0
    with open(config.DOCUMENTS_FILE, "w", encoding="utf-8") as out:
        for path in raw_files:
            for line in open(path, encoding="utf-8"):
                rec = json.loads(line)
                if not rec.get("text") or not rec.get("professor") or rec.get("doc_id") in seen:
                    dropped += 1
                    continue
                seen.add(rec["doc_id"])
                out.write(json.dumps({k: rec.get(k) for k in REQUIRED}, ensure_ascii=False) + "\n")
                kept += 1
        print(f"Combined {len(raw_files)} files: kept {kept}, dropped {dropped}")
    print(f"Wrote {config.DOCUMENTS_FILE}")


if __name__ == "__main__":
    combine()
