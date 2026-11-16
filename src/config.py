"""Shared paths and settings. Values come from the .env file (see .env.example)."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv not installed; fall back to real environment variables
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"

# Combined document file produced by the scrapers.
DOCUMENTS_FILE = PROCESSED_DIR / "documents.jsonl"
SAMPLE_DOCUMENTS_FILE = SAMPLE_DIR / "sample_documents.jsonl"

# Search index files produced by src/index/build_index.py
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
EMBEDDINGS_FILE = PROCESSED_DIR / "embeddings.npy"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "").strip()
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "").strip()

USER_AGENT = "RPI-Research-Finder class project" + (f" ({CONTACT_EMAIL})" if CONTACT_EMAIL else "")


def documents_path():
    """Use the real scraped data if it exists, otherwise the placeholder sample."""
    return DOCUMENTS_FILE if DOCUMENTS_FILE.exists() else SAMPLE_DOCUMENTS_FILE
