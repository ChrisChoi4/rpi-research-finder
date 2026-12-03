"""
step2_build_embeddings.py
-------------------------
STEP 2: Turn every professor's text into embeddings (lists of numbers that capture meaning),
so the website can compare them to whatever the user types.

How to run (after step 1):
    python step2_build_embeddings.py                              # builds the main model (used by the website)
    python step2_build_embeddings.py --model all-mpnet-base-v2    # builds one specific model
    python step2_build_embeddings.py --all                        # builds every model in EVALUATION_MODELS

The first run downloads the model from the internet (about 90 MB for MiniLM). After that it's saved.

Output:
    data/chunks.csv                      the text pieces that were embedded (same for every model)
    data/embeddings_<model name>.npy     one row of numbers for each row in chunks.csv

Why chunks?
    Embedding models only read a limited amount of text (MiniLM reads roughly 200 words).
    A professor's bio + research + publications is often longer than that, so we split it
    into ~150-word pieces ("chunks") and embed each piece. When someone searches, a
    professor's score is the score of their BEST matching chunk.
"""

import argparse

import numpy as np
import pandas as pd

import settings


def build_profile_text(professor):
    """Combine the useful columns of one professor into one block of text.

    Research comes first so it lands in the first chunk, since it's the most useful part.
    """
    parts = [
        f"{professor['name']}, {professor['department']}.",
        professor["research"],
        professor["about"],
    ]
    if professor["publications"]:
        parts.append("Publications: " + professor["publications"].replace(" | ", ". "))
    return " ".join(part for part in parts if part)


def split_into_chunks(text, words_per_chunk, overlap=30):
    """Split text into pieces of about `words_per_chunk` words.

    Neighboring chunks share `overlap` words, so a sentence that falls on a boundary
    still appears whole in at least one chunk.
    """
    words = text.split()
    if len(words) <= words_per_chunk:
        return [" ".join(words)]

    chunks = []
    overlap = min(overlap, words_per_chunk // 5)  # keeps the overlap small if you set a small chunk size
    step = words_per_chunk - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + words_per_chunk]))
        if start + words_per_chunk >= len(words):
            break  # this chunk already reached the end of the text
    return chunks


def make_chunks_table(faculty):
    """Build a table with one row per chunk, remembering which professor each chunk came from."""
    rows = []
    for row_number, professor in faculty.iterrows():
        for chunk in split_into_chunks(build_profile_text(professor), settings.WORDS_PER_CHUNK):
            rows.append({"faculty_row": row_number, "name": professor["name"], "chunk_text": chunk})
    return pd.DataFrame(rows, columns=["faculty_row", "name", "chunk_text"])


def build_embeddings(model_name):
    # Imported here (not at the top) because loading the library takes a few seconds.
    from sentence_transformers import SentenceTransformer

    if not settings.FACULTY_FILE.exists():
        raise SystemExit(f"Couldn't find {settings.FACULTY_FILE}. Run step1_scrape_faculty.py first.")

    # .fillna("") turns empty cells into empty text instead of NaN, which would break the text joining.
    faculty = pd.read_csv(settings.FACULTY_FILE).fillna("")
    chunks = make_chunks_table(faculty)
    chunks.to_csv(settings.CHUNKS_FILE, index=False)
    print(f"{len(faculty)} professors split into {len(chunks)} chunks -> {settings.CHUNKS_FILE}")

    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)

    # normalize_embeddings=True scales every vector to length 1. That way a simple dot
    # product between two vectors equals their cosine similarity (used in search_engine.py).
    embeddings = model.encode(
        chunks["chunk_text"].tolist(),
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32,
    )

    output_file = settings.embeddings_file(model_name)
    np.save(output_file, embeddings.astype(np.float32))
    print(f"Saved embeddings with shape {embeddings.shape} -> {output_file}")
    print("(shape = number of chunks x numbers per chunk)\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build embeddings for the faculty data")
    parser.add_argument("--model", default=settings.MAIN_MODEL, help="which sentence-transformers model to use")
    parser.add_argument("--all", action="store_true", help="build every model listed in EVALUATION_MODELS")
    arguments = parser.parse_args()

    models_to_build = settings.EVALUATION_MODELS if arguments.all else [arguments.model]
    for name in models_to_build:
        build_embeddings(name)
