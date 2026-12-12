"""Step 2: split profiles into chunks and build embeddings.

Usage:
    python step2_build_embeddings.py                              # main model
    python step2_build_embeddings.py --model all-mpnet-base-v2    # a specific model
    python step2_build_embeddings.py --all                        # every model in EVALUATION_MODELS

Writes data/chunks.csv and data/embeddings_<model>.npy.
"""

import argparse

import numpy as np
import pandas as pd

import settings


def build_profile_text(professor):
    # Research goes first so it lands in the first chunk.
    parts = [
        f"{professor['name']}, {professor['department']}.",
        professor["research"],
        professor["about"],
    ]
    if professor["publications"]:
        parts.append("Publications: " + professor["publications"].replace(" | ", ". "))
    return " ".join(part for part in parts if part)


def split_into_chunks(text, words_per_chunk, overlap=30):
    """Split text into overlapping chunks of about words_per_chunk words."""
    words = text.split()
    if len(words) <= words_per_chunk:
        return [" ".join(words)]

    chunks = []
    overlap = min(overlap, words_per_chunk // 5)
    step = words_per_chunk - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + words_per_chunk]))
        if start + words_per_chunk >= len(words):
            break
    return chunks


def make_chunks_table(faculty):
    rows = []
    for row_number, professor in faculty.iterrows():
        for chunk in split_into_chunks(build_profile_text(professor), settings.WORDS_PER_CHUNK):
            rows.append({"faculty_row": row_number, "name": professor["name"], "chunk_text": chunk})
    return pd.DataFrame(rows, columns=["faculty_row", "name", "chunk_text"])


def build_embeddings(model_name):
    from sentence_transformers import SentenceTransformer

    if not settings.FACULTY_FILE.exists():
        raise SystemExit(f"Couldn't find {settings.FACULTY_FILE}. Run step1_scrape_faculty.py first.")

    faculty = pd.read_csv(settings.FACULTY_FILE).fillna("")
    chunks = make_chunks_table(faculty)
    chunks.to_csv(settings.CHUNKS_FILE, index=False)
    print(f"{len(faculty)} professors split into {len(chunks)} chunks -> {settings.CHUNKS_FILE}")

    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)

    # Normalized so a dot product equals cosine similarity.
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
