"""Split documents into chunks and compute embeddings for semantic search.

Usage:
    python -m src.index.build_index

Reads data/processed/documents.jsonl (or the placeholder sample if that doesn't exist yet)
and writes data/processed/chunks.jsonl and data/processed/embeddings.npy.

The keyword baseline (TF-IDF) doesn't need this step. It builds itself at search time.
"""

import json

import numpy as np

from src import config


def load_documents(path=None):
    path = path or config.documents_path()
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def chunk_text(text, size=200, overlap=40):
    """Split long text into overlapping windows of about `size` words.

    Embedding models work best on short passages, and a long faculty page
    often covers several unrelated topics.
    """
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - overlap, step)]


def make_chunks(documents):
    chunks = []
    for doc in documents:
        for j, piece in enumerate(chunk_text(doc["text"])):
            chunk = {k: v for k, v in doc.items() if k != "text"}
            chunk.update({"chunk_id": f"{doc['doc_id']}#{j}", "text": piece})
            chunks.append(chunk)
    return chunks


def embed(texts, model_name=None):
    from sentence_transformers import SentenceTransformer  # imported here so keyword search works without it

    model = SentenceTransformer(model_name or config.EMBEDDING_MODEL)
    # normalize_embeddings=True means a dot product equals cosine similarity
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=True)


def build():
    source = config.documents_path()
    documents = load_documents(source)
    chunks = make_chunks(documents)
    print(f"Loaded {len(documents)} documents from {source}, split into {len(chunks)} chunks")

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    vectors = embed([c["text"] for c in chunks])
    np.save(config.EMBEDDINGS_FILE, vectors.astype(np.float32))
    print(f"Saved {vectors.shape[0]} embeddings ({vectors.shape[1]} dims) to {config.EMBEDDINGS_FILE}")


if __name__ == "__main__":
    build()
