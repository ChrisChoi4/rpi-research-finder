"""Two search methods over the same chunks, so we can compare them in the evaluation.

- KeywordSearcher: TF-IDF. This is the baseline, close to how a normal site search works.
- SemanticSearcher: sentence embeddings. Matches on meaning, so "climate" can find
  "atmospheric modeling" even with no shared words.

Both return a list of (chunk, score) pairs, highest score first.
"""

import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src import config
from src.index.build_index import load_documents, make_chunks


class KeywordSearcher:
    def __init__(self, chunks=None):
        self.chunks = chunks or make_chunks(load_documents())
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(c["text"] for c in self.chunks)

    def search(self, query, top_k=50):
        scores = linear_kernel(self.vectorizer.transform([query]), self.matrix).ravel()
        order = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


class SemanticSearcher:
    def __init__(self):
        if not config.EMBEDDINGS_FILE.exists():
            raise FileNotFoundError("No embeddings found. Run: python -m src.index.build_index")
        with open(config.CHUNKS_FILE, encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.vectors = np.load(config.EMBEDDINGS_FILE)

        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)

    def search(self, query, top_k=50):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.vectors @ q
        order = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order]


def get_searcher(method):
    if method == "keyword":
        return KeywordSearcher()
    if method == "semantic":
        return SemanticSearcher()
    raise ValueError(f"Unknown method: {method} (use 'keyword' or 'semantic')")
