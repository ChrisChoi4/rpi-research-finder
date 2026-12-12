"""Search logic shared by the website and the evaluation.

SemanticSearch matches on meaning (embeddings); KeywordSearch (TF-IDF) and
BM25Search are keyword baselines.
"""

import numpy as np
import pandas as pd

import settings


def load_tables():
    for needed_file, step in [(settings.FACULTY_FILE, "step1_scrape_faculty.py"),
                              (settings.CHUNKS_FILE, "step2_build_embeddings.py")]:
        if not needed_file.exists():
            raise FileNotFoundError(f"Missing {needed_file.name}. Run {step} first.")
    faculty = pd.read_csv(settings.FACULTY_FILE).fillna("")
    chunks = pd.read_csv(settings.CHUNKS_FILE).fillna("")

    # Catch chunks that are out of date with faculty.csv.
    rows_exist = chunks["faculty_row"].max() < len(faculty) if len(chunks) else True
    if not rows_exist or not (faculty.loc[chunks["faculty_row"], "name"].to_numpy() == chunks["name"].to_numpy()).all():
        raise ValueError("faculty.csv changed since the embeddings were built. Re-run step2_build_embeddings.py.")
    return faculty, chunks


def rank_professors(faculty, chunks, chunk_scores, number_of_results, minimum_score, departments=None):
    """Rank professors by their best-scoring chunk."""
    scored = chunks[["faculty_row", "chunk_text"]].copy()
    scored["score"] = chunk_scores

    best_chunks = scored.sort_values("score", ascending=False).drop_duplicates("faculty_row")

    results = faculty.loc[best_chunks["faculty_row"]].copy()
    results["score"] = best_chunks["score"].to_numpy()
    results["best_match"] = best_chunks["chunk_text"].to_numpy()

    if departments:
        results = results[results["department"].isin(departments)]
    results = results[results["score"] >= minimum_score]

    columns = ["name", "department", "profile_url", "research", "score", "best_match"]
    return results[columns].head(number_of_results).reset_index(drop=True)


class SemanticSearch:
    def __init__(self, model_name=settings.MAIN_MODEL):
        from sentence_transformers import SentenceTransformer

        self.faculty, self.chunks = load_tables()

        embeddings_path = settings.embeddings_file(model_name)
        if not embeddings_path.exists():
            raise FileNotFoundError(
                f"Missing {embeddings_path.name}. Run: python step2_build_embeddings.py --model {model_name}"
            )
        self.embeddings = np.load(embeddings_path)
        if len(self.embeddings) != len(self.chunks):
            raise ValueError("chunks.csv and the embeddings file don't match. Re-run step2_build_embeddings.py.")

        # Must be the same model that built the embeddings.
        self.model = SentenceTransformer(model_name)
        self.name = model_name

    def search(self, query, number_of_results=settings.DEFAULT_NUMBER_OF_RESULTS,
               minimum_score=settings.DEFAULT_MINIMUM_SCORE, departments=None):
        query_embedding = self.model.encode([query], normalize_embeddings=True)[0]
        # Embeddings are normalized, so the dot product is cosine similarity.
        chunk_scores = self.embeddings @ query_embedding
        return rank_professors(self.faculty, self.chunks, chunk_scores,
                               number_of_results, minimum_score, departments)


class KeywordSearch:
    """TF-IDF keyword baseline."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.faculty, self.chunks = load_tables()
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.chunk_vectors = self.vectorizer.fit_transform(self.chunks["chunk_text"])
        self.name = "Keyword (TF-IDF)"

    def search(self, query, number_of_results=settings.DEFAULT_NUMBER_OF_RESULTS,
               minimum_score=0.0, departments=None):
        query_vector = self.vectorizer.transform([query])
        # TF-IDF vectors are normalized, so this is cosine similarity.
        chunk_scores = (self.chunk_vectors @ query_vector.T).toarray().ravel()
        return rank_professors(self.faculty, self.chunks, chunk_scores,
                               number_of_results, minimum_score, departments)


class BM25Search:
    """BM25 keyword baseline (Okapi BM25).

    Unlike TF-IDF, repeated words give diminishing returns (k1) and long chunks
    are penalized (b). Scores are not limited to 0-1.
    """

    def __init__(self, k1=1.5, b=0.75):
        from sklearn.feature_extraction.text import CountVectorizer

        self.faculty, self.chunks = load_tables()
        self.vectorizer = CountVectorizer(stop_words="english")
        counts = self.vectorizer.fit_transform(self.chunks["chunk_text"]).tocsr().astype(np.float64)

        chunk_lengths = np.asarray(counts.sum(axis=1)).ravel()
        doc_freq = np.bincount(counts.indices, minlength=counts.shape[1])
        idf = np.log((len(chunk_lengths) - doc_freq + 0.5) / (doc_freq + 0.5) + 1)

        # Precompute every term's BM25 weight in every chunk.
        length_norm = k1 * (1 - b + b * chunk_lengths / chunk_lengths.mean())
        row_of_entry = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
        tf = counts.data
        counts.data = idf[counts.indices] * tf * (k1 + 1) / (tf + length_norm[row_of_entry])
        self.term_weights = counts
        self.name = "Keyword (BM25)"

    def search(self, query, number_of_results=settings.DEFAULT_NUMBER_OF_RESULTS,
               minimum_score=0.0, departments=None):
        query_counts = self.vectorizer.transform([query])
        chunk_scores = (self.term_weights @ query_counts.T).toarray().ravel()
        return rank_professors(self.faculty, self.chunks, chunk_scores,
                               number_of_results, minimum_score, departments)
