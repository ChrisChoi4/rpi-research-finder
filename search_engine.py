"""Search logic shared by the website and the evaluation.

SemanticSearch matches on meaning (embeddings); KeywordSearch is a TF-IDF baseline.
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
