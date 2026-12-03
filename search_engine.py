"""
search_engine.py
----------------
The search logic, shared by the website (step 3) and the evaluation (step 4).
You don't run this file directly.

Two search methods:
    SemanticSearch  matches on MEANING using embeddings (what the website uses)
    KeywordSearch   matches on exact WORDS using TF-IDF (the baseline we compare against)

Both return the same kind of table, so they can be swapped and compared fairly.
"""

import numpy as np
import pandas as pd

import settings


def load_tables():
    """Load the professor table (step 1) and the chunk table (step 2)."""
    for needed_file, step in [(settings.FACULTY_FILE, "step1_scrape_faculty.py"),
                              (settings.CHUNKS_FILE, "step2_build_embeddings.py")]:
        if not needed_file.exists():
            raise FileNotFoundError(f"Missing {needed_file.name}. Run {step} first.")
    faculty = pd.read_csv(settings.FACULTY_FILE).fillna("")
    chunks = pd.read_csv(settings.CHUNKS_FILE).fillna("")

    # Safety check: if you re-ran step 1 without re-running step 2, the chunks point to the wrong rows.
    rows_exist = chunks["faculty_row"].max() < len(faculty) if len(chunks) else True
    if not rows_exist or not (faculty.loc[chunks["faculty_row"], "name"].to_numpy() == chunks["name"].to_numpy()).all():
        raise ValueError("faculty.csv changed since the embeddings were built. Re-run step2_build_embeddings.py.")
    return faculty, chunks


def rank_professors(faculty, chunks, chunk_scores, number_of_results, minimum_score, departments=None):
    """Turn one score per CHUNK into a ranked list of PROFESSORS.

    1. Attach each chunk's score to the chunk table
    2. Keep only each professor's best-scoring chunk (so one professor with many
       chunks can't take up every spot in the results)
    3. Optionally keep only certain departments
    4. Drop weak matches below minimum_score
    5. Return the top results, best first
    """
    scored = chunks[["faculty_row", "chunk_text"]].copy()
    scored["score"] = chunk_scores

    # Sort best-first, then keep the first (best) chunk for each professor.
    best_chunks = scored.sort_values("score", ascending=False).drop_duplicates("faculty_row")

    # Look up each professor's details using the faculty_row number saved in step 2.
    results = faculty.loc[best_chunks["faculty_row"]].copy()
    results["score"] = best_chunks["score"].to_numpy()
    results["best_match"] = best_chunks["chunk_text"].to_numpy()

    if departments:
        results = results[results["department"].isin(departments)]
    results = results[results["score"] >= minimum_score]

    columns = ["name", "department", "profile_url", "research", "score", "best_match"]
    return results[columns].head(number_of_results).reset_index(drop=True)


class SemanticSearch:
    """Search by meaning: compare the query's embedding to every chunk's embedding."""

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

        # The query MUST be embedded with the same model as the chunks, or the numbers aren't comparable.
        self.model = SentenceTransformer(model_name)
        self.name = model_name

    def search(self, query, number_of_results=settings.DEFAULT_NUMBER_OF_RESULTS,
               minimum_score=settings.DEFAULT_MINIMUM_SCORE, departments=None):
        query_embedding = self.model.encode([query], normalize_embeddings=True)[0]

        # Cosine similarity with every chunk at once. Because all embeddings have length 1,
        # a matrix-vector product (@) gives the cosine similarity. Scores range from -1 to 1.
        chunk_scores = self.embeddings @ query_embedding

        return rank_professors(self.faculty, self.chunks, chunk_scores,
                               number_of_results, minimum_score, departments)


class KeywordSearch:
    """Baseline: TF-IDF keyword matching, similar to a normal website search box.

    TF-IDF gives each word a weight: words that are common in one chunk but rare
    overall (like "photonics") count more than everyday words (like "research").
    """

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.faculty, self.chunks = load_tables()
        self.vectorizer = TfidfVectorizer(stop_words="english")  # ignores words like "the" and "and"
        self.chunk_vectors = self.vectorizer.fit_transform(self.chunks["chunk_text"])
        self.name = "Keyword (TF-IDF)"

    def search(self, query, number_of_results=settings.DEFAULT_NUMBER_OF_RESULTS,
               minimum_score=0.0, departments=None):
        query_vector = self.vectorizer.transform([query])
        # TF-IDF vectors are already length 1, so this product is also cosine similarity.
        chunk_scores = (self.chunk_vectors @ query_vector.T).toarray().ravel()
        return rank_professors(self.faculty, self.chunks, chunk_scores,
                               number_of_results, minimum_score, departments)
