"""Project settings."""

from pathlib import Path

# Department slugs from faculty.rpi.edu/departments/<slug>
DEPARTMENTS = [
    "computer-science",
    "cognitive-science",
    "lally-school-management",
    "civil-and-environmental-engineering",
    "biological-sciences",
]

FACULTY_SITE = "https://faculty.rpi.edu"

# Delay between requests to avoid overloading the site.
SECONDS_BETWEEN_REQUESTS = 1.0

# Embedding models
MAIN_MODEL = "all-MiniLM-L6-v2"
EVALUATION_MODELS = [
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",
]

# MiniLM only reads about 200 words, so longer text is split into chunks.
WORDS_PER_CHUNK = 150

# Search
DEFAULT_NUMBER_OF_RESULTS = 5
DEFAULT_MINIMUM_SCORE = 0.25

# Optional LLM summaries
LLM_MODEL = "claude-haiku-5-5"

# File paths
PROJECT_FOLDER = Path(__file__).resolve().parent
DATA_FOLDER = PROJECT_FOLDER / "data"
FACULTY_FILE = DATA_FOLDER / "faculty.csv"
CHUNKS_FILE = DATA_FOLDER / "chunks.csv"
TEST_QUERIES_FILE = PROJECT_FOLDER / "test_queries.csv"


def embeddings_file(model_name):
    return DATA_FOLDER / f"embeddings_{model_name}.npy"
