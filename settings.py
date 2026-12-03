"""
settings.py
-----------
Every setting for the project lives in this one file, so you never have to hunt
through the other scripts to change something.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Which RPI departments to scrape
# ---------------------------------------------------------------------------
# These are the last part of each department's URL on faculty.rpi.edu.
# Example: https://faculty.rpi.edu/departments/computer-science -> "computer-science"
# To add a department, open https://faculty.rpi.edu/departments, click it,
# and copy the end of the URL into this list.
DEPARTMENTS = [
    "computer-science",
    "cognitive-science",
    "lally-school-management",
    "civil-and-environmental-engineering",
    "biological-sciences",
]

FACULTY_SITE = "https://faculty.rpi.edu"

# Seconds to wait between page requests, so we don't overload RPI's website.
SECONDS_BETWEEN_REQUESTS = 1.0

# ---------------------------------------------------------------------------
# 2. Embedding models
# ---------------------------------------------------------------------------
# The website uses MAIN_MODEL. The evaluation script compares every model in
# EVALUATION_MODELS that you have built embeddings for (see step 2).
MAIN_MODEL = "all-MiniLM-L6-v2"            # small and fast (about 90 MB)
EVALUATION_MODELS = [
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",                   # bigger and usually more accurate (about 420 MB)
]

# Long text is split into chunks of about this many words before embedding.
# MiniLM only reads roughly the first 200 words of any text, so chunks keep
# the rest of a professor's profile from being ignored.
WORDS_PER_CHUNK = 150

# ---------------------------------------------------------------------------
# 3. Search settings (also adjustable on the website)
# ---------------------------------------------------------------------------
DEFAULT_NUMBER_OF_RESULTS = 5

# Results scoring below this are treated as "not a real match".
# Look at real searches and adjust: try values between 0.20 and 0.40.
DEFAULT_MINIMUM_SCORE = 0.25

# ---------------------------------------------------------------------------
# 4. Optional LLM (see llm_summary.py)
# ---------------------------------------------------------------------------
LLM_MODEL = "claude-haiku-5-5"   # Anthropic's smallest, cheapest current model

# ---------------------------------------------------------------------------
# 5. File locations (you shouldn't need to change these)
# ---------------------------------------------------------------------------
PROJECT_FOLDER = Path(__file__).resolve().parent
DATA_FOLDER = PROJECT_FOLDER / "data"
FACULTY_FILE = DATA_FOLDER / "faculty.csv"        # made by step 1
CHUNKS_FILE = DATA_FOLDER / "chunks.csv"          # made by step 2
TEST_QUERIES_FILE = PROJECT_FOLDER / "test_queries.csv"


def embeddings_file(model_name):
    """Each model gets its own embeddings file, e.g. data/embeddings_all-MiniLM-L6-v2.npy"""
    return DATA_FOLDER / f"embeddings_{model_name}.npy"
