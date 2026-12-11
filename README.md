# RPI Research Finder

Describe a research interest in your own words and get back the RPI professors whose work matches.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then run the steps in order:

```bash
python step1_scrape_faculty.py
python step2_build_embeddings.py
streamlit run step3_website.py
```

If you re-run step 1, re-run step 2 afterward.

## Files

- `settings.py`: departments to scrape, model names, file paths
- `step1_scrape_faculty.py`: scrapes faculty profiles from faculty.rpi.edu into `data/faculty.csv`
- `step2_build_embeddings.py`: splits profiles into chunks and builds embeddings
- `step3_website.py`: the Streamlit website
- `step4_evaluate.py`: measures search accuracy using `test_queries.csv`
- `search_engine.py`: search logic used by steps 3 and 4
- `llm_summary.py`: optional AI summary of the results
- `requirements.txt`: Python packages
- `data/`: scraped data and embeddings

## How it works

1. Step 1 scrapes each professor's About, Research, and Publications sections.
2. Step 2 splits each profile into chunks and turns each chunk into an embedding, a list of numbers that captures its meaning.
3. On the website, your question is turned into an embedding too, and the professors whose chunks are closest to it are shown.
