# RPI Research Finder

An AI agent that helps RPI students and faculty find research by topic. Type an interest in plain
language, like "machine learning for climate data", and get back related research projects, the
professors leading them, a short summary, and a link to the source.

Class project for Intro to Machine Learning Applications (Option B: agentic AI for the RPI community).

## How it works

```
query ──> expand with related terms (LLM, optional)
      ──> retrieve matching text chunks (keyword baseline OR semantic embeddings)
      ──> group by professor, rank fairly (top-2 average, recency boost)
      ──> drop weak matches ("no confident match")
      ──> plain-language summary from the retrieved text only, with source links
```

## Project structure

```
rpi-research-finder/
├── data/
│   ├── seed_urls.txt          # pages for the scraper to collect
│   ├── raw/                   # scraper output (not committed)
│   ├── processed/             # combined documents + search index (not committed)
│   └── sample/                # small PLACEHOLDER dataset so the code runs right away
├── src/
│   ├── config.py              # paths and settings from .env
│   ├── scraper/
│   │   ├── scrape_pages.py    # faculty, lab, and department web pages
│   │   ├── openalex.py        # RPI publications from the OpenAlex API
│   │   └── combine.py         # merge raw files into one documents file
│   ├── index/
│   │   ├── build_index.py     # chunk documents and compute embeddings
│   │   └── search.py          # keyword (TF-IDF) and semantic search
│   └── agent/
│       ├── llm.py             # optional query expansion and summaries
│       └── agent.py           # the full pipeline, run from the command line
├── eval/
│   ├── test_queries.csv       # hand-labeled test queries
│   └── evaluate.py            # precision@K, recall@K, cross-department hit rate
├── notebooks/                 # exploration only
├── prompts.md                 # GenAI prompt log for the report
├── requirements.txt
└── .env.example
```

## Setup

```bash
# 1. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install packages
pip install -r requirements.txt

# 3. Create your .env file from the template, then fill in any keys you have
cp .env.example .env             # Windows: copy .env.example .env
```

An API key is optional. Without one, the agent skips query expansion and summaries but still searches and ranks.

## Quick start (runs on the placeholder sample data)

```bash
# Keyword baseline, no downloads needed
python -m src.agent.agent "machine learning for climate data" --method keyword --no-llm

# Semantic search (downloads a small embedding model the first time)
python -m src.index.build_index
python -m src.agent.agent "AI that helps doctors"

# Compare both methods on the test queries
python -m eval.evaluate
```

On the sample data, the keyword baseline finds nothing for "AI that helps doctors" because no document
uses the word "doctors". That vocabulary gap is the main thing the semantic method should fix, and it's
a good example for the presentation.

## Using real RPI data

```bash
# 1. Add faculty and lab page URLs to data/seed_urls.txt, then:
python -m src.scraper.scrape_pages

# 2. Download RPI publications from OpenAlex
python -m src.scraper.openalex --since 2021-01-01

# 3. Merge everything into data/processed/documents.jsonl
python -m src.scraper.combine

# 4. Rebuild the semantic index (re-run this whenever the documents change)
python -m src.index.build_index
```

Once `data/processed/documents.jsonl` exists, everything uses it instead of the sample.

Things to clean up by hand:
- `scrape_pages.py` guesses professor names from page titles and leaves the department blank. Each
  department's site is formatted differently, so update `parse_faculty_fields()` or fix the fields by hand.
- OpenAlex includes grad students and postdocs as RPI authors. Filter to faculty by matching against
  your scraped faculty list, and fill in departments from that list too.

Then replace the placeholder rows in `eval/test_queries.csv` with real queries and real professors.
Label them before looking at the system's output so the evaluation is fair. Note that precision@5 tops
out at 0.2 for a query with only one relevant professor, so recall and the cross-department rate are
worth reporting alongside it.

## Working together

1. **Pull before you start:** `git checkout main && git pull`
2. **Branch for each task:** `git checkout -b scraper-engineering-pages`
3. **Commit small and often:** `git add . && git commit -m "Scrape engineering faculty pages"`
4. **Push and open a pull request:** `git push -u origin scraper-engineering-pages`, then open the PR on GitHub. Your partner reviews and merges it.

Rules of thumb:
- Never commit `.env` or API keys. Share keys privately.
- Don't commit large data. Share `data/raw` and `data/processed` through Google Drive, or just re-run the scripts.
- Clear notebook outputs before committing.
- Log GenAI use in `prompts.md` as you go.

## Suggested split

| Partner 1: data | Partner 2: agent and evaluation |
|---|---|
| Collect seed URLs by department | Tune ranking (`rank_professors`, `MIN_SCORE`) |
| Fix professor and department parsing | Test query expansion and summary prompts |
| Run OpenAlex and filter to faculty | Write real test queries and labels (together) |
| Combine and clean documents | Run the evaluation, make charts for the report |
