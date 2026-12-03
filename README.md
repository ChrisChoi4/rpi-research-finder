# RPI Research Finder

A website where RPI students describe a research interest in their own words, like
*"how people decide who to trust online"*, and get back the RPI professors whose work matches.

It works by **semantic search**: every professor's profile and the user's question are turned into
embeddings (lists of numbers that capture meaning), and the professors whose embeddings are closest
to the question are shown. That's why it can match a question to a profile even when they use
different words.

## Files

The project runs in four numbered steps. Run them in order.

| File | What it does |
|---|---|
| `settings.py` | All settings in one place: which departments to scrape, which models, file names |
| `step1_scrape_faculty.py` | Collects faculty profiles from faculty.rpi.edu into `data/faculty.csv` |
| `step2_build_embeddings.py` | Splits profiles into chunks and turns them into embeddings |
| `step3_website.py` | The chat website (built with Streamlit) |
| `step4_evaluate.py` | Measures search accuracy for the report |
| `search_engine.py` | The search logic used by steps 3 and 4 (not run directly) |
| `llm_summary.py` | Optional: adds AI-written summaries of results (see "Where an LLM fits") |
| `test_queries.csv` | Labeled test searches used by step 4 |
| `requirements.txt` | The Python packages to install |
| `data/` | Created by steps 1 and 2. Holds the scraped data and embeddings |

## Setup (once)

Open the project folder in VS Code, then open a terminal (**Terminal > New Terminal**) and run:

```bash
python3 -m venv .venv               # create a private Python environment for this project
source .venv/bin/activate           # turn it on (Windows: .venv\Scripts\activate)
pip install -r requirements.txt     # install the packages (takes a few minutes)
```

Then press **Cmd + Shift + P**, choose **Python: Select Interpreter**, and pick the one with `.venv`.

Each time you open a new terminal, turn the environment back on with `source .venv/bin/activate`.

## Running it

```bash
# Step 1: scrape the faculty directory (try a quick test first)
python step1_scrape_faculty.py --limit 3     # 3 professors per department, takes about 30 seconds
python step1_scrape_faculty.py               # everything, takes several minutes

# Step 2: build the embeddings (downloads the model the first time)
python step2_build_embeddings.py

# Step 3: start the website, which opens in your browser
streamlit run step3_website.py
```

Stop the website with **Ctrl + C** in the terminal.

**Important:** whenever you re-run step 1, re-run step 2 afterward. The website checks for this and
tells you if the two are out of sync.

## How it works

### Step 1: Scraping

RPI's faculty directory has a page for each department (for example
`faculty.rpi.edu/departments/computer-science`) that links to every professor's profile. Each profile
has **About**, **Research**, and **Publications** sections. The scraper:

1. Opens each department page in `settings.DEPARTMENTS`, plus its page 2, 3, and so on
2. Collects every profile link (profile URLs look like `faculty.rpi.edu/first-last`)
3. Opens each profile and reads the name, department, and the text under each section heading
4. Saves one row per professor to `data/faculty.csv`, with columns
   `name, department, profile_url, about, research, publications, listed_under`

It follows the site's `robots.txt` rules and waits one second between requests so it doesn't overload
RPI's servers. If a profile has an unusual layout without those headings, the scraper keeps all of its
main text instead, so nobody is dropped.

To add departments, open https://faculty.rpi.edu/departments, click one, and copy the end of its URL
into `DEPARTMENTS` in `settings.py`.

### Step 2: Embeddings

An embedding model reads text and outputs a list of numbers (384 for MiniLM) that represents what the
text means. Texts about similar topics get similar numbers, even with different wording.

The model only reads about 200 words of any text, and many profiles are longer. So each profile is
split into **chunks** of about 150 words (neighboring chunks overlap a little so sentences aren't cut
in half), and each chunk gets its own embedding. `data/chunks.csv` records which professor each chunk
came from.

### Step 3: The website

When a user sends a message:

1. **The question is embedded** with the same model used in step 2. This matters: embeddings from
   different models aren't comparable.
2. **Cosine similarity** is calculated between the question and every chunk. It measures how close two
   embeddings point in the same direction: 1 means the same meaning, 0 means unrelated. Because every
   embedding was scaled to length 1 in step 2, this is a single multiplication (`embeddings @ query`).
3. **Each professor's score is their best chunk's score**, so a professor with a long profile doesn't
   fill every spot in the results.
4. **Weak matches are dropped** using the minimum score slider, and the department filter is applied.
5. **The top professors are shown** with their department, research areas, the passage that matched
   best, and a link to their profile.

Streamlit re-runs the whole script every time the user does something. `@st.cache_resource` keeps the
model loaded between re-runs, and `st.session_state` keeps the chat history.

### Step 4: Evaluation

Compares three search methods on the queries in `test_queries.csv`:

| Method | How it matches |
|---|---|
| Keyword (TF-IDF) | Exact words, like a normal site search. The baseline. |
| `all-MiniLM-L6-v2` | Meaning, with a small fast model (what the website uses) |
| `all-mpnet-base-v2` | Meaning, with a larger, usually more accurate model |

```bash
python step2_build_embeddings.py --all    # build embeddings for both models
python step4_evaluate.py
```

It reports **precision@5** (how many of the top 5 are relevant), **recall@5** (how many of the relevant
professors were found), and **hit rate@5** (how often at least one relevant professor is in the top 5),
and saves the table to `data/evaluation_results.csv` for the report.

`test_queries.csv` has three example rows. Replace them with 30 or more of your own queries. For each
one, list every relevant professor, separated by semicolons, using names exactly as they appear in
`data/faculty.csv`. **Write the labels before looking at the search results**, so the test is fair.

## Where an LLM fits

The search itself doesn't use an LLM. The embedding model does the matching. An LLM is an optional
layer **after** the search, in `llm_summary.py`:

- Turn on **"Write a short AI summary"** in the website's sidebar and paste an Anthropic API key
  (from https://console.anthropic.com). You can also set it as an environment variable named
  `ANTHROPIC_API_KEY`.
- The LLM reads only the matched professors' scraped text and writes a 2 to 4 sentence answer above
  the results, explaining how each professor connects to the question.
- It's told never to add information that isn't in that text, so it can't invent research.
- If the key is missing or wrong, the website still shows the normal search results.

Other places an LLM could fit, described at the bottom of `llm_summary.py`: rewriting vague questions
into technical terms before searching, and answering follow-up questions about the results.

## Putting the website online (optional)

1. Run steps 1 and 2, then commit and push the `data/` folder to GitHub (the files are small).
2. Go to https://share.streamlit.io, sign in with GitHub, and click **Create app**.
3. Choose this repo and set the main file to `step3_website.py`.
4. For AI summaries, add `ANTHROPIC_API_KEY` under the app's **Settings > Secrets**.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | The environment isn't on. Run `source .venv/bin/activate` |
| Step 1 finds 0 profiles | Check the department name in `settings.py` matches the end of its URL on faculty.rpi.edu |
| Profiles have empty `research` | That professor's page has no Research section. Their About text is still searched |
| Website says the data isn't ready | Run steps 1 and 2 first |
| Website says the files are out of sync | You re-ran step 1. Re-run step 2 |
| Every search says "no strong match" | Lower the minimum match score in the sidebar |
| Step 4 warns a name isn't in faculty.csv | Fix the spelling in `test_queries.csv` to match `data/faculty.csv` |
