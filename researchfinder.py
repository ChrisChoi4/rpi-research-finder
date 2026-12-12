"""Original standalone version: scrape department pages and match with TF-IDF.

Usage:
    python researchfinder.py --scrape    # refresh data/professors.csv
    python researchfinder.py             # chat loop
    python researchfinder.py --demo      # built-in sample data, no internet
"""

import argparse
import re
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path("data/professors.csv")
HEADERS = {"User-Agent": "Mozilla/5.0 (RPI class project; contact: your_rpi_email)"}
REQUEST_DELAY = 1.0  # seconds

# department name -> people listing page
DEPARTMENT_URLS = {
    "Computer Science": "https://science.rpi.edu/computer-science/people",
    "Mathematical Sciences": "https://science.rpi.edu/mathematical-sciences/people",
    "Physics": "https://science.rpi.edu/physics-applied-physics-astronomy/people",
    "Electrical, Computer & Systems Eng.": "https://ecse.rpi.edu/people",
    "Biomedical Engineering": "https://bme.rpi.edu/people",
    "Chemical & Biological Eng.": "https://cbe.rpi.edu/people",
    "Civil & Environmental Eng.": "https://cee.rpi.edu/people",
    "Mechanical, Aerospace & Nuclear Eng.": "https://mane.rpi.edu/people",
    "Materials Science & Eng.": "https://mse.rpi.edu/people",
    "Lally School of Management": "https://lally.rpi.edu/people",
}

# Profile links usually contain one of these.
PROFILE_HINTS = ("/people/", "/faculty/", "/directory/", "/profile/")


def get_soup(url: str):
    """Return the page as BeautifulSoup, or None on failure."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        r.raise_for_status()
        return BeautifulSoup(r.text, "html.parser")
    except requests.RequestException as e:
        print(f"  [skip] {url} -> {e}")
        return None


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def scrape_listing(dept: str, url: str) -> list[dict]:
    """Find every professor profile link on a department's people page."""
    soup = get_soup(url)
    if soup is None:
        return []
    base = f"{urlparse(url).scheme}://{urlparse(url).netloc}"
    seen, rows = set(), []
    for a in soup.find_all("a", href=True):
        href = urljoin(base, a["href"])
        name = clean(a.get_text())
        # Keep profile-like links whose text looks like a name.
        if (
            any(h in href for h in PROFILE_HINTS)
            and href.rstrip("/") != url.rstrip("/")
            and 3 < len(name) < 60
            and len(name.split()) <= 6
            and href not in seen
        ):
            seen.add(href)
            rows.append({"department": dept, "name": name, "profile_url": href})
    return rows


def scrape_profile(url: str) -> dict:
    """Pull title + research text from one profile page."""
    soup = get_soup(url)
    if soup is None:
        return {"title": "", "research_text": ""}
    for tag in soup(["script", "style", "nav", "footer", "header", "form"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    h = main.find(["h2", "h3"])
    title = clean(h.get_text()) if h else ""
    paragraphs = [clean(p.get_text()) for p in main.find_all(["p", "li"])]
    text = " ".join(p for p in paragraphs if len(p) > 30)  # skip menu fragments
    return {"title": title, "research_text": text[:5000]}


def scrape_all(max_per_dept: int | None = None) -> pd.DataFrame:
    rows = []
    for dept, url in DEPARTMENT_URLS.items():
        print(f"Scraping {dept} ...")
        people = scrape_listing(dept, url)
        if max_per_dept:
            people = people[:max_per_dept]
        for p in people:
            time.sleep(REQUEST_DELAY)
            p.update(scrape_profile(p["profile_url"]))
            rows.append(p)
        print(f"  {len(people)} profiles")
    df = pd.DataFrame(rows).drop_duplicates(subset="profile_url").reset_index(drop=True)
    DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df)} professors -> {DATA_PATH}")
    return df


def demo_dataframe() -> pd.DataFrame:
    return pd.DataFrame([
        ("Computer Science", "Prof. A (demo)", "Professor",
         "machine learning, natural language processing, large language models, text mining"),
        ("Computer Science", "Prof. B (demo)", "Associate Professor",
         "computer vision, image recognition, deep learning, robotics perception"),
        ("Mathematical Sciences", "Prof. C (demo)", "Professor",
         "stochastic processes, mathematical finance, option pricing, Monte Carlo simulation, risk"),
        ("Biomedical Engineering", "Prof. D (demo)", "Assistant Professor",
         "tissue engineering, biomaterials, regenerative medicine, stem cells"),
        ("Lally School of Management", "Prof. E (demo)", "Professor",
         "financial econometrics, volatility modeling, portfolio optimization, derivatives"),
    ], columns=["department", "name", "title", "research_text"]).assign(profile_url="https://rpi.edu")


class ProfessorMatcher:
    def __init__(self, df: pd.DataFrame):
        self.df = df.fillna("").reset_index(drop=True)
        # Department is repeated to weight it a little more.
        self.df["doc"] = (
            self.df["department"] + " " + self.df["title"] + " " + self.df["research_text"]
            + " " + self.df["department"]
        )
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1
        )
        self.matrix = self.vectorizer.fit_transform(self.df["doc"])

    def ask(self, question: str, top_k: int = 5, department: str | None = None) -> pd.DataFrame:
        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.matrix).ravel()
        out = self.df.assign(score=scores)
        if department:
            out = out[out["department"].str.contains(department, case=False, na=False)]
        out = out[out["score"] > 0].sort_values("score", ascending=False).head(top_k)
        return out[["name", "department", "title", "score", "profile_url"]]

    def explain(self, question: str, row_name: str, n_terms: int = 5) -> list[str]:
        """Return the shared terms that contributed most to the match."""
        idx = self.df.index[self.df["name"] == row_name][0]
        q = self.vectorizer.transform([question]).toarray().ravel()
        d = self.matrix[idx].toarray().ravel()
        terms = self.vectorizer.get_feature_names_out()
        contrib = q * d
        top = contrib.argsort()[::-1][:n_terms]
        return [terms[i] for i in top if contrib[i] > 0]


def format_answer(question: str, matcher: ProfessorMatcher, results: pd.DataFrame) -> str:
    if results.empty:
        return "I couldn't find a close match. Try more specific research keywords."
    lines = [f"Best matches for: \"{question}\"\n"]
    for i, r in enumerate(results.itertuples(), 1):
        why = ", ".join(matcher.explain(question, r.name)) or "general topic overlap"
        lines.append(
            f"{i}. {r.name} - {r.department} ({r.title})\n"
            f"   similarity: {r.score:.2f} | matched on: {why}\n"
            f"   {r.profile_url}"
        )
    return "\n".join(lines)


def chat(matcher: ProfessorMatcher):
    print("RPI Research Finder - describe the research you want to do (or 'quit').")
    print("Tip: add 'in <department>' to filter, e.g. 'volatility modeling in Lally'.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break
        dept = None
        m = re.search(r"\bin (?:the )?([\w&,\. ]+)$", q, flags=re.I)
        if m and matcher.df["department"].str.contains(m.group(1).strip(), case=False).any():
            dept, q = m.group(1).strip(), q[: m.start()].strip()
        print(format_answer(q, matcher, matcher.ask(q, department=dept)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scrape", action="store_true", help="scrape RPI pages and refresh the CSV")
    ap.add_argument("--demo", action="store_true", help="use built-in sample data")
    ap.add_argument("--query", help="one-shot question instead of chat loop")
    args = ap.parse_args()

    if args.demo:
        df = demo_dataframe()
    elif args.scrape or not DATA_PATH.exists():
        df = scrape_all()
    else:
        df = pd.read_csv(DATA_PATH)

    matcher = ProfessorMatcher(df)
    if args.query:
        print(format_answer(args.query, matcher, matcher.ask(args.query)))
    else:
        chat(matcher)
