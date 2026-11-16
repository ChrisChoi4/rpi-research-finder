"""The research finder agent: query -> expand -> retrieve -> rank professors -> summarize.

Usage:
    python -m src.agent.agent "machine learning for climate data"
    python -m src.agent.agent "AI that helps doctors" --method keyword --top 5

Steps (these map to the Solution Description in the report):
  1. Expand the query with related technical terms (LLM, optional).
  2. Retrieve matching chunks for the query and each expanded term.
  3. Group chunks by professor and score each professor fairly:
     - average of their top 2 chunk scores, so prolific authors don't win by volume
     - small boost for recent work, so the agent favors what people do now
  4. Drop weak matches and report "no confident match" instead of guessing.
  5. Summarize each match in plain language using only the retrieved text, with sources.
"""

import argparse
from collections import defaultdict
from datetime import date

from src.agent import llm
from src.index.search import get_searcher

# Minimum professor score to count as a confident match. Tune these on your test set.
MIN_SCORE = {"keyword": 0.05, "semantic": 0.30}


def recency_weight(year, half_life=5):
    """1.0 for this year's work, 0.5 for work `half_life` years old. Unknown year gets 0.75."""
    if not year:
        return 0.75
    age = max(0, date.today().year - int(year))
    return 0.5 ** (age / half_life)


def retrieve(searcher, query, expanded_terms, top_k=50):
    """Search the query plus each expanded term; keep each chunk's best score.

    Expanded terms are down-weighted so they help recall without drowning out the original query.
    """
    best = {}
    searches = [(query, 1.0)] + [(t, 0.8) for t in expanded_terms]
    for text, weight in searches:
        for chunk, score in searcher.search(text, top_k=top_k):
            s = score * weight
            if chunk["chunk_id"] not in best or s > best[chunk["chunk_id"]][1]:
                best[chunk["chunk_id"]] = (chunk, s)
    return list(best.values())


def rank_professors(hits, use_recency=True):
    by_prof = defaultdict(list)
    for chunk, score in hits:
        by_prof[(chunk["professor"], chunk.get("department") or "")].append((chunk, score))

    ranked = []
    for (prof, dept), items in by_prof.items():
        items.sort(key=lambda x: -x[1])
        top = items[:2]
        relevance = sum(s for _, s in top) / 2  # dividing by 2 even with 1 hit rewards consistent matches
        recency = max(recency_weight(c.get("year")) for c, _ in top)
        score = relevance * (0.8 + 0.2 * recency) if use_recency else relevance

        sources, seen = [], set()
        for c, _ in items:
            if c["url"] not in seen:
                seen.add(c["url"])
                sources.append({"title": c.get("title", ""), "url": c["url"], "year": c.get("year")})

        ranked.append({
            "professor": prof,
            "department": dept,
            "score": round(score, 4),
            "passages": [c["text"] for c, _ in top],
            "sources": sources[:3],
        })
    ranked.sort(key=lambda r: -r["score"])
    return ranked


def run(query, method="semantic", top_n=5, expand=True, summarize=True, searcher=None):
    searcher = searcher or get_searcher(method)
    expanded = llm.expand_query(query) if expand else []
    hits = retrieve(searcher, query, expanded)
    ranked = rank_professors(hits)

    confident = [r for r in ranked if r["score"] >= MIN_SCORE[method]][:top_n]
    for r in confident:
        summary = llm.summarize(query, r["professor"], r["passages"]) if summarize else None
        # No LLM available: fall back to the start of the best passage.
        r["summary"] = summary or (r["passages"][0][:300] + "...")
    return {"query": query, "expanded_terms": expanded, "results": confident}


def print_results(output):
    print(f'\nQuery: "{output["query"]}"')
    if output["expanded_terms"]:
        print("Also searched: " + ", ".join(output["expanded_terms"]))
    if not output["results"]:
        print("\nNo confident matches. Try different wording or a broader topic.")
        return
    for i, r in enumerate(output["results"], 1):
        dept = f" ({r['department']})" if r["department"] else ""
        print(f"\n{i}. {r['professor']}{dept}   score {r['score']:.3f}")
        print(f"   {r['summary']}")
        for s in r["sources"]:
            print(f"   Source: {s['title'] or s['url']} {s['url']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query")
    parser.add_argument("--method", choices=["semantic", "keyword"], default="semantic")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--no-llm", action="store_true", help="skip query expansion and summaries")
    args = parser.parse_args()
    print_results(run(args.query, args.method, args.top, expand=not args.no_llm, summarize=not args.no_llm))
