"""Compare keyword search (baseline) against semantic search on the labeled test queries.

Usage:
    python -m eval.evaluate                       # both methods, no LLM
    python -m eval.evaluate --methods keyword     # baseline only (no model download needed)
    python -m eval.evaluate --use-llm             # include LLM query expansion

Metrics (computed on the top K professors returned):
  - Precision@K: share of returned professors that are relevant
  - Recall@K:    share of relevant professors that were returned
  - Cross-dept hit rate: share of queries where at least one relevant professor
    from OUTSIDE the expected department appears in the top K

Labeling: in eval/test_queries.csv, list every relevant professor for each query,
separated by semicolons. Have both partners agree on the labels, and write them
BEFORE looking at the system's output so the test is fair.
"""

import argparse
import csv
from pathlib import Path

from src.agent.agent import run
from src.index.search import get_searcher

TEST_FILE = Path(__file__).parent / "test_queries.csv"


def load_queries():
    with open(TEST_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["relevant"] = {p.strip() for p in r["relevant_professors"].split(";") if p.strip()}
    return rows


def evaluate(method, queries, k, use_llm):
    searcher = get_searcher(method)
    p_total = r_total = cross_hits = 0.0
    per_query = []

    for q in queries:
        out = run(q["query"], method=method, top_n=k, expand=use_llm, summarize=False, searcher=searcher)
        returned = [(r["professor"], r["department"]) for r in out["results"]]
        hits = [(p, d) for p, d in returned if p in q["relevant"]]

        precision = len(hits) / k
        recall = len(hits) / len(q["relevant"]) if q["relevant"] else 0.0
        cross = any(d and d != q["expected_department"] for _, d in hits)

        p_total += precision
        r_total += recall
        cross_hits += cross
        per_query.append((q["query_id"], precision, recall, cross))

    n = len(queries)
    return {"precision": p_total / n, "recall": r_total / n, "cross_dept": cross_hits / n, "per_query": per_query}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", default=["keyword", "semantic"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--use-llm", action="store_true")
    args = parser.parse_args()

    queries = load_queries()
    print(f"Evaluating {len(queries)} queries, top {args.k} professors\n")

    summary = {}
    for method in args.methods:
        try:
            res = evaluate(method, queries, args.k, args.use_llm)
        except (FileNotFoundError, ImportError) as e:
            print(f"Skipping {method}: {e}\n")
            continue
        summary[method] = res
        print(f"== {method} ==")
        for qid, p, r, c in res["per_query"]:
            print(f"  {qid}: P@{args.k}={p:.2f}  R@{args.k}={r:.2f}  cross-dept={'yes' if c else 'no'}")
        print()

    print(f"{'method':<10} {'P@'+str(args.k):>7} {'R@'+str(args.k):>7} {'cross-dept':>11}")
    for method, res in summary.items():
        print(f"{method:<10} {res['precision']:>7.2f} {res['recall']:>7.2f} {res['cross_dept']:>11.2f}")


if __name__ == "__main__":
    main()
