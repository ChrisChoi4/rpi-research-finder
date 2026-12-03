"""
step4_evaluate.py
-----------------
STEP 4: Measure how well each search method works, for the "model performance" part of the report.

How to run (after steps 1 and 2):
    python step2_build_embeddings.py --all    # build embeddings for every model being compared
    python step4_evaluate.py

It compares:
    - Keyword search (TF-IDF), the baseline
    - Each embedding model in EVALUATION_MODELS (settings.py) that has embeddings built

It uses test_queries.csv: example searches plus the professors a person judged relevant.
WRITE THESE LABELS BEFORE LOOKING AT THE SEARCH RESULTS, so the test is fair.

Metrics (computed on the top K professors returned for each query):
    Precision@K  share of the returned professors that are relevant
    Recall@K     share of the relevant professors that were returned
    Hit rate@K   share of queries with at least one relevant professor in the top K

Output:
    A results table in the terminal, also saved to data/evaluation_results.csv for the report.
"""

import pandas as pd

import settings
from search_engine import KeywordSearch, SemanticSearch

K = 5  # how many results to check per query


def load_test_queries():
    queries = pd.read_csv(settings.TEST_QUERIES_FILE).fillna("")
    # "Name One; Name Two" -> {"name one", "name two"}  (lowercase so capitalization doesn't matter)
    queries["relevant"] = queries["relevant_professors"].apply(
        lambda names: {name.strip().lower() for name in names.split(";") if name.strip()}
    )
    return queries[queries["relevant"].apply(len) > 0]


def check_names_exist(queries, faculty):
    """Warn about labeled names that aren't in faculty.csv (usually a typo), since they can never be found."""
    known = set(faculty["name"].str.lower())
    for row in queries.itertuples():
        for name in row.relevant - known:
            print(f"Warning: '{name}' (query {row.query_id}) is not in faculty.csv. Check the spelling.")


def evaluate(search_method, queries):
    precision_scores, recall_scores, hits = [], [], []
    for row in queries.itertuples():
        # minimum_score is set very low so every method returns a full top K to compare.
        results = search_method.search(row.query, number_of_results=K, minimum_score=-1.0)
        returned = set(results["name"].str.lower())
        found = len(returned & row.relevant)

        precision_scores.append(found / K)
        recall_scores.append(found / len(row.relevant))
        hits.append(found > 0)

    return {
        "method": search_method.name,
        f"precision@{K}": sum(precision_scores) / len(queries),
        f"recall@{K}": sum(recall_scores) / len(queries),
        f"hit_rate@{K}": sum(hits) / len(queries),
    }


def main():
    queries = load_test_queries()
    if queries.empty:
        raise SystemExit("test_queries.csv has no labeled queries yet.")

    try:
        methods = [KeywordSearch()]
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error))  # print a clear message instead of a long error
    for model_name in settings.EVALUATION_MODELS:
        if settings.embeddings_file(model_name).exists():
            methods.append(SemanticSearch(model_name))
        else:
            print(f"Skipping {model_name}: no embeddings yet "
                  f"(run: python step2_build_embeddings.py --model {model_name})")

    check_names_exist(queries, methods[0].faculty)
    print(f"\nEvaluating {len(methods)} methods on {len(queries)} test queries (top {K})...\n")

    table = pd.DataFrame([evaluate(method, queries) for method in methods])
    print(table.to_string(index=False, float_format="%.2f"))

    output_file = settings.DATA_FOLDER / "evaluation_results.csv"
    table.to_csv(output_file, index=False)
    print(f"\nSaved to {output_file}")
    print(f"Note: if a query has only 1 relevant professor, its best possible precision@{K} is {1 / K:.2f}.")


if __name__ == "__main__":
    main()
