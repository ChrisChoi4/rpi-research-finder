"""Step 4: compare TF-IDF, BM25 and each embedding model on test_queries.csv.

Usage:
    python step2_build_embeddings.py --all
    python step4_evaluate.py

Reports precision, recall and hit rate at K and saves them to data/evaluation_results.csv.
"""

import pandas as pd

import settings
from search_engine import BM25Search, KeywordSearch, SemanticSearch

K = 5


def load_test_queries():
    queries = pd.read_csv(settings.TEST_QUERIES_FILE).fillna("")
    # "Name One; Name Two" -> {"name one", "name two"}
    queries["relevant"] = queries["relevant_professors"].apply(
        lambda names: {name.strip().lower() for name in names.split(";") if name.strip()}
    )
    return queries[queries["relevant"].apply(len) > 0]


def check_names_exist(queries, faculty):
    """Warn about labeled names missing from faculty.csv."""
    known = set(faculty["name"].str.lower())
    for row in queries.itertuples():
        for name in row.relevant - known:
            print(f"Warning: '{name}' (query {row.query_id}) is not in faculty.csv. Check the spelling.")


def evaluate(search_method, queries):
    precision_scores, recall_scores, hits = [], [], []
    for row in queries.itertuples():
        # -1.0 disables the score cutoff so every method returns K results.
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
        methods = [KeywordSearch(), BM25Search()]
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error))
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
