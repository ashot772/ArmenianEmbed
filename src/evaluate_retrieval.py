import json
import sys
from pathlib import Path

from retrieval import TaxCodeRetriever


BASE_DIR = Path(__file__).resolve().parent.parent
TEST_PATH = BASE_DIR / "data/evaluation/rag/test_queries.json"


def evaluate():
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        test_queries = json.load(f)

    retriever = TaxCodeRetriever()

    recall_5 = 0
    recall_10 = 0
    reciprocal_ranks = []

    print("\nBASELINE RETRIEVAL EVALUATION")
    print("=" * 70)

    for item in test_queries:
        query = item["query"]
        expected = str(item["expected_article"])

        results = retriever.search(query, top_k=10)

        ranked_articles = [
            str(result["document"].get("article_number"))
            for result in results
        ]

        rank = next(
            (
                i + 1
                for i, article in enumerate(ranked_articles)
                if article == expected
            ),
            None,
        )

        if rank is not None and rank <= 5:
            recall_5 += 1

        if rank is not None:
            recall_10 += 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0)

        print(f"\nQuestion: {query}")
        print(f"Expected article: {expected}")
        print(f"Actual rank: {rank}")
        print("Top 10:")
        for i, result in enumerate(results, start=1):
            doc = result["document"]
            print(
        f"{i:2d}. Article {doc.get('article_number'):>5} | "
        f"Score: {result['score']:.5f} | "
        f"{doc.get('title', '')}"
    )

    total = len(test_queries)

    print("\n" + "=" * 70)
    print("FINAL METRICS")
    print("=" * 70)
    print(f"Recall@5: {recall_5 / total:.4f}")

    print(f"Recall@10: {recall_10 / total:.4f}")
    print(f"MRR: {sum(reciprocal_ranks) / total:.4f}")
    print(f"Total queries: {total}")


if __name__ == "__main__":
    evaluate()
