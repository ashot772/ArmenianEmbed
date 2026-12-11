
import json
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "tax_code" / "processed"

ARTICLE_CHUNKS = DATA_DIR / "chunks.jsonl"
TABLE_CHUNKS = DATA_DIR / "table_chunks.jsonl"
ARTICLE_METADATA = DATA_DIR / "article_metadata.jsonl"
OUTPUT = DATA_DIR / "retrieval_documents.jsonl"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    article_chunks = read_jsonl(ARTICLE_CHUNKS)
    table_chunks = read_jsonl(TABLE_CHUNKS)
    metadata_records = read_jsonl(ARTICLE_METADATA)

    metadata_by_article = {
        str(item["article_number"]): item
        for item in metadata_records
    }

    documents = []

    # Article chunks
    for chunk in article_chunks:
        article_number = str(chunk["article_number"])
        metadata = metadata_by_article.get(article_number)

        if metadata is None:
            raise ValueError(
                f"Missing metadata for article {article_number}"
            )

        status = metadata["status"]

        if status == "repealed":
            continue

        documents.append({
            "document_type": "article",
            "article_number": article_number,
            "title": chunk["title"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "token_count": chunk["token_count"],
            "status": status,
        })

    # Table chunks
    for chunk in table_chunks:
        article_number = str(chunk["article_number"])
        metadata = metadata_by_article.get(article_number)

        if metadata is None:
            raise ValueError(
                f"Missing metadata for table article {article_number}"
            )

        status = metadata["status"]

        if status == "repealed":
            continue

        documents.append({
            **chunk,
            "article_title": metadata["title"],
            "status": status,
        })

    # Validate
    for i, doc in enumerate(documents):
        required = [
            "document_type",
            "article_number",
            "chunk_index",
            "text",
            "token_count",
            "status",
        ]

        missing = [key for key in required if key not in doc]
        if missing:
            raise ValueError(f"Document {i} missing fields: {missing}")

        if doc["document_type"] not in {"article", "table"}:
            raise ValueError(f"Invalid document type: {doc['document_type']}")

        if not doc["text"].strip():
            raise ValueError(f"Empty text in document {i}")

    with open(OUTPUT, "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print("=" * 55)
    print("RETRIEVAL DATASET REPORT")
    print("=" * 55)
    print("Article chunks:", sum(d["document_type"] == "article" for d in documents))
    print("Table chunks:", sum(d["document_type"] == "table" for d in documents))
    print("Total documents:", len(documents))
    print("Statuses:", dict(Counter(d["status"] for d in documents)))
    print("Types:", dict(Counter(d["document_type"] for d in documents)))
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
