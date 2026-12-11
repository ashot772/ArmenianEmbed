
import json
from pathlib import Path

import numpy as np
import requests


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

EMBEDDINGS_PATH = (
    BASE_DIR / "data/tax_code/embeddings_new_20261212/embeddings.npy"
)

METADATA_PATH = (
    BASE_DIR / "data/tax_code/embeddings_new_20261212/metadata.jsonl"
)

API_URL = (
    "https://ashot772--armenian-embed-inference-embed.us-east.modal.run"
)


# ============================================================
# RETRIEVAL ENGINE
# ============================================================

class TaxCodeRetriever:

    def __init__(self):
        self.embeddings = np.load(EMBEDDINGS_PATH)

        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata = [
                json.loads(line)
                for line in f
                if line.strip()
            ]

        if self.embeddings.shape != (len(self.metadata), 768):
            raise ValueError("Embeddings and metadata mismatch")

        print(f"Loaded {len(self.metadata)} documents")
        print(f"Embedding dimension: {self.embeddings.shape[1]}")

    def embed_query(self, query: str) -> np.ndarray:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        response = requests.post(
            API_URL,
            json={
                "text": query,
                "mode": "query",
            },
            timeout=120,
        )

        response.raise_for_status()

        result = response.json()

        embedding = np.asarray(
            result["embedding"],
            dtype=np.float32,
        )

        if embedding.shape != (768,):
            raise ValueError(
                f"Unexpected query embedding shape: {embedding.shape}"
            )

        return embedding

    def search(
        self,
        query: str,
        top_k: int = 5,
        document_type: str | None = None,
    ) -> list[dict]:

        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        query_embedding = self.embed_query(query)

        # Cosine similarity (both vectors are normalized)
        scores = self.embeddings @ query_embedding

        # Optional document type filtering
        candidate_indices = np.arange(len(self.metadata))

        if document_type is not None:
            if document_type not in {"article", "table"}:
                raise ValueError(
                    "document_type must be 'article' or 'table'"
                )

            candidate_indices = np.array([
                i for i, doc in enumerate(self.metadata)
                if doc["document_type"] == document_type
            ])

        if len(candidate_indices) == 0:
            return []

        ranked_indices = candidate_indices[
            np.argsort(scores[candidate_indices])[::-1]
        ][:top_k]

        results = []

        for index in ranked_indices:
            doc = self.metadata[int(index)]

            results.append({
                "score": float(scores[index]),
                "document": doc,
            })

        return results
