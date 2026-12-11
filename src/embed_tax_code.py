
import json
import time
from pathlib import Path

import numpy as np
import requests
from tqdm import tqdm


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data/tax_code/processed/retrieval_documents.jsonl"
)

OUTPUT_DIR = BASE_DIR / "data/tax_code/embeddings_new_20261212"

EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.npy"
METADATA_PATH = OUTPUT_DIR / "metadata.jsonl"
CHECKPOINT_PATH = OUTPUT_DIR / "checkpoint.json"

API_URL = (
    "https://ashot772--armenian-embed-inference-embed.us-east.modal.run"
)

BATCH_SIZE = 32
EXPECTED_DIMENSION = 768
MAX_RETRIES = 5


# ============================================================
# HELPERS
# ============================================================

def load_documents(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_checkpoint(next_index, embeddings):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.save(
        EMBEDDINGS_PATH,
        np.asarray(embeddings, dtype=np.float32),
    )

    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"next_index": next_index},
            f,
            ensure_ascii=False,
            indent=2,
        )


def request_embeddings(texts):
    payload = {
        "texts": texts,
        "mode": "passage",
    }

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(
                API_URL,
                json=payload,
                timeout=180,
            )

            response.raise_for_status()
            result = response.json()

            embeddings = np.asarray(
                result["embeddings"],
                dtype=np.float32,
            )

            if embeddings.shape != (
                len(texts),
                EXPECTED_DIMENSION,
            ):
                raise ValueError(
                    f"Unexpected embedding shape: {embeddings.shape}"
                )

            if not np.isfinite(embeddings).all():
                raise ValueError("Non-finite embedding values")

            if not np.allclose(
                np.linalg.norm(embeddings, axis=1),
                1.0,
                atol=1e-4,
            ):
                raise ValueError("Embeddings are not normalized")

            return embeddings

        except (requests.RequestException, ValueError, KeyError) as e:
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(
                    f"Batch failed after {MAX_RETRIES} attempts"
                ) from e

            wait_time = 2 ** attempt
            print(f"\nRequest failed: {e}")
            print(f"Retrying in {wait_time}s...")

            time.sleep(wait_time)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    documents = load_documents(INPUT_PATH)

    print("=" * 60)
    print("TAX CODE DOCUMENT EMBEDDING")
    print("=" * 60)
    print("Documents:", len(documents))
    print("Batch size:", BATCH_SIZE)
    print("Expected dimension:", EXPECTED_DIMENSION)

    # Resume from checkpoint if available
    if CHECKPOINT_PATH.exists() and EMBEDDINGS_PATH.exists():
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            checkpoint = json.load(f)

        start_index = checkpoint["next_index"]

        embeddings = np.load(EMBEDDINGS_PATH).tolist()

        if len(embeddings) != start_index:
            raise ValueError(
                "Checkpoint and embeddings file are inconsistent"
            )

        print("Resuming from document:", start_index)

    else:
        start_index = 0
        embeddings = []

    # Generate embeddings
    for start in tqdm(
        range(start_index, len(documents), BATCH_SIZE),
        desc="Embedding documents",
    ):
        batch = documents[start:start + BATCH_SIZE]

        texts = [doc["text"] for doc in batch]

        batch_embeddings = request_embeddings(texts)

        embeddings.extend(batch_embeddings.tolist())

        next_index = start + len(batch)

        save_checkpoint(next_index, embeddings)

    # Final validation
    embeddings_array = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    assert embeddings_array.shape == (
        len(documents),
        EXPECTED_DIMENSION,
    )

    assert np.isfinite(embeddings_array).all()

    norms = np.linalg.norm(embeddings_array, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-4)

    # Save metadata in the same order as embeddings
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        for doc in documents:
            f.write(
                json.dumps(doc, ensure_ascii=False) + "\n"
            )

    print("\n" + "=" * 60)
    print("EMBEDDING COMPLETED")
    print("=" * 60)
    print("Documents:", len(documents))
    print("Embedding shape:", embeddings_array.shape)
    print("Metadata:", METADATA_PATH)
    print("Embeddings:", EMBEDDINGS_PATH)
    print("Mean norm:", float(norms.mean()))
    print("Min norm:", float(norms.min()))
    print("Max norm:", float(norms.max()))


if __name__ == "__main__":
    main()
