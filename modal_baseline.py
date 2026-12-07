
import modal

app = modal.App("armenian-embed-baseline")

# --------------------------------------------------
# 1. Environment
# --------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "sentence-transformers",
        "pandas",
        "numpy",
    )
)

# --------------------------------------------------
# 2. Modal Volumes
# --------------------------------------------------

volume = modal.Volume.from_name(
    "armenian-embed-cache",
    create_if_missing=True,
)

data_volume = modal.Volume.from_name(
    "armenian-embed-data",
)

MODEL_NAME = "intfloat/multilingual-e5-base"


# --------------------------------------------------
# 3. GPU Check
# --------------------------------------------------

@app.function(
    image=image,
    gpu="T4",
    timeout=300,
    volumes={
        "/root/.cache/huggingface": volume,
    },
)
def check_gpu():
    import torch

    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    return {
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
    }


# --------------------------------------------------
# 4. Load Model
# --------------------------------------------------

@app.function(
    image=image,
    gpu="T4",
    timeout=600,
    volumes={
        "/root/.cache/huggingface": volume,
        "/data": data_volume,
    },
)
def load_model():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        MODEL_NAME,
        device="cuda",
    )

    print("Model loaded successfully!")
    print("Device:", model.device)

    return str(model.device)


# --------------------------------------------------
# 5. Check Dataset
# --------------------------------------------------

@app.function(
    image=image,
    timeout=300,
    volumes={
        "/data": data_volume,
    },
)
def check_dataset():
    import pandas as pd
    from pathlib import Path

    train_path = Path("/data/train.csv")
    eval_path = Path("/data/evaluation.csv")

    print("Train exists:", train_path.exists())
    print("Evaluation exists:", eval_path.exists())

    train_df = pd.read_csv(train_path)
    eval_df = pd.read_csv(eval_path)

    print("Train shape:", train_df.shape)
    print("Evaluation shape:", eval_df.shape)

    return {
        "train_shape": train_df.shape,
        "evaluation_shape": eval_df.shape,
    }


# --------------------------------------------------
# 6. Inspect Evaluation Dataset
# --------------------------------------------------

@app.function(
    image=image,
    timeout=300,
    volumes={
        "/data": data_volume,
    },
)
def inspect_evaluation():
    import pandas as pd

    eval_df = pd.read_csv("/data/evaluation.csv")

    expected_ids = list(range(len(eval_df)))

    ids_match = (
        eval_df["passage_id"].tolist() == expected_ids
    )

    print("Passage IDs match row indices:", ids_match)

    assert ids_match, "Passage ID mapping is incorrect!"

    print("Columns:", eval_df.columns.tolist())

    print("\nFirst 5 rows:")
    print(
        eval_df[
            ["query_arm", "query_translit", "positive", "passage_id"]
        ].head().to_string()
    )

    print("\nUnique passage IDs:", eval_df["passage_id"].nunique())
    print("Unique positive passages:", eval_df["positive"].nunique())

    return {
        "rows": len(eval_df),
        "unique_passage_ids": eval_df["passage_id"].nunique(),
        "unique_positive_passages": eval_df["positive"].nunique(),
        "ids_match": ids_match,
    }


# --------------------------------------------------
# 7. Generate Baseline Embeddings
# --------------------------------------------------

@app.function(
    image=image,
    gpu="T4",
    timeout=1800,
    volumes={
        "/root/.cache/huggingface": volume,
        "/data": data_volume,
    },
)
def generate_baseline_embeddings():
    import pandas as pd
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from pathlib import Path

    eval_df = pd.read_csv("/data/evaluation.csv")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cuda",
    )

    print("Model loaded:", model.device)

    passages = eval_df["positive"].tolist()
    queries_arm = eval_df["query_arm"].tolist()
    queries_translit = eval_df["query_translit"].tolist()

    print("Encoding passages...")
    passage_embeddings = model.encode(
        ["passage: " + text for text in passages],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    print("Encoding Armenian queries...")
    arm_embeddings = model.encode(
        ["query: " + text for text in queries_arm],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    print("Encoding transliterated queries...")
    translit_embeddings = model.encode(
        ["query: " + text for text in queries_translit],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    output_dir = Path("/data/baseline_embeddings")
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "passages.npy", passage_embeddings)
    np.save(output_dir / "queries_arm.npy", arm_embeddings)
    np.save(output_dir / "queries_translit.npy", translit_embeddings)

    print("\nEmbedding shapes:")
    print("Passages:", passage_embeddings.shape)
    print("Armenian:", arm_embeddings.shape)
    print("Transliteration:", translit_embeddings.shape)

    data_volume.commit()

    return {
        "passages": passage_embeddings.shape,
        "queries_arm": arm_embeddings.shape,
        "queries_translit": translit_embeddings.shape,
    }


# --------------------------------------------------
# 8. Evaluate Baseline
# --------------------------------------------------

@app.function(
    image=image,
    gpu="T4",
    timeout=1800,
    volumes={
        "/data": data_volume,
    },
)
def evaluate_baseline():
    import numpy as np
    import pandas as pd
    import torch
    import json
    from pathlib import Path

    # Load evaluation data
    eval_df = pd.read_csv("/data/evaluation.csv")

    # Load embeddings
    embedding_dir = Path("/data/baseline_embeddings")

    passages = np.load(embedding_dir / "passages.npy")
    queries_arm = np.load(embedding_dir / "queries_arm.npy")
    queries_translit = np.load(
        embedding_dir / "queries_translit.npy"
    )

    # Validate dimensions and passage mapping
    assert len(passages) == len(eval_df)
    assert len(queries_arm) == len(eval_df)
    assert len(queries_translit) == len(eval_df)

    ground_truth = eval_df["passage_id"].to_numpy()

    assert np.array_equal(
        ground_truth,
        np.arange(len(eval_df)),
    ), "Passage ID mapping is incorrect!"

    device = "cuda"

    passage_tensor = torch.tensor(
        passages,
        dtype=torch.float32,
        device=device,
    )

    # --------------------------------------------------
    # Calculate Retrieval Metrics
    # --------------------------------------------------

    def calculate_metrics(query_embeddings, ground_truth):
        query_tensor = torch.tensor(
            query_embeddings,
            dtype=torch.float32,
            device=device,
        )

        ranks = []

        for start in range(0, len(query_tensor), 128):
            end = min(start + 128, len(query_tensor))

            batch_queries = query_tensor[start:end]
            batch_gt = ground_truth[start:end]

            # Similarity against the full passage corpus
            scores = batch_queries @ passage_tensor.T

            # Get similarity scores of correct passages
            gt_indices = torch.tensor(
                batch_gt,
                dtype=torch.long,
                device=device,
            )

            gt_scores = scores[
                torch.arange(len(batch_gt), device=device),
                gt_indices,
            ]

            # Calculate exact rank among all passages
            batch_ranks = (
                (scores > gt_scores.unsqueeze(1))
                .sum(dim=1) + 1
            )

            ranks.extend(batch_ranks.cpu().tolist())

        ranks = np.array(ranks)

        recall_1 = np.mean(ranks <= 1)
        recall_5 = np.mean(ranks <= 5)

        mrr = np.mean(1.0 / ranks)

        ndcg_10 = np.mean(
            np.where(
                ranks <= 10,
                1.0 / np.log2(ranks + 1),
                0.0,
            )
        )

        return {
            "Recall@1": float(recall_1),
            "Recall@5": float(recall_5),
            "MRR": float(mrr),
            "nDCG@10": float(ndcg_10),
        }

    # --------------------------------------------------
    # Evaluate Armenian Queries
    # --------------------------------------------------

    print("Evaluating Armenian queries...")

    arm_metrics = calculate_metrics(
        queries_arm,
        ground_truth,
    )

    # --------------------------------------------------
    # Evaluate Transliteration Queries
    # --------------------------------------------------

    print("Evaluating transliteration queries...")

    translit_metrics = calculate_metrics(
        queries_translit,
        ground_truth,
    )

    # --------------------------------------------------
    # Save Results
    # --------------------------------------------------

    results = {
        "model": MODEL_NAME,
        "evaluation_samples": len(eval_df),
        "candidate_passages": len(passages),
        "Armenian": arm_metrics,
        "Transliteration": translit_metrics,
    }

    print("\nBASELINE RESULTS")
    print(json.dumps(results, indent=4))

    output_path = Path("/data/baseline_results.json")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    data_volume.commit()

    print("\nResults saved to:", output_path)

    return results


# --------------------------------------------------
# 9. Main Entry Point
# --------------------------------------------------

@app.local_entrypoint()
def main():
    result = evaluate_baseline.remote()
    print("\nFinal baseline:", result)
