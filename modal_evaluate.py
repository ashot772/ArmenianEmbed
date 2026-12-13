
import modal
import json 

app = modal.App("armenian-embed-evaluation")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "sentence-transformers==6.3.0",
        "transformers==5.24.0",
        "pandas",
        "numpy",
    )
)

cache_volume = modal.Volume.from_name("armenian-embed-cache")
data_volume = modal.Volume.from_name("armenian-embed-data")
training_volume = modal.Volume.from_name("armenian-embed-training")

BASELINE_MODEL = "intfloat/multilingual-e5-base"
FINETUNED_MODEL = "/outputs/armenian-embed/final"


@app.function(
    image=image,
    gpu="T4",
    timeout=7200,
    volumes={
        "/root/.cache/huggingface": cache_volume,
        "/data": data_volume,
        "/outputs": training_volume,
    },
)
def evaluate():
    import json
    import numpy as np
    import pandas as pd
    import torch
    from pathlib import Path
    from sentence_transformers import SentenceTransformer

    # Load evaluation dataset
    df = pd.read_csv("/data/evaluation.csv")

    assert len(df) == 10887
    assert df["passage_id"].tolist() == list(range(len(df)))

    passages = df["positive"].tolist()
    queries_arm = df["query_arm"].tolist()
    queries_translit = df["query_translit"].tolist()
    ground_truth = df["passage_id"].to_numpy()

    device = "cuda"
    print("GPU:", torch.cuda.get_device_name(0))
    print("Evaluation samples:", len(df))

    def calculate_metrics(query_embeddings, passage_embeddings):
        passage_tensor = torch.tensor(
            passage_embeddings,
            dtype=torch.float32,
            device=device,
        )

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

            scores = batch_queries @ passage_tensor.T

            gt_indices = torch.tensor(
                batch_gt,
                dtype=torch.long,
                device=device,
            )

            gt_scores = scores[
                torch.arange(len(batch_gt), device=device),
                gt_indices,
            ]

            batch_ranks = (
                (scores > gt_scores.unsqueeze(1)).sum(dim=1) + 1
            )

            ranks.extend(batch_ranks.cpu().tolist())

        ranks = np.array(ranks)

        return {
            "Recall@1": float(np.mean(ranks <= 1)),
            "Recall@5": float(np.mean(ranks <= 5)),
            "MRR": float(np.mean(1.0 / ranks)),
            "nDCG@10": float(
                np.mean(
                    np.where(
                        ranks <= 10,
                        1.0 / np.log2(ranks + 1),
                        0.0,
                    )
                )
            ),
            "per_query_ranks": ranks.tolist(),
        }

    def evaluate_model(model_name, model_path):
        print("\n" + "=" * 50)
        print("Loading:", model_name)
        print("=" * 50)

        model = SentenceTransformer(
            model_path,
            device=device,
        )
        model.max_seq_length = 256

        print("Model device:", model.device)
        print("Max sequence length:", model.max_seq_length)

        print("\nEncoding passages...")
        passage_embeddings = model.encode(
            [f"passage: {text}" for text in passages],
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        print("\nEncoding Armenian queries...")
        arm_embeddings = model.encode(
            [f"query: {text}" for text in queries_arm],
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        print("\nEncoding transliteration queries...")
        translit_embeddings = model.encode(
            [f"query: {text}" for text in queries_translit],
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        print("\nEvaluating Armenian...")
        arm_metrics = calculate_metrics(
            arm_embeddings,
            passage_embeddings,
        )

        print("\nEvaluating transliteration...")
        translit_metrics = calculate_metrics(
            translit_embeddings,
            passage_embeddings,
        )

        del model
        torch.cuda.empty_cache()

        return {
            "Armenian": arm_metrics,
            "Transliteration": translit_metrics,
        }

    # Evaluate both models under identical conditions
    baseline_results = evaluate_model(
        BASELINE_MODEL,
        BASELINE_MODEL,
    )

    finetuned_results = evaluate_model(
        "ArmenianEmbed",
        FINETUNED_MODEL,
    )

    detailed_results = {
        "evaluation_samples": len(df),
        "candidate_passages": len(passages),
        "max_seq_length": 256,
        "baseline": baseline_results,
        "armenian_embed": finetuned_results,
    }

    # Create a compact version without per-query ranks.
    summary_results = {
        "evaluation_samples": len(df),
        "candidate_passages": len(passages),
        "max_seq_length": 256,
        "baseline": {
            query_type: {
                key: value
                for key, value in metrics.items()
                if key != "per_query_ranks"
            }
            for query_type, metrics in baseline_results.items()
        },
        "armenian_embed": {
            query_type: {
                key: value
                for key, value in metrics.items()
                if key != "per_query_ranks"
            }
            for query_type, metrics in finetuned_results.items()
        },
    }

    print("\n" + "=" * 50)
    print("FINAL COMPARISON")
    print("=" * 50)
    print(json.dumps(summary_results, indent=4))

    output_dir = Path("/data/evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    detailed_path = output_dir / "detailed_comparison_results.json"
    summary_path = output_dir / "comparison_results.json"

    with open(detailed_path, "w", encoding="utf-8") as f:
        json.dump(detailed_results, f, indent=2, ensure_ascii=False)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2, ensure_ascii=False)

    data_volume.commit()

    print("\nDetailed results saved:", detailed_path)
    print("Summary results saved:", summary_path)

    return summary_results


@app.local_entrypoint()
def main():
    result = evaluate.remote()
    print("\nEvaluation completed!")
    print(json.dumps(result, indent=4))

