# ArmenianEmbed
### Fine-Tuning Multilingual Embeddings for Armenian Semantic Retrieval

ArmenianEmbed is a research project focused on improving semantic retrieval for Armenian text by fine-tuning a pretrained multilingual embedding model.

The project investigates whether a relatively small collection of Armenian query–passage pairs can improve retrieval quality for both Armenian-script and transliterated Armenian queries.

In addition to the embedding research, the project includes a practical Retrieval-Augmented Generation (RAG) demonstration built on the Armenian Tax Code, combining ArmenianEmbed retrieval with Qwen answer generation through a Streamlit interface.

---

## Research Overview

### Research Question

Can contrastive fine-tuning of a pretrained multilingual embedding model on curated Armenian query–passage pairs improve Armenian semantic retrieval compared with the original pretrained model?

### Research Inspiration: “Less is More”

This project is inspired by:

**Less is More: Adapting Text Embeddings for Low-Resource Languages with Small Scale Noisy Synthetic Data**

The paper studies adapting multilingual embedding models to Armenian using a relatively small collection of synthetic training pairs derived from translated Reddit data. It reports improvements from fine-tuning multilingual embeddings with approximately 10,000 noisy synthetic pairs.

ArmenianEmbed is an **adapted reproduction attempt** of this central idea. It uses the same publicly released Reddit-based Armenian dataset as a starting point, while introducing an additional focus on transliterated Armenian queries and evaluating retrieval in a separate project benchmark.

This is not an exact replication of every experiment or evaluation setting from the original paper.

**References:**
- [Original paper — ACL Anthology](https://aclanthology.org/2026.loreslm-1.31/)
- [Paper — arXiv](https://arxiv.org/abs/2603.22290)
- [Source dataset — Metric-AI/reddit_10K_hye](https://huggingface.co/datasets/Metric-AI/reddit_10K_hye)

The source dataset contains Reddit title and body text translated into Armenian using Gemma-2-27B-it. Its Hugging Face dataset card identifies the license as CC BY-NC 4.0. Please review the dataset card and applicable source-data terms before redistribution or commercial use.

---

## Dataset

### Training Data

The project uses a processed training dataset with:

- **9,460** query–positive passage rows.
- An Armenian-script query (`query_arm`).
- A transliterated Armenian query (`query_translit`).
- A corresponding positive passage (`positive`).

Each training row provides two query representations associated with the same positive passage:

1. Armenian script.
2. Latin-character transliteration.

This gives the model 18,920 query views across the two training stages.

### Evaluation Data

The held-out evaluation dataset contains:

- **10,887** evaluation query rows.
- **10,887** candidate passages.
- Armenian-script and transliterated query versions.
- A target `passage_id` for each query.

The training and evaluation passage sets have no overlap.

The evaluation corpus is fixed across the baseline and fine-tuned model comparisons.

### Expected Local Dataset Files

The processed CSV files are not committed to this repository. Place the prepared files at:

```text
data/
├── processed/
│   └── train.csv
└── evaluation/
    └── evaluation.csv
```

Expected training columns:

```text
query_arm
query_translit
positive
```

Expected evaluation columns:

```text
query_arm
query_translit
positive
passage_id
```

The evaluation script expects passage IDs to correspond to the row order of the candidate passage collection.

The source dataset is linked above. The project-specific processed training and evaluation files must be prepared separately.

---

## Model and Training

### Base Model

`intfloat/multilingual-e5-base`

- Embedding dimension: **768**
- Maximum sequence length: **256 tokens**
- Query prefix: `query:`
- Passage prefix: `passage:`

### Fine-Tuning Method

The model is fine-tuned using **Multiple Negatives Ranking Loss (MNRL)**.

For each batch, a query is paired with its corresponding positive passage. Other passages in that batch serve as in-batch negatives.

The implementation:

1. Produces query and passage embeddings.
2. L2-normalizes both embedding sets.
3. Computes cosine similarity through a matrix multiplication.
4. Divides similarity logits by the temperature.
5. Applies cross-entropy loss with the matching query–passage pairs as targets.

Armenian and transliteration examples are processed through separate data loaders, sequentially updating the same model weights during each epoch.

A unique-passage batch sampler prevents duplicate positive passage IDs within a batch.

### Training Configuration

| Parameter | Value |
|---|---|
| Base model | `intfloat/multilingual-e5-base` |
| Loss | Multiple Negatives Ranking Loss |
| Optimizer | AdamW |
| Learning rate | `2e-5` |
| Batch size | 32 |
| Epochs | 3 |
| Temperature | 0.05 |
| Maximum sequence length | 256 |
| Warmup ratio | 0.1 |
| Gradient clipping | 1.0 |
| Learning-rate scheduler | Linear warmup and decay |
| Compute | NVIDIA T4 GPU |
| Training platform | Modal |

### Training Loss

The following values are the actual average losses printed at the end of each epoch.

| Epoch | Armenian Loss | Transliteration Loss |
|---|---:|---:|
| 1 | 1.0076 | 2.0900 |
| 2 | 0.3839 | 1.2626 |
| 3 | 0.2293 | 0.9467 |

Training loss decreased across all three epochs for both query types. Retrieval performance is evaluated separately on the held-out benchmark.

### Model Checkpoints

Training checkpoints are stored in the persistent Modal volume `armenian-embed-training`:

```text
/outputs/armenian-embed/
├── epoch-1/
├── epoch-2/
├── epoch-3/
└── final/
```

Model weights are not stored in this Git repository.

---

## Retrieval Evaluation

The pretrained baseline and ArmenianEmbed are evaluated under the same conditions:

- Same evaluation query rows.
- Same candidate passage collection.
- Same `query:` and `passage:` prefixes.
- Maximum sequence length of 256.
- L2-normalized embeddings.
- Cosine similarity ranking.

The evaluation measures retrieval quality independently of