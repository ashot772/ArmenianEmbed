# Evaluation Results

## Overview

This directory contains the evaluation results of ArmenianEmbed,
a fine-tuned Armenian text embedding model based on
`intfloat/multilingual-e5-base`.

The model is trained using contrastive learning with
Multiple Negatives Ranking Loss (MNRL).

## Evaluation Setup

- Evaluation samples: 10,887
- Candidate passages: 10,887
- Maximum sequence length: 256
- Base model: `intfloat/multilingual-e5-base`
- Fine-tuning: 3 epochs
- Training batch size: 32
- Learning rate: 2e-5
- Temperature: 0.05

Both Armenian-script and transliterated Armenian queries are evaluated.

## Armenian Query Results

| Metric | Baseline | ArmenianEmbed |
|---|---:|---:|
| Recall@1 | 0.1667 | **0.3952** |
| Recall@5 | 0.2705 | **0.5640** |
| MRR | 0.2185 | **0.4757** |
| nDCG@10 | 0.2359 | **0.5058** |

## Transliteration Query Results

| Metric | Baseline | ArmenianEmbed |
|---|---:|---:|
| Recall@1 | 0.0141 | **0.1313** |
| Recall@5 | 0.0277 | **0.2331** |
| MRR | 0.0224 | **0.1852** |
| nDCG@10 | 0.0237 | **0.2024** |

## Key Findings

- ArmenianEmbed improves Armenian Recall@1 from 16.67% to 39.52%.
- ArmenianEmbed improves Armenian Recall@5 from 27.05% to 56.40%.
- Transliteration Recall@1 improves from 1.41% to 13.13%.
- Transliteration Recall@5 improves from 2.77% to 23.31%.

These results indicate substantial retrieval improvements on the
current evaluation dataset for both Armenian script and transliteration.

## Evaluation Methodology

The evaluation compares the baseline and fine-tuned models using
the same evaluation pipeline and candidate passage corpus.

Metrics:
- Recall@K: whether the relevant passage appears in the top K results.
- MRR: mean reciprocal rank of the relevant passage.
- nDCG@10: ranking quality within the top 10 results.

## Files

- `baseline_results.json`: results from the initial baseline run.
- `comparison_results.json`: baseline and ArmenianEmbed results
  from the same comparative evaluation run.

Note: The initial baseline run and the baseline rerun in
`comparison_results.json` have slightly different metric values.
For direct model comparison, use the baseline values inside
`comparison_results.json`.

## Limitations

These results are specific to the current dataset and evaluation setup.
They do not by themselves establish generalization to all Armenian
domains or real-world RAG applications.

Further evaluation on independent datasets and real-world retrieval
queries is needed.
