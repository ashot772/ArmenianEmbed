# ArmenianEmbed Evaluation Report

## Overview

This directory contains the retrieval evaluation results for ArmenianEmbed, a fine-tuned version of `intfloat/multilingual-e5-base`.

The evaluation compares the pretrained baseline and fine-tuned model on the same held-out Armenian retrieval benchmark.

## Evaluation Setup

| Setting | Value |
|---|---:|
| Evaluation query rows | 10,887 |
| Candidate passages | 10,887 |
| Maximum sequence length | 256 |
| Embedding dimension | 768 |
| Base model | `intfloat/multilingual-e5-base` |
| Fine-tuning epochs | 3 |
| Training batch size | 32 |
| Learning rate | 2e-5 |
| MNRL temperature | 0.05 |

Both Armenian-script and transliterated Armenian queries are evaluated.

The evaluation uses `query:` and `passage:` prefixes, normalized embeddings, and cosine similarity ranking. The candidate passage corpus is fixed for all comparisons.

There is no passage overlap between the training and evaluation sets.

## Armenian Query Results

| Metric | Baseline | ArmenianEmbed | Difference |
|---|---:|---:|---:|
| Recall@1 | 16.67% | **39.52%** | +22.84 pp |
| Recall@5 | 27.05% | **56.40%** | +29.35 pp |
| MRR | 21.85% | **47.57%** | +25.73 pp |
| nDCG@10 | 23.59% | **50.58%** | +26.99 pp |

## Transliteration Query Results

| Metric | Baseline | ArmenianEmbed | Difference |
|---|---:|---:|---:|
| Recall@1 | 1.41% | **13.13%** | +11.72 pp |
| Recall@5 | 2.77% | **23.31%** | +20.54 pp |
| MRR | 2.24% | **18.52%** | +16.28 pp |
| nDCG@10 | 2.37% | **20.24%** | +17.87 pp |

## Paired Bootstrap Confidence Intervals

Uncertainty in the metric differences was analyzed using 10,000 paired bootstrap resamples with random seed 42.

Query rows were resampled with replacement using the same sampled indices for baseline and ArmenianEmbed. The candidate passage corpus remained fixed.

The following intervals are for the difference:

**ArmenianEmbed − Baseline**, expressed in percentage points.

| Query Type | Metric | Difference | 95% CI |
|---|---|---:|---:|
| Armenian | Recall@1 | +22.84 pp | [21.93, 23.76] |
| Armenian | Recall@5 | +29.35 pp | [28.38, 30.29] |
| Armenian | MRR | +25.73 pp | [24.94, 26.52] |
| Armenian | nDCG@10 | +26.99 pp | [26.22, 27.78] |
| Transliteration | Recall@1 | +11.72 pp | [11.08, 12.34] |
| Transliteration | Recall@5 | +20.54 pp | [19.77, 21.31] |
| Transliteration | MRR | +16.28 pp | [15.67, 16.89] |
| Transliteration | nDCG@10 | +17.87 pp | [17.25, 18.51] |

All eight confidence intervals exclude zero.

These intervals quantify query-sampling uncertainty under the current evaluation protocol. They do not account for all possible sources of experimental uncertainty or establish generalization to other domains.

## Training Loss

The average training loss at the end of each epoch:

| Epoch | Armenian Loss | Transliteration Loss |
|---|---:|---:|
| 1 | 1.0076 | 2.0900 |
| 2 | 0.3839 | 1.2626 |
| 3 | 0.2293 | 0.9467 |

Both loss curves decreased over the three training epochs.

Training loss and retrieval metrics measure different aspects of the experiment. The held-out retrieval evaluation is used to assess retrieval performance.

## Files

- `baseline_results.json` — results from the initial baseline evaluation.
- `comparison_results.json` — compact baseline and ArmenianEmbed comparison metrics.
- `detailed_comparison_results.json` — comparison metrics and per-query ranks for both models and both query types.

The detailed file contains 10,887 query ranks for each of the four conditions:

- Baseline — Armenian queries.
- Baseline — transliteration queries.
- ArmenianEmbed — Armenian queries.
- ArmenianEmbed — transliteration queries.

These rank arrays can be used to independently recompute retrieval metrics and paired bootstrap confidence intervals.

For direct model comparison, use the baseline values in `comparison_results.json`, since they were produced in the same comparative evaluation run as ArmenianEmbed.

## Interpretation

Fine-tuning substantially improved retrieval performance for both Armenian-script and transliterated queries on this benchmark.

Transliteration retrieval remains weaker in absolute terms than Armenian-script retrieval, indicating an opportunity for further work.

The findings are specific to the current dataset and evaluation setup. Additional independent benchmarks are needed to assess broader generalization.