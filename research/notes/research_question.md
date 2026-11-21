# ArmenianEmbed Research Question

## Working Title

Improving Semantic Retrieval for the Armenian Language
Using Contrastive Learning

## Problem Statement

Pretrained multilingual embedding models support Armenian,
but their retrieval performance on Armenian text needs
systematic evaluation.

## Main Research Question

Can contrastive fine-tuning on curated Armenian
query-passage pairs improve semantic retrieval performance
compared to pretrained multilingual embedding models?

## Hypothesis

Contrastive fine-tuning on high-quality Armenian
query-passage pairs can improve Armenian semantic retrieval
without training an embedding model from scratch.

## Evaluation Metrics

- Recall@1
- Recall@5
- MRR
- nDCG@10

## Initial Baseline Candidate

intfloat/multilingual-e5-base

## Research Status

Initial research question drafted.
