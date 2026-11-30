# Paper 1: Less is More

## Bibliography

Title: Less is More: Adapting Text Embeddings for Low-Resource Languages with Small Scale Noisy Synthetic Data

Authors: Zaruhi Navasardyan, Bagratuni Minsayan,
Spartak Bughdaryan, Hrant Davtyan

Venue: LoResLM @ EACL 2026

URL: https://aclanthology.org/2026.loreslm-1.31/

## Research Problem

Adapting text embedding models to low-resource languages
with limited training data.

## Methodology

- Start with multilingual E5.
- Generate synthetic Armenian training pairs.
- Use translated English Reddit title-body pairs.
- Fine-tune using contrastive learning.

## Main Findings

- 10,000 synthetic pairs can provide substantial improvements.
- Reported 11-12% average improvements across the benchmark.
- Retrieval showed 20%+ relative improvement.
- Increasing dataset size did not provide significant additional gains.

## Relevance to ArmenianEmbed

This paper is directly related to our project.
It establishes an important baseline for Armenian
embedding adaptation.

## Questions for Further Investigation

1. How robust are models to Armenian transliteration?
2. How well do models generalize to unseen domains?
3. How does natural Armenian query data compare
   with translated synthetic data?
4. Can we improve retrieval robustness under
   spelling variation and informal language?

## Limitations / Research Gaps

To be investigated after reading the full paper.

## Status

Abstract reviewed. Full paper review pending.
