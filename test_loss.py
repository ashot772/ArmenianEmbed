import torch

from armenianembed.training.loss import (
    multiple_negatives_ranking_loss,
)


torch.manual_seed(42)

query_embeddings = torch.randn(
    32, 768, requires_grad=True
)

passage_embeddings = torch.randn(
    32, 768, requires_grad=True
)

loss = multiple_negatives_ranking_loss(
    query_embeddings,
    passage_embeddings,
)

print("Loss:", loss.item())

loss.backward()

print("Loss test passed!")