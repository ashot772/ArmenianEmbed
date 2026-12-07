import torch
import torch.nn.functional as F


def multiple_negatives_ranking_loss(
    query_embeddings: torch.Tensor,
    passage_embeddings: torch.Tensor,
    temperature: float = 0.05,
) -> torch.Tensor:

    if query_embeddings.shape != passage_embeddings.shape:
        raise ValueError(
            "Query and passage embeddings must have the same shape."
        )

    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    query_embeddings = F.normalize(query_embeddings, p=2, dim=1)
    passage_embeddings = F.normalize(passage_embeddings, p=2, dim=1)

    similarity_matrix = torch.matmul(
        query_embeddings,
        passage_embeddings.T,
    )

    logits = similarity_matrix / temperature

    labels = torch.arange(
        query_embeddings.size(0),
        device=query_embeddings.device,
    )

    loss = F.cross_entropy(logits, labels)

    return loss