import torch
import torch.nn.functional as F

torch.manual_seed(42)

query_embeddings = torch.randn(3, 4)
passage_embeddings = torch.randn(3, 4)

print(query_embeddings.shape)
print(passage_embeddings.shape)


similarity_matrix = query_embeddings @ passage_embeddings.T

print(similarity_matrix)
print(similarity_matrix.shape)

query_embeddings = F.normalize(query_embeddings, p=2, dim=1)
passage_embeddings = F.normalize(passage_embeddings, p=2, dim=1)

similarity_matrix = query_embeddings @ passage_embeddings.T

temperature = 0.05
logits = similarity_matrix / temperature

print(logits)

labels = torch.arange(3)

loss = F.cross_entropy(logits, labels)

print("Loss:", loss.item())