from pathlib import Path

import pandas as pd
import torch

from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[3]

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
EVALUATION_PATH = PROJECT_ROOT / "data" / "evaluation" / "evaluation.csv"


def load_evaluation_data():
    train_df = pd.read_csv(TRAIN_PATH)
    eval_df = pd.read_csv(EVALUATION_PATH)

    return train_df, eval_df


MODEL_NAME = "intfloat/multilingual-e5-base"


def load_model():
    model = SentenceTransformer(MODEL_NAME)
    return model

def encode_sample(model):
    text = "Հայաստանում ինչ տեսարժան վայրեր կան"

    embedding = model.encode(
        "query: " + text,
        convert_to_tensor=True,
        normalize_embeddings=True
    
)


def encode_texts(model, texts, prefix, batch_size=32):
    inputs = [prefix + text for text in texts]

    embeddings = model.encode(
        inputs,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    return embeddings
    print("\nEmbedding shape:", embedding.shape)
    print("First 5 values:", embedding[:5])




def retrieve_top_k(query_embeddings, passage_embeddings, k=5):
    similarity_scores = query_embeddings @ passage_embeddings.T

    top_k_scores, top_k_indices = torch.topk(
        similarity_scores,
        k=k,
        dim=1
    )

    return top_k_scores, top_k_indices
if __name__ == "__main__":
    train_df, eval_df = load_evaluation_data()

    print("Train shape:", train_df.shape)
    print("Evaluation shape:", eval_df.shape)

    print("\nTrain columns:", train_df.columns.tolist())
    print("Evaluation columns:", eval_df.columns.tolist())

    print("\nMissing values:")
    print("Train:", train_df.isnull().sum().sum())
    print("Evaluation:", eval_df.isnull().sum().sum())  


    print("\nLoading baseline model...")

    model = load_model()

    print("Model loaded successfully!")
    print("Model:", MODEL_NAME)
    print("Device:", model.device)  


    encode_sample(model)


    sample_passages = eval_df["positive"].head(3).tolist()

    passage_embeddings = encode_texts(
        model,
        sample_passages,
        prefix="passage: "
    )

    print("\nPassage embeddings shape:", passage_embeddings.shape)





    sample_arm_queries = eval_df["query_arm"].head(3).tolist()
    sample_translit_queries = eval_df["query_translit"].head(3).tolist()

    arm_embeddings = encode_texts(
        model,
        sample_arm_queries,
        prefix="query: "
    )

    translit_embeddings = encode_texts(
        model,
        sample_translit_queries,
        prefix="query: "
    )

    print("\nArmenian query embeddings:", arm_embeddings.shape)
    print("Transliteration query embeddings:", translit_embeddings.shape)

    scores, indices = retrieve_top_k(
        arm_embeddings,
        passage_embeddings,
        k=3
    )

    print("\nTop-3 indices:")
    print(indices)

    print("\nTop-3 similarity scores:")
    print(scores)
    print("\nEncoding all passages...")

    passage_embeddings = encode_texts(
        model,
        eval_df["positive"].tolist(),
        prefix="passage: ",
        batch_size=32
    )

    print("Passages:", passage_embeddings.shape)

    print("\nEncoding Armenian queries...")

    arm_query_embeddings = encode_texts(
        model,
        eval_df["query_arm"].tolist(),
        prefix="query: ",
        batch_size=32
    )

    print("Armenian queries:", arm_query_embeddings.shape)

    print("\nEncoding transliteration queries...")

    translit_query_embeddings = encode_texts(
        model,
        eval_df["query_translit"].tolist(),
        prefix="query: ",
        batch_size=32
    )

    print("Transliteration queries:", translit_query_embeddings.shape)