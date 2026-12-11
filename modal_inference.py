import modal

app = modal.App("armenian-embed-inference")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
    "torch",
    "sentence-transformers==6.3.0",
    "transformers==5.24.0",
    "fastapi[standard]",
)
)

training_volume = modal.Volume.from_name(
    "armenian-embed-training",
)

MODEL_PATH = "/outputs/armenian-embed/final"


_model = None


@app.function(
    image=image,
    gpu="T4",
    timeout=600,
    volumes={
        "/outputs": training_volume,
        "/root/.cache/huggingface": modal.Volume.from_name(
            "armenian-embed-cache"
        ),
    },
)
@modal.fastapi_endpoint(method="POST", docs=True)
def embed(data: dict):
    global _model

    mode = data.get("mode", "query").strip().lower()

    if mode not in {"query", "passage"}:
        return {"error": "Mode must be 'query' or 'passage'"}

    texts = data.get("texts")

    # Backward compatibility: single-text requests
    if texts is None:
        text = data.get("text", "").strip()
        if not text:
            return {"error": "Text is required"}
        texts = [text]
        single = True
    else:
        single = False

        if not isinstance(texts, list) or not texts:
            return {"error": "Texts must be a non-empty list"}

        if not all(isinstance(t, str) and t.strip() for t in texts):
            return {"error": "Every text must be a non-empty string"}

    if len(texts) > 64:
        return {"error": "Maximum 64 texts per request"}

    from sentence_transformers import SentenceTransformer

    if _model is None:
        print("Loading ArmenianEmbed model...")
        _model = SentenceTransformer(MODEL_PATH)
        print("Model loaded:", MODEL_PATH)

    prefixed_texts = [
        f"{mode}: {text.strip()}"
        for text in texts
    ]

    embeddings = _model.encode(
        prefixed_texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    if single:
        return {
            "embedding": embeddings[0].tolist(),
            "dimension": len(embeddings[0]),
            "mode": mode,
        }

    return {
        "embeddings": embeddings.tolist(),
        "count": len(embeddings),
        "dimension": embeddings.shape[1],
        "mode": mode,
    }