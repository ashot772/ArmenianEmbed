
import modal

app = modal.App("armenian-embed-training")

# --------------------------------------------------
# 1. Environment
# --------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "sentence-transformers==6.3.0",
        "transformers==5.24.0",
        "pandas",
        "numpy",
    )
    .add_local_dir(
        "src",
        remote_path="/root/src",
    )
)

# --------------------------------------------------
# 2. Modal Volumes
# --------------------------------------------------

cache_volume = modal.Volume.from_name(
    "armenian-embed-cache",
    create_if_missing=True,
)

data_volume = modal.Volume.from_name(
    "armenian-embed-data",
)

training_volume = modal.Volume.from_name(
    "armenian-embed-training",
)

# --------------------------------------------------
# 3. Configuration
# --------------------------------------------------

TRAIN_PATH = "/data/train.csv"
OUTPUT_DIR = "/outputs/armenian-embed"


# --------------------------------------------------
# 4. Checking training enviroment
# --------------------------------------------------



@app.function(
    image=image,
    timeout=600,
    volumes={
        "/data": data_volume,
    },
)
def check_training_environment():
    import sys
    import torch
    import pandas as pd
    import sentence_transformers
    import transformers

    sys.path.insert(0, "/root/src")

    from armenianembed.training.train import (
        TrainingConfig,
        load_training_data,
    )

    print("Torch:", torch.__version__)
    print("Sentence Transformers:", sentence_transformers.__version__)
    print("Transformers:", transformers.__version__)

    df = load_training_data("/data/train.csv")

    print("Dataset:", df.shape)
    print("Training config:", TrainingConfig())

    return {
        "imports": "OK",
        "dataset_rows": len(df),
        "dataset_columns": list(df.columns),
    }


# --------------------------------------------------
# 5. Training
# --------------------------------------------------


@app.function(
    image=image,
    gpu="T4",
    timeout=21600,
    volumes={
        "/root/.cache/huggingface": cache_volume,
        "/data": data_volume,
        "/outputs": training_volume,
    },
)

def train():
    import sys
    import torch

    sys.path.insert(0, "/root/src")

    from armenianembed.training.train import (
        TrainingConfig,
        train_model,
    )

    print("=" * 50)
    print("ARMENIAN EMBED TRAINING")
    print("=" * 50)

    # GPU information
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available!")

    print("GPU:", torch.cuda.get_device_name(0))

    # Training configuration
    config = TrainingConfig(
        model_name="intfloat/multilingual-e5-base",
        batch_size=32,
        epochs=3,
        learning_rate=2e-5,
        temperature=0.05,
        max_seq_length=256,
        warmup_ratio=0.1,
    )

    print("\nTraining configuration:")
    print(config)

    # Check dataset
    import os

    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}"
        )

    print("\nDataset found:", TRAIN_PATH)

    # Start training
    model = train_model(
        config=config,
        train_path=TRAIN_PATH,
        output_dir=OUTPUT_DIR,
    )

    # Save Volume changes
    training_volume.commit()

    print("\n" + "=" * 50)
    print("TRAINING COMPLETED")
    print("=" * 50)

    print("Model device:", model.device)
    print("Saved to:", OUTPUT_DIR)

    return {
        "status": "completed",
        "gpu": torch.cuda.get_device_name(0),
        "output_dir": OUTPUT_DIR,
        "epochs": config.epochs,
    }


# --------------------------------------------------
# 5. Main Entry Point
# --------------------------------------------------

@app.local_entrypoint()
def main():
    result = train.remote()
    print("\nFinal result:")
    print(result)
