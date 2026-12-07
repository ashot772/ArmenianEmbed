
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from sentence_transformers import SentenceTransformer

from armenianembed.training.loss import (
    multiple_negatives_ranking_loss,
)
from armenianembed.training.sampler import (
    UniquePassageBatchSampler,
)


@dataclass
class TrainingConfig:
    model_name: str = "intfloat/multilingual-e5-base"
    batch_size: int = 32
    epochs: int = 3
    learning_rate: float = 2e-5
    temperature: float = 0.05
    max_seq_length: int = 256
    warmup_ratio: float = 0.1


def load_training_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    required_columns = {
        "query_arm",
        "query_translit",
        "positive",
    }

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("Training dataset is empty.")

    if df[list(required_columns)].isnull().any().any():
        raise ValueError("Training dataset contains missing values.")

    if df["positive"].duplicated().any():
        raise ValueError("Duplicate positive passages found.")

    print(f"Loaded {len(df)} training pairs.")
    return df


def load_model(config: TrainingConfig, device: str):
    model = SentenceTransformer(
        config.model_name,
        device=device,
    )
    model.max_seq_length = config.max_seq_length
    return model


class ArmenianRetrievalDataset(torch.utils.data.Dataset):
    def __init__(self, dataframe: pd.DataFrame):
        self.data = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        return {
            "query_arm": row["query_arm"],
            "query_translit": row["query_translit"],
            "positive": row["positive"],
        }


def collate_fn(batch, query_type: str):
    if query_type == "arm":
        queries = [item["query_arm"] for item in batch]
    elif query_type == "translit":
        queries = [item["query_translit"] for item in batch]
    else:
        raise ValueError(f"Unknown query_type: {query_type}")

    passages = [item["positive"] for item in batch]
    return queries, passages


def create_dataloader(
    dataset: ArmenianRetrievalDataset,
    query_type: str,
    config: TrainingConfig,
):
    if query_type not in {"arm", "translit"}:
        raise ValueError(f"Unknown query_type: {query_type}")

    sampler = UniquePassageBatchSampler(
        passage_ids=dataset.data.index.tolist(),
        query_types=[query_type] * len(dataset),
        batch_size=config.batch_size,
    )

    def batch_collate(batch):
        return collate_fn(batch, query_type)

    dataloader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=batch_collate,
    )

    return dataloader, sampler


def move_features_to_device(features, device):
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in features.items()
    }


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    device,
    config: TrainingConfig,
):
    model.train()
    total_loss = 0.0

    for step, (queries, passages) in enumerate(dataloader):
        query_features = model.preprocess(
            [f"query: {query}" for query in queries]
        )

        passage_features = model.preprocess(
            [f"passage: {passage}" for passage in passages]
        )

        query_features = move_features_to_device(
            query_features, device
        )
        passage_features = move_features_to_device(
            passage_features, device
        )

        query_embeddings = model(query_features)["sentence_embedding"]
        passage_embeddings = model(passage_features)["sentence_embedding"]

        loss = multiple_negatives_ranking_loss(
            query_embeddings,
            passage_embeddings,
            temperature=config.temperature,
        )

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        if (step + 1) % 20 == 0:
            print(
                f"Step {step + 1}/{len(dataloader)} "
                f"Loss: {loss.item():.4f}"
            )

    return total_loss / len(dataloader)


def create_optimizer_scheduler(
    model,
    train_dataloader_arm,
    train_dataloader_translit,
    config: TrainingConfig,
):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
    )

    total_steps = (
        len(train_dataloader_arm)
        + len(train_dataloader_translit)
    ) * config.epochs

    warmup_steps = int(total_steps * config.warmup_ratio)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    return optimizer, scheduler


def train_model(
    config: TrainingConfig,
    train_path: str,
    output_dir: str = "outputs/armenian-embed",
):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training device: {device}")

    # Load data
    df = load_training_data(train_path)
    dataset = ArmenianRetrievalDataset(df)

    # Create separate dataloaders
    train_dataloader_arm, sampler_arm = create_dataloader(
        dataset, "arm", config
    )
    train_dataloader_translit, sampler_translit = create_dataloader(
        dataset, "translit", config
    )

    # Load model
    model = load_model(config, device)

    # Optimizer and scheduler
    optimizer, scheduler = create_optimizer_scheduler(
        model,
        train_dataloader_arm,
        train_dataloader_translit,
        config,
    )

    # Training
    for epoch in range(config.epochs):
        print(f"\nEpoch {epoch + 1}/{config.epochs}")

        sampler_arm.set_epoch(epoch)
        sampler_translit.set_epoch(epoch)

        arm_loss = train_one_epoch(
            model,
            train_dataloader_arm,
            optimizer,
            scheduler,
            device,
            config,
        )

        translit_loss = train_one_epoch(
            model,
            train_dataloader_translit,
            optimizer,
            scheduler,
            device,
            config,
        )

        print(f"Armenian Loss: {arm_loss:.4f}")
        print(f"Transliteration Loss: {translit_loss:.4f}")

        # Save checkpoint after each epoch
        checkpoint_path = Path(output_dir) / f"epoch-{epoch + 1}"
        model.save(str(checkpoint_path))

        print(f"Checkpoint saved: {checkpoint_path}")

    # Save final model
    final_path = Path(output_dir) / "final"
    model.save(str(final_path))

    print(f"\nTraining completed. Model saved to {final_path}")

    return model


if __name__ == "__main__":
    config = TrainingConfig()

    train_model(
        config=config,
        train_path="data/processed/train.csv",
        output_dir="outputs/armenian-embed",
    )
