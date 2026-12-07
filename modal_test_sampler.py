import modal

app = modal.App("armenian-embed-sampler-test")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pandas", "torch")
    .add_local_python_source("armenianembed")
)

data_volume = modal.Volume.from_name("armenian-embed-data")


@app.function(
    image=image,
    volumes={"/data": data_volume},
)
def test_sampler():
    import pandas as pd

    from armenianembed.training.sampler import (
        UniquePassageBatchSampler,
    )

    df = pd.read_csv("/data/training_pairs.csv")

    sampler = UniquePassageBatchSampler(
        passage_ids=df["passage_id"].tolist(),
        query_types=df["query_type"].tolist(),
        batch_size=32,
    )

    batches = list(sampler)

    print("Total examples:", len(df))
    print("Total batches:", len(batches))

    errors = 0

    for batch in batches:
        batch_ids = df.iloc[batch]["passage_id"]

        if batch_ids.duplicated().any():
            errors += 1

    print("Batches with duplicate passage IDs:", errors)

    print("Armenian examples:", (df["query_type"] == "armenian").sum())
    print("Transliteration examples:", (df["query_type"] == "transliteration").sum())

    assert errors == 0, "Duplicate passage IDs found!"

    print("\nSampler test passed!")


@app.local_entrypoint()
def main():
    test_sampler.remote()