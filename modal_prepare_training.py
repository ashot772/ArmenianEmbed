import modal

app = modal.App("armenian-embed-data-preparation")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pandas")
    .add_local_python_source("armenianembed")
)

data_volume = modal.Volume.from_name("armenian-embed-data")

@app.function(
    image=image,
    volumes={"/data": data_volume},
)
def prepare_data():
    import pandas as pd

    from armenianembed.data.prepare_training import (
        prepare_training_pairs,
        inspect_training_pairs,
    )

    train_df = pd.read_csv("/data/train.csv")

    training_pairs = prepare_training_pairs(train_df)

    inspect_training_pairs(training_pairs)

    training_pairs.to_csv(
        "/data/training_pairs.csv",
        index=False,
    )

    data_volume.commit()

    print("\nTraining data saved successfully!")



@app.local_entrypoint()
def main():
    prepare_data.remote()