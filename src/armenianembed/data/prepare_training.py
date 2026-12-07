import pandas as pd


def validate_training_data(df: pd.DataFrame) -> None:
    required_columns = {
        "query_arm",
        "query_translit",
        "positive",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Training dataset is empty.")

    if df[list(required_columns)].isnull().any().any():
        raise ValueError("Training dataset contains missing values.")

    print(f"Training examples: {len(df)}")
    print("Columns:", list(df.columns))
    print("Validation passed!")

def prepare_training_pairs(df: pd.DataFrame) -> pd.DataFrame:
    validate_training_data(df)

    arm_pairs = pd.DataFrame({
        "query": "query: " + df["query_arm"],
        "positive": "passage: " + df["positive"],
        "passage_id": range(len(df)),
        "query_type": "armenian",
    })

    translit_pairs = pd.DataFrame({
        "query": "query: " + df["query_translit"],
        "positive": "passage: " + df["positive"],
        "passage_id": range(len(df)),
        "query_type": "transliteration",
    })

    training_pairs = pd.concat(
        [arm_pairs, translit_pairs],
        ignore_index=True,
    )

    return training_pairs

def inspect_training_pairs(training_pairs: pd.DataFrame) -> None:
    print("Total training pairs:", len(training_pairs))

    print("\nQuery types:")
    print(training_pairs["query_type"].value_counts())

    print("\nUnique passages:", training_pairs["passage_id"].nunique())

    print("\nDuplicate passage IDs:", training_pairs["passage_id"].duplicated().sum())

    print("\nSample:")
    print(training_pairs.head(5).to_string(index=False))    