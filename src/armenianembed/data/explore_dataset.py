from datasets import load_dataset

print("Loading Armenian dataset...")

dataset = load_dataset(
    "Metric-AI/reddit_10K_hye",
    split="train"
)

print("\nDataset loaded successfully!")
print("Number of examples:", len(dataset))
print("Columns:", dataset.column_names)

print("\nFirst example:")
print(dataset[0])