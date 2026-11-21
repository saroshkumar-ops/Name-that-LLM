import os
import pandas as pd
import numpy as np

def run_eda(data_dir="data"):
    print("=" * 70)
    print("STEP 3: EXPLORATORY DATA ANALYSIS & DATASET PROFILING")
    print("=" * 70)

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    sub_path = os.path.join(data_dir, "sample_submission.parquet")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    sub_df = pd.read_parquet(sub_path)

    print(f"\n[1] DATASET DIMENSIONS:")
    print(f"  - Train shape              : {train_df.shape[0]:,} rows × {train_df.shape[1]} columns")
    print(f"  - Test shape (public sample): {test_df.shape[0]:,} rows × {test_df.shape[1]} columns")
    print(f"  - Sample submission shape  : {sub_df.shape[0]:,} rows × {sub_df.shape[1]} columns")

    print(f"\n[2] COLUMN NAMES & DATA TYPES:")
    print("  Train columns:", train_df.dtypes.to_dict())
    print("  Test columns :", test_df.dtypes.to_dict())

    print(f"\n[3] MISSING VALUES CHECK:")
    print("  Train missing:", train_df.isnull().sum().to_dict())
    print("  Test missing :", test_df.isnull().sum().to_dict())

    print(f"\n[4] PROMPT PROFILING:")
    n_unique_prompts = train_df["prompt_id"].nunique()
    print(f"  - Unique prompts in train: {n_unique_prompts}")
    samples_per_prompt = train_df["prompt_id"].value_counts()
    print(f"  - Samples per prompt: min={samples_per_prompt.min()}, max={samples_per_prompt.max()}, mean={samples_per_prompt.mean():.2f}")

    print(f"\n[5] TARGET CLASS DISTRIBUTION (`model`):")
    model_counts = train_df["model"].value_counts()
    print(f"  - Number of unique target models: {len(model_counts)}")
    for model, count in model_counts.items():
        pct = (count / len(train_df)) * 100
        print(f"    • {model:<25}: {count:4d} samples ({pct:5.2f}%)")

    print(f"\n[6] TEXT LENGTH STATISTICS:")
    train_df["char_length"] = train_df["text"].str.len()
    train_df["word_count"] = train_df["text"].str.split().str.len()

    print("  Character length summary:")
    print(f"    Min: {train_df['char_length'].min()}, Max: {train_df['char_length'].max()}, Median: {train_df['char_length'].median():.0f}, Mean: {train_df['char_length'].mean():.1f}")
    print("  Word count summary:")
    print(f"    Min: {train_df['word_count'].min()}, Max: {train_df['word_count'].max()}, Median: {train_df['word_count'].median():.0f}, Mean: {train_df['word_count'].mean():.1f}")

    print(f"\n[7] AVERAGE WORD COUNT PER MODEL:")
    mean_words_per_model = train_df.groupby("model")["word_count"].mean().sort_values(ascending=False)
    for model, avg_w in mean_words_per_model.items():
        print(f"    • {model:<25}: {avg_w:5.1f} words")

    print(f"\n[8] TEST SET STRUCTURE:")
    print(f"  - Note: 'prompt_id' is NOT present in test.csv. Test samples are isolated (only 'id' and 'text').")
    print(f"  - This proves each test text must be classified independently without knowing prompt groupings.")

    print("\n" + "=" * 70)
    print("EDA COMPLETE!")
    print("=" * 70)

if __name__ == "__main__":
    run_eda()
