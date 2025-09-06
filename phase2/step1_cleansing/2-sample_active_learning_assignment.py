"""
Sampling script for active learning workflow:
- Randomly sample 50 records for initial human labeling (stratified if possible).
- Use these as few-shot for LLM to label 500 more records.
- Mark the rest for XGBoost/active learning.
- Output a CSV with columns: record_id, prompt, completion, assignment_source (human/llm/xgboost), few_shot (True/False)
"""

import pandas as pd

# Path to your main dataset (adjust as needed)
DATA_PATH = "data/processed/sentences.csv"  # or your main data file
OUTPUT_PATH = "data/processed/active_learning_assignment.csv"

# Parameters
N_HUMAN = 50
N_LLM = 500

# Load data
# Assumes a unique 'record_id' column, or else uses index
try:
    df = pd.read_csv(DATA_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load data: {e}")
if "record_id" not in df.columns:
    df["record_id"] = df.index

# Stratified sampling if possible (e.g., by 'label' or 'class' column)
stratify_col = None
for col in ["label", "class", "category"]:
    if col in df.columns:
        stratify_col = col
        break

if stratify_col:
    # Sample as evenly as possible across classes
    human_sample = (
        df.groupby(stratify_col, group_keys=False)
        .apply(
            lambda x: x.sample(
                max(1, int(N_HUMAN / df[stratify_col].nunique())), random_state=42
            )
        )
        .sample(N_HUMAN, random_state=42)
    )
else:
    human_sample = df.sample(N_HUMAN, random_state=42)

# Mark human-labeled
df["assignment_source"] = "xgboost"
df["few_shot"] = False
df.loc[human_sample.index, "assignment_source"] = "human"
df.loc[human_sample.index, "few_shot"] = True

# Exclude human-labeled for LLM sampling
remaining = df[df["assignment_source"] != "human"]
llm_sample = remaining.sample(N_LLM, random_state=43)
df.loc[llm_sample.index, "assignment_source"] = "llm"


# Save assignment file (minimal columns)
cols = ["record_id"]
if "prompt" in df.columns:
    cols.append("prompt")
if "completion" in df.columns:
    cols.append("completion")
cols += ["assignment_source", "few_shot"]
df[cols].to_csv(OUTPUT_PATH, index=False)
print(f"Assignment file saved to {OUTPUT_PATH}")

# --- Write assignments into sentences.csv as new columns ---
try:
    sentences_path = DATA_PATH
    sentences_df = pd.read_csv(sentences_path)
    if "record_id" not in sentences_df.columns:
        sentences_df["record_id"] = sentences_df.index
    # Create mapping from record_id to assignment_source and few_shot
    assign_map = df.set_index("record_id")[["assignment_source", "few_shot"]]
    # Assign or update columns in sentences_df
    sentences_df["assignment_source"] = sentences_df["record_id"].map(
        assign_map["assignment_source"]
    )
    sentences_df["few_shot"] = sentences_df["record_id"].map(assign_map["few_shot"])
    sentences_df.to_csv(sentences_path, index=False)
    print(f"Assignment columns written to {sentences_path}")
except Exception as e:
    print(f"[ERROR] Failed to write assignments into sentences.csv: {e}")

# Print summary counts for each assignment_source
print("\nAssignment summary:")
print(df["assignment_source"].value_counts())
