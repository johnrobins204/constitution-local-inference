"""
Sampling script for active learning workflow:
- Randomly sample 50 records for initial human labeling (stratified if possible).
- Use these as few-shot for LLM to label 500 more records.
- Mark the rest for XGBoost/active learning.
- Output a CSV with columns: record_id, prompt, completion, assignment_source (human/llm/xgboost), few_shot (True/False)
"""

import json
import re

import pandas as pd

# Path to your main dataset (now using JSONL from local inference)
DATA_PATH = "data/processed/sl-cai_llama3_8b_train.jsonl"


# Consistent output naming: sl-cai_llama3_8b_assignment.jsonl
def assignment_jsonl_name(master_path):
    base = re.sub(r"\.jsonl$", "", master_path.split("/")[-1])
    return f"data/processed/{base}_assignment.jsonl"


OUTPUT_PATH = assignment_jsonl_name(DATA_PATH)

# For JSON array output, use .json extension
OUTPUT_PATH_JSON = OUTPUT_PATH.replace(".jsonl", ".json")

# Parameters
N_HUMAN = 50
N_LLM = 500


# Load JSONL data and extract relevant fields

records = []
try:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
except Exception as e:
    raise RuntimeError(f"Failed to load data: {e}")

# Flatten and extract all six conversation fields
rows = []
for i, rec in enumerate(records):
    data = rec.get("data", {})
    # Use 'id' from the original record if present, else fallback to index
    orig_id = rec.get("id", i)
    row = {
        "orig_id": orig_id,
        "record_id": i,
        "prompt": data.get("prompt", ""),
        "initial_response": data.get("initial_response", ""),
        "critique_prompt": data.get("critique_prompt", ""),
        "critique": data.get("critique", ""),
        "revision_prompt": data.get("revision_prompt", ""),
        "revised_response": data.get("revised_response", ""),
    }
    rows.append(row)
df = pd.DataFrame(rows)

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


# Save as JSON array (all conversation fields + assignment columns)
cols = [
    "orig_id",
    "record_id",
    "prompt",
    "initial_response",
    "critique_prompt",
    "critique",
    "revision_prompt",
    "revised_response",
    "assignment_source",
    "few_shot",
]
records_out = df[cols].to_dict(orient="records")
with open(OUTPUT_PATH_JSON, "w", encoding="utf-8") as f:
    json.dump(records_out, f, ensure_ascii=False, indent=2)
print(f"Assignment file saved to {OUTPUT_PATH_JSON}")

# Print summary counts for each assignment_source
print("\nAssignment summary:")
print(df["assignment_source"].value_counts())
