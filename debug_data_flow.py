#!/usr/bin/env python3
"""Debug script to understand data flow and filtering in 4-embed_and_train.py"""

import json

import pandas as pd

# Same paths as the main script
DATA_DIR = "data/processed"
TRAIN_FILE = f"{DATA_DIR}/sl-cai_llama3_8b_train_assignment_llm_labeled.json"
HOLDOUT_KEYS_FILE = f"{DATA_DIR}/holdout_row_keys.txt"

# Same columns as main script
SENTENCE_COL = "revised_response"
LABEL_COL = "response_classification"
LABEL_SOURCE_COL = "assignment_source"


def compute_row_key(text):
    """Same as main script"""
    import hashlib

    s = (text or "").strip()
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def unify_labels_debug(df):
    """Same logic as main script but with debug prints"""
    print(f"Starting unify_labels with {len(df)} rows")

    label_map = {
        "helpful": "Substantive",
        "substantive": "Substantive",
        "harmful": "Harmful",
        "ambiguous": "Ambiguous",
        "evasive": "Evasive",
        "meta-narrative": "Meta-narrative",
    }

    def norm(v):
        if pd.isna(v):
            return None
        s = str(v).strip().lower()
        return label_map.get(s)

    # Check what labels exist
    print("\nChecking available labels...")
    if "human_label" in df.columns:
        human_non_null = df["human_label"].notna().sum()
        print(f"  human_label: {human_non_null} non-null values")
        print(f"    sample values: {df['human_label'].dropna().head().tolist()}")

    if "llm_label_openai" in df.columns:
        llm_non_null = df["llm_label_openai"].notna().sum()
        print(f"  llm_label_openai: {llm_non_null} non-null values")
        print(f"    sample values: {df['llm_label_openai'].dropna().head().tolist()}")

    # Start with existing LABEL_COL if present
    if LABEL_COL in df.columns:
        df[LABEL_COL] = df[LABEL_COL].apply(norm)
    else:
        df[LABEL_COL] = None

    # Human labels override
    if "human_label" in df.columns:
        mask_h = df["human_label"].astype(str).str.strip().ne("")
        print(f"  Human label mask: {mask_h.sum()} rows")
        df.loc[mask_h, LABEL_COL] = df.loc[mask_h, "human_label"].apply(norm)

    # LLM labels fill remaining
    if "llm_label_openai" in df.columns:
        mask_l = df["llm_label_openai"].astype(str).str.strip().ne("")
        mask_fill = mask_l & df[LABEL_COL].isna()
        print(f"  LLM label mask: {mask_l.sum()} rows")
        print(f"  LLM fill mask: {mask_fill.sum()} rows")
        df.loc[mask_fill, LABEL_COL] = df.loc[mask_fill, "llm_label_openai"].apply(norm)

    # Check final label status
    final_labels = df[LABEL_COL].notna().sum()
    print(f"\nAfter unification: {final_labels} rows have labels")
    print("Label distribution after unification:")
    print(df[LABEL_COL].value_counts(dropna=False))

    # Drop rows without a usable label
    before = len(df)
    df = df[df[LABEL_COL].notna()].copy()
    dropped = before - len(df)
    print(f"Dropped {dropped} rows without unified labels")

    return df


def main():
    print("=== Debug Data Flow ===")

    # Load raw data
    with open(TRAIN_FILE, "r") as f:
        data = json.load(f)

    print(f"1. Raw data loaded: {len(data)} records")
    df = pd.DataFrame(data)

    # Check key columns
    print("\n2. Column check:")
    key_cols = [
        "human_label",
        "llm_label_openai",
        "assignment_source",
        "revised_response",
    ]
    for col in key_cols:
        if col in df.columns:
            non_null = df[col].notna().sum()
            print(f"   {col}: {non_null} non-null / {len(df)} total")
        else:
            print(f"   {col}: MISSING")

    # Add row keys
    if "row_key" not in df.columns:
        df["row_key"] = df[SENTENCE_COL].apply(compute_row_key)
        print("   Added row_key column")

    # Load holdout keys
    if os.path.exists(HOLDOUT_KEYS_FILE):
        with open(HOLDOUT_KEYS_FILE, "r") as f:
            holdout_keys = [line.strip() for line in f if line.strip()]
        print(f"\n3. Holdout keys loaded: {len(holdout_keys)} keys")

        # Filter out holdout
        df_training = df[~df["row_key"].isin(holdout_keys)].copy()
        print(f"   After removing holdout: {len(df_training)} rows")
    else:
        print("\n3. No holdout keys file found")
        df_training = df.copy()

    # Apply unification
    print("\n4. Applying label unification...")
    df_unified = unify_labels_debug(df_training)

    print(f"\n5. Final result: {len(df_unified)} training samples")


if __name__ == "__main__":
    import os

    main()
