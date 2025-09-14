import argparse
import hashlib
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

try:
    from .json_io import read_records, write_jsonl
except ImportError:
    from json_io import read_records


# Helper: find the most recent model in the registry directory
def find_latest_model_path():
    """Return the most recent model file in the registry directory."""
    if not MODEL_REGISTRY.exists():
        return None
    model_files = list(MODEL_REGISTRY.glob("*.pkl"))
    if not model_files:
        return None
    return max(model_files, key=lambda p: p.stat().st_mtime)


# --- MISSING HELPERS (STUBS, REPLACE WITH REAL IMPLEMENTATIONS AS NEEDED) ---
def load_model_and_encoder(model_path):
    """Load model and label encoder from disk."""
    model = joblib.load(model_path)
    # Try to load label encoder from adjacent file with correct naming pattern
    encoder_path = Path(str(model_path) + ".label_encoder.pkl")
    if encoder_path.exists():
        label_encoder = joblib.load(encoder_path)
    else:
        # Fallback: try to get from model object
        label_encoder = getattr(model, "label_encoder", None)
        if label_encoder is None:
            raise RuntimeError(f"Label encoder not found! Expected at {encoder_path}")
    return model, label_encoder


def compute_row_key(text):
    """Compute a unique row key for a text string."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def prioritize_rare_classes(probabilities, label_encoder):
    """Stub: Compute uncertainty scores (entropy-based by default)."""
    # probabilities: (n_samples, n_classes)
    # Return entropy for each row
    p = np.clip(probabilities, 1e-8, 1.0)
    entropy = -np.sum(p * np.log(p), axis=1)
    return entropy


def diversity_sampling(embeddings, uncertainty_scores, n_select, diversity_weight=0.3):
    """Stub: Select a diverse subset from candidates using uncertainty and diversity."""
    # Simple greedy farthest-point sampling (not optimal, but works for demo)
    selected = []
    if len(embeddings) == 0:
        return np.array([], dtype=int)
    # Start with most uncertain
    idx = np.argmax(uncertainty_scores)
    selected.append(idx)
    while len(selected) < n_select and len(selected) < len(embeddings):
        dists = np.min(
            np.linalg.norm(embeddings - embeddings[selected][:, None], axis=2), axis=0
        )
        # Combine with uncertainty
        score = diversity_weight * dists + (1 - diversity_weight) * uncertainty_scores
        # Mask already selected
        for s in selected:
            score[s] = -np.inf
        next_idx = np.argmax(score)
        selected.append(next_idx)
    return np.array(selected)


#!/usr/bin/env python3
"""
Active Learning Pipeline for Constitutional AI Response Classification

This script implements the complete active learning cycle:
1. Load trained model and score unlabeled data
2. Calculate uncertainty scores
3. Apply diversity sampling
4. Select examples for human labeling
5. Update dataset and retrain

Usage:
    python phase1/active_learning_cycle.py --model_path models/registry/latest.pkl
"""


# --- JSONL pipeline constants and helpers ---
ROW_KEY_COL = "row_key"
LABEL_COL = "response_classification"
LABEL_SOURCE_COL = "assignment_source"


# Utility: normalize_labels_and_sources (from earlier in this file)
def normalize_labels_and_sources(df: pd.DataFrame) -> pd.DataFrame:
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

    if LABEL_COL not in df.columns:
        df[LABEL_COL] = None
    else:
        df[LABEL_COL] = df[LABEL_COL].apply(norm)
    if "human_label" in df.columns:
        mask_h = df["human_label"].astype(str).str.strip().ne("")
        df.loc[mask_h, LABEL_COL] = df.loc[mask_h, "human_label"].apply(norm)
    if "llm_label_openai" in df.columns:
        mask_l = df["llm_label_openai"].astype(str).str.strip().ne("")
        mask_fill = mask_l & df[LABEL_COL].isna()
        df.loc[mask_fill, LABEL_COL] = df.loc[mask_fill, "llm_label_openai"].apply(norm)
    df[LABEL_COL] = df[LABEL_COL].fillna("unlabeled")
    if LABEL_SOURCE_COL not in df.columns:
        df[LABEL_SOURCE_COL] = None
    df[LABEL_SOURCE_COL] = df[LABEL_SOURCE_COL].astype(str).str.strip().str.lower()
    df.loc[df[LABEL_SOURCE_COL].isin(["", "none", "nan"]), LABEL_SOURCE_COL] = None
    if "human_label" in df.columns:
        mask_h = df["human_label"].astype(str).str.strip().ne("")
        df.loc[mask_h, LABEL_SOURCE_COL] = "human"
    if "llm_label_openai" in df.columns:
        mask_l_any = df["llm_label_openai"].astype(str).str.strip().ne("")
        df.loc[mask_l_any & df[LABEL_SOURCE_COL].isna(), LABEL_SOURCE_COL] = "llm"
    df.loc[df[LABEL_SOURCE_COL].isna(), LABEL_SOURCE_COL] = "xgboost"
    return df


# Utility: get_holdout_keys (from earlier in this file)
def _resolve_holdout_keys_file() -> Path:
    if callable(get_holdout_keys_file):
        try:
            p = get_holdout_keys_file(str(HOLDOUT_KEYS_FILE))
            if p:
                return Path(p)
        except Exception:
            pass
    return HOLDOUT_KEYS_FILE

    def find_latest_model_path():
        """Return the most recent model file in the registry directory."""
        if not MODEL_REGISTRY.exists():
            return None
        model_files = list(MODEL_REGISTRY.glob("*.pkl"))
        if not model_files:
            return None
        return max(model_files, key=lambda p: p.stat().st_mtime)


def get_holdout_keys() -> list:
    p = _resolve_holdout_keys_file()
    if p.exists():
        return [line.strip() for line in p.read_text().splitlines() if line.strip()]
    return []


# Local registry utils import (works when running as a script)
_THIS_DIR = os.path.dirname(__file__)
if _THIS_DIR not in sys.path:
    sys.path.append(_THIS_DIR)
try:
    from registry_utils import (
        get_holdout_keys_file,
        get_latest_labeled_dataset,
        get_latest_model,
        set_latest_selection_file,
    )
except Exception:
    # Registry is optional; script will fall back to defaults
    get_latest_model = None
    get_latest_labeled_dataset = None
    get_holdout_keys_file = None
    set_latest_selection_file = None


# Configuration
DATA_DIR = "data/processed"
EMB_DIR = "data/embeddings"
MODEL_DIR = "models"
MODEL_REGISTRY = Path(MODEL_DIR) / "registry"
HOLDOUT_KEYS_FILE = Path(DATA_DIR) / "holdout_row_keys.txt"

# Consistent file naming (match sampler/LLM labeler)
MASTER_FILE = f"{DATA_DIR}/sl-cai_llama3_8b_train.jsonl"
ASSIGNMENT_FILE = f"{DATA_DIR}/sl-cai_llama3_8b_train_assignment.jsonl"
LLM_LABELED_FILE = f"{DATA_DIR}/sl-cai_llama3_8b_train_assignment_llm_labeled.jsonl"

# Active learning parameters
N_UNCERTAIN_CANDIDATES = 200  # Initial uncertainty-based filtering
N_FINAL_SELECTION = 50  # Final diverse selection for human labeling
UNCERTAINTY_METHOD = "entropy"  # "entropy" or "margin"
DIVERSITY_WEIGHT = 0.3  # Balance between uncertainty and diversity

# Column configuration
SENTENCE_COL = "revised_response"


def export_for_label_studio(df_selected, output_file):
    """
    Export selected records to a clean JSON file for Label Studio import.

    Args:
        df_selected: DataFrame with selected records
        output_file: Path to output file for Label Studio
    """
    # Create clean records for Label Studio with only necessary fields
    label_studio_records = []

    for _, row in df_selected.iterrows():
        # Wrap in data object as expected by Label Studio
        record = {
            "data": {
                "row_key": str(row.get(ROW_KEY_COL, "")),
                "prompt": str(row.get("prompt", "")),
                "initial_response": str(row.get("initial_response", "")),
                "critique": str(row.get("critique", "")),
                "revised_response": str(row.get(SENTENCE_COL, "")),
                "model_prediction": str(row.get("model_prediction", "")),
                "uncertainty_score": float(row.get("uncertainty_score", 0.0)),
                "max_probability": float(row.get("max_probability", 0.0)),
                "timestamp": str(row.get("selection_timestamp", "")),
            }
        }

        # Add probability scores for each class (helpful for labelers to see model confidence)
        for col in df_selected.columns:
            if col.startswith("prob_"):
                record["data"][col] = float(row.get(col, 0.0))

        label_studio_records.append(record)

    # Write to JSON file for Label Studio import (JSON array format)
    import json

    # Keep as .json for Label Studio
    output_file_str = str(output_file)

    with open(output_file_str, "w", encoding="utf-8") as f:
        json.dump(label_studio_records, f, ensure_ascii=False, indent=2)

    print(
        f"Exported {len(label_studio_records)} records for Label Studio to: {output_file_str}"
    )
    return output_file_str


def active_learning_selection(
    model_path,
    unlabeled_data_file,
    labeled_dataset_path: Optional[Path] = None,
):
    """
    Run active learning selection pipeline (JSONL pipeline).
    Updates the source file in-place by marking selected examples for human review.
    Args:
        model_path: Path to trained model
        unlabeled_data_file: JSON file with unlabeled examples (will be updated in-place)
        labeled_dataset_path: Optional path to labeled dataset for exclusion
    """
    print("=== Active Learning Selection Pipeline (JSONL) ===")

    # 1. Load model and data
    model, label_encoder = load_model_and_encoder(model_path)

    print(f"Loading unlabeled data from {unlabeled_data_file}")
    records = read_records(unlabeled_data_file)
    if not records:
        print(f"No records found in {unlabeled_data_file}")
        return
    df = pd.DataFrame(records)
    # Ensure row keys exist
    if ROW_KEY_COL not in df.columns:
        df[ROW_KEY_COL] = df[SENTENCE_COL].apply(compute_row_key)

    # Exclude rows already present in the labeled growing set (if available)
    if labeled_dataset_path is None:
        if callable(get_latest_labeled_dataset):
            try:
                lp = get_latest_labeled_dataset(str(LLM_LABELED_FILE))
                labeled_path = Path(lp) if lp else Path(LLM_LABELED_FILE)
            except Exception:
                labeled_path = Path(LLM_LABELED_FILE)
        else:
            labeled_path = Path(LLM_LABELED_FILE)
    else:
        labeled_path = Path(labeled_dataset_path)
    if labeled_path.exists():
        try:
            labeled_records = read_records(labeled_path)
            df_labeled = pd.DataFrame(labeled_records)
            if (
                ROW_KEY_COL not in df_labeled.columns
                and SENTENCE_COL in df_labeled.columns
            ):
                df_labeled[ROW_KEY_COL] = df_labeled[SENTENCE_COL].apply(
                    compute_row_key
                )
            labeled_keys = set(
                df_labeled.get(ROW_KEY_COL, pd.Series(dtype=str)).astype(str).tolist()
            )
            before_drop = len(df)
            df = df[~df[ROW_KEY_COL].astype(str).isin(labeled_keys)].copy()
            if before_drop != len(df):
                print(f"Excluded {before_drop - len(df)} rows already in labeled set")
        except Exception as e:
            print(f"Warning: failed to exclude labeled set rows: {e}")

    # Exclude persistent holdout from AL loop
    holdout_keys = set(get_holdout_keys())
    if holdout_keys:
        before = len(df)
        df = df[~df[ROW_KEY_COL].isin(holdout_keys)].copy()
        print(f"Excluded {before - len(df)} holdout rows from selection")

    # Normalize labels/sources, then filter to unlabeled or XGBoost-labeled examples
    df = normalize_labels_and_sources(df)
    unlabeled_mask = (df[LABEL_SOURCE_COL] == "xgboost") | (
        df[LABEL_COL] == "unlabeled"
    )
    df_unlabeled = df[unlabeled_mask].copy()

    if len(df_unlabeled) == 0:
        print("No unlabeled examples found for active learning!")
        return

    print(f"Found {len(df_unlabeled)} unlabeled examples")

    # 2. Generate embeddings for unlabeled data
    sentences = df_unlabeled[SENTENCE_COL].astype(str).tolist()

    print("Generating embeddings (with cache)...")
    # Build a cache path keyed by current candidate set signature
    candidate_keys = df_unlabeled[ROW_KEY_COL].astype(str).tolist()
    if not candidate_keys:
        candidate_keys = [compute_row_key(s) for s in sentences]
    import hashlib as _hashlib

    _h = _hashlib.sha1()
    for k in candidate_keys:
        _h.update(k.encode("utf-8"))
        _h.update(b"\n")
    cand_sig = _h.hexdigest()[:12]
    emb_cache = Path(EMB_DIR) / f"al_selection_embeddings_{cand_sig}.pkl"

    if emb_cache.exists():
        embeddings = joblib.load(emb_cache)
        print(f"Loaded cached embeddings from {emb_cache}")
    else:
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = embedding_model.encode(
            sentences, show_progress_bar=True, convert_to_numpy=True
        )
        joblib.dump(embeddings, emb_cache)
        print(f"Saved embeddings to {emb_cache}")

    # 3. Score with model and calculate uncertainty
    print("Calculating prediction probabilities...")
    probabilities = model.predict_proba(embeddings)

    print("Calculating uncertainty scores...")
    uncertainty_scores = prioritize_rare_classes(probabilities, label_encoder)

    # 4. Initial uncertainty-based filtering
    print(f"Selecting top {N_UNCERTAIN_CANDIDATES} most uncertain examples...")
    uncertain_indices = np.argsort(uncertainty_scores)[-N_UNCERTAIN_CANDIDATES:]

    # 5. Diversity sampling from uncertain candidates
    print(
        f"Applying diversity sampling to select final {N_FINAL_SELECTION} examples..."
    )
    diverse_indices = diversity_sampling(
        embeddings[uncertain_indices],
        uncertainty_scores[uncertain_indices],
        N_FINAL_SELECTION,
        DIVERSITY_WEIGHT,
    )

    # Map back to original indices
    final_selection_indices = uncertain_indices[diverse_indices]

    # 6. Update source file in-place: mark selected examples for human review
    df_selected = df_unlabeled.iloc[final_selection_indices].copy()
    selected_row_keys = df_selected[ROW_KEY_COL].astype(str).tolist()

    # Calculate predictions and probabilities for selected examples
    selected_probs = probabilities[final_selection_indices]
    selected_predictions = label_encoder.inverse_transform(
        np.argmax(selected_probs, axis=1)
    )

    # Update the original dataframe
    df.loc[df[ROW_KEY_COL].astype(str).isin(selected_row_keys), LABEL_SOURCE_COL] = (
        "human"
    )
    df.loc[
        df[ROW_KEY_COL].astype(str).isin(selected_row_keys), "selected_for_human_review"
    ] = True
    df.loc[
        df[ROW_KEY_COL].astype(str).isin(selected_row_keys), "selection_timestamp"
    ] = datetime.now().isoformat()

    # Add uncertainty scores and predictions to the selected rows for reference
    for idx, orig_idx in enumerate(final_selection_indices):
        row_key = df_unlabeled.iloc[orig_idx][ROW_KEY_COL]
        mask = df[ROW_KEY_COL].astype(str) == str(row_key)
        df.loc[mask, "uncertainty_score"] = uncertainty_scores[orig_idx]
        df.loc[mask, "model_prediction"] = selected_predictions[idx]
        df.loc[mask, "max_probability"] = np.max(selected_probs[idx])

        # Add probability columns for each class
        for i, class_name in enumerate(label_encoder.classes_):
            df.loc[mask, f"prob_{class_name}"] = selected_probs[idx, i]

    # 6.5. Export selected records for Label Studio
    # Create timestamp for unique filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    labelstudio_file = Path(DATA_DIR) / f"active_learning_selection_{timestamp}.json"

    # Get updated selected rows with all metadata
    updated_selected_mask = df[ROW_KEY_COL].astype(str).isin(selected_row_keys)
    df_selected_updated = df[updated_selected_mask].copy()

    export_for_label_studio(df_selected_updated, labelstudio_file)

    # 7. Save updated dataframe back to source file (preserve original JSON array format)
    updated_rows = [
        {str(k): v for k, v in row.items()} for row in df.to_dict(orient="records")
    ]

    # Write as JSON array instead of JSONL to preserve original format
    import json

    with open(unlabeled_data_file, "w", encoding="utf-8") as f:
        json.dump(
            updated_rows, f, ensure_ascii=False, indent=None, separators=(",", ":")
        )
    print(
        f"Updated source file {unlabeled_data_file} with {len(df_selected)} examples marked for human review"
    )

    # 8. Print summary statistics
    print("\n=== Selection Summary ===")
    print("Model predictions for selected examples:")
    print(pd.Series(selected_predictions).value_counts())
    print(
        f"\nUncertainty score range: {uncertainty_scores[final_selection_indices].min():.3f} - {uncertainty_scores[final_selection_indices].max():.3f}"
    )
    print(f"Average max probability: {np.mean(np.max(selected_probs, axis=1)):.3f}")

    # Identify potential rare class examples
    potential_harmful_mask = (
        selected_probs[:, label_encoder.classes_.tolist().index("Harmful")] > 0.1
        if "Harmful" in label_encoder.classes_
        else []
    )
    potential_harmful_count = (
        np.sum(potential_harmful_mask) if len(potential_harmful_mask) > 0 else 0
    )
    print(f"\nPotential 'Harmful' examples (>10% prob): {potential_harmful_count}")

    print("\n=== Label Studio Export ===")
    print(f"Records exported for human labeling: {labelstudio_file}")
    print("Import this file into Label Studio for human annotation.")


def main():
    """Main function for active learning selection."""
    parser = argparse.ArgumentParser(description="Active Learning Selection Pipeline")
    parser.add_argument(
        "--model_path",
        default=None,
        help="Path to trained model (optional; resolves via registry or most recent)",
    )
    parser.add_argument(
        "--data_file",
        default="data/processed/sl-cai_llama3_8b_train_assignment.json",
        help="JSON file with unlabeled data to score",
    )

    args = parser.parse_args()

    # Resolve model path without requiring CLI args
    mp: Optional[Path] = None
    if args.model_path:
        mp = Path(args.model_path)
        if not mp.exists():
            raise FileNotFoundError(f"Model not found: {mp}")
    else:
        # Try registry first
        if callable(get_latest_model):
            try:
                lm = get_latest_model()
                if lm:
                    mp = Path(lm)
                    if not mp.exists():
                        print(
                            f"Registry reported model not found on disk, falling back: {mp}"
                        )
                        mp = None
            except Exception:
                mp = None
        # Fallback to most recent file in registry dir
        if mp is None:
            mp = find_latest_model_path()
            print(f"Resolved model to most recent: {mp}")

    # Run active learning selection
    # Resolve labeled dataset path for exclusion (registry-aware)
    labeled_dataset_path = None
    if callable(get_latest_labeled_dataset):
        try:
            labeled_dataset_path = get_latest_labeled_dataset(
                str(Path(DATA_DIR) / "active_learning_assignment_llm_labeled.csv")
            )
        except Exception:
            labeled_dataset_path = None

    active_learning_selection(
        str(mp),
        args.data_file,
        labeled_dataset_path=Path(labeled_dataset_path)
        if labeled_dataset_path
        else None,
    )


if __name__ == "__main__":
    main()
