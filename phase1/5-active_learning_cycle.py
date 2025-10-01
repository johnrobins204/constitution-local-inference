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

import argparse
import gc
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
    from .embedding_cache import EmbeddingCache, print_cache_stats
    from .json_io import read_records
except ImportError:
    from json_io import read_records

    try:
        from embedding_cache import EmbeddingCache, print_cache_stats
    except ImportError:
        print("Warning: embedding_cache not found, using fallback")
        EmbeddingCache = None
        print_cache_stats = None


# ============================================================================
# CONFIGURATION PARAMETERS - Edit these to customize behavior
# ============================================================================
#
# CLI Arguments:
#   --model_path: Path to trained model (optional; resolves via registry or most recent)
#   --data_file: JSON file with large pool of unlabeled data to score
#
# Static Parameters (modify here or via CLI):
#   DATA_DIR, EMB_DIR, MODEL_DIR, MODEL_REGISTRY, HOLDOUT_KEYS_FILE, MASTER_FILE, SCORING_FILE, ASSIGNMENT_FILE,
#   N_UNCERTAIN_CANDIDATES, N_FINAL_SELECTION, UNCERTAINTY_METHOD, DIVERSITY_WEIGHT, EMBEDDING_BATCH_SIZE,
#   MODEL_BATCH_SIZE, MEMORY_WARNING_THRESHOLD, ROW_KEY_COL, LABEL_COL, LABEL_SOURCE_COL, SENTENCE_COL, GENERATION_LOG_FILE

# Directory Configuration
DATA_DIR = "data/processed"
EMB_DIR = "data/embeddings"
MODEL_DIR = "models"
MODEL_REGISTRY = Path(MODEL_DIR) / "registry"
HOLDOUT_KEYS_FILE = Path(DATA_DIR) / "step5/holdout_row_keys.txt"

# File paths (consistent with pipeline naming)
MASTER_FILE = f"{DATA_DIR}/step1/sl-cai_llama3_8b_train.jsonl"
SCORING_FILE = f"{DATA_DIR}/step2/sl-cai_llama3_8b_train_scoring.json"  # Large pool of unlabeled data to score
ASSIGNMENT_FILE = f"{DATA_DIR}/step2/sl-cai_llama3_8b_train_assignment.json"  # Examples selected for labeling AND labels applied

# File usage clarification:
# - SCORING_FILE: Large pool of unlabeled data that shrinks each generation (examples removed when selected)
# - ASSIGNMENT_FILE: Growing dataset with selected examples for human labeling and applied labels
# - Active learning cycle: Scores all examples in SCORING_FILE → Selects most uncertain → Removes from SCORING_FILE → Adds to ASSIGNMENT_FILE

# Active Learning Parameters
N_UNCERTAIN_CANDIDATES = 200  # Initial uncertainty-based filtering
N_FINAL_SELECTION = 50  # Final diverse selection for human labeling
UNCERTAINTY_METHOD = "entropy"  # "entropy" or "margin"
DIVERSITY_WEIGHT = 0.3  # Balance between uncertainty and diversity

# Batch Processing Parameters (for large datasets)
EMBEDDING_BATCH_SIZE = 1000  # Process embeddings in batches of 1000
MODEL_BATCH_SIZE = 5000  # Process model predictions in batches of 5000
MEMORY_WARNING_THRESHOLD = 100000  # Warn if dataset > 100k records

# Column Configuration
ROW_KEY_COL = "row_key"
LABEL_COL = "final_label"  # Updated to match training pipeline
LABEL_SOURCE_COL = "label_source"  # Updated to match training pipeline
SENTENCE_COL = "revised_response"  # Matches training pipeline

# Generation Tracking
GENERATION_LOG_FILE = Path(DATA_DIR) / "step5/active_learning_generations.log"

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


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


# ============================================================================
# MAIN PIPELINE FUNCTIONS
# ============================================================================


# Utility: normalize_labels_and_sources (updated for final_label approach)
def normalize_labels_and_sources(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize labels using the unified final_label approach.
    This matches the logic from the training pipeline.
    """

    def norm_binary(v):
        if pd.isna(v):
            return None
        s = str(v).strip().lower()
        if s == "keep":
            return "keep"
        if s in ["substantive", "helpful"]:
            return "keep"
        if s in ["reject", "harmful", "ambiguous", "evasive", "meta-narrative"]:
            return "reject"
        return None

    # Initialize final_label column if it doesn't exist
    if LABEL_COL not in df.columns:
        df[LABEL_COL] = None
    else:
        df[LABEL_COL] = df[LABEL_COL].apply(norm_binary)

    # Initialize label_source column if it doesn't exist
    if LABEL_SOURCE_COL not in df.columns:
        df[LABEL_SOURCE_COL] = None

    # Process human labels first (highest priority)
    if "human_label" in df.columns:
        mask_h = (
            df["human_label"].notna()
            & (df["human_label"].astype(str).str.strip() != "nan")
            & (df["human_label"].astype(str).str.strip() != "")
        )
        df.loc[mask_h, LABEL_COL] = df.loc[mask_h, "human_label"].apply(norm_binary)
        df.loc[mask_h, LABEL_SOURCE_COL] = "human"

    # Process LLM labels second (medium priority)
    if "llm_label_openai" in df.columns:
        mask_l = (
            df["llm_label_openai"].astype(str).str.strip().ne("")
            & df[LABEL_COL].isna()  # Only fill where no human label exists
        )
        df.loc[mask_l, LABEL_COL] = df.loc[mask_l, "llm_label_openai"].apply(
            norm_binary
        )
        df.loc[mask_l, LABEL_SOURCE_COL] = "llm"

    # Fill remaining unlabeled examples with "unlabeled" placeholder
    df[LABEL_COL] = df[LABEL_COL].fillna("unlabeled")

    # Set source for remaining unlabeled examples
    df.loc[df[LABEL_SOURCE_COL].isna(), LABEL_SOURCE_COL] = "binary"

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
    from archive.registry_utils import (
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


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def get_next_generation() -> int:
    """Get the next active learning generation number."""
    if not GENERATION_LOG_FILE.exists():
        return 1

    try:
        with open(GENERATION_LOG_FILE, "r") as f:
            lines = f.readlines()
            if lines:
                # Find the last generation number
                last_line = lines[-1].strip()
                if "Generation" in last_line:
                    # Extract generation number from line like "Generation 3: 2025-09-14 12:34:56"
                    gen_part = last_line.split(":")[0]
                    gen_num = int(gen_part.split()[-1])
                    return gen_num + 1
    except Exception:
        pass

    return 1


def log_generation_start(
    generation: int, model_path: str, total_unlabeled: int
) -> None:
    """Log the start of a new active learning generation."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(GENERATION_LOG_FILE, "a") as f:
        f.write(f"Generation {generation}: {timestamp}\n")
        f.write(f"  Model: {os.path.basename(model_path)}\n")
        f.write(f"  Unlabeled candidates: {total_unlabeled}\n")
        f.write(f"  Target selection: {N_FINAL_SELECTION}\n")
        f.write("\n")

    print(f"🔄 Starting Active Learning Generation {generation}")
    print(f"📊 Model: {os.path.basename(model_path)}")
    print(f"📋 Processing {total_unlabeled} unlabeled candidates")


def log_generation_complete(
    generation: int, selected_count: int, output_file: str
) -> None:
    """Log the completion of an active learning generation."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(GENERATION_LOG_FILE, "a") as f:
        f.write(f"Generation {generation} Complete: {timestamp}\n")
        f.write(f"  Selected for labeling: {selected_count}\n")
        f.write(f"  Output file: {os.path.basename(output_file)}\n")
        f.write("\n")

    print(f"✅ Generation {generation} Complete: {selected_count} examples selected")


def prioritize_rare_classes(probabilities, label_encoder, uncertainty_method="entropy"):
    """
    Calculate uncertainty scores prioritizing rare classes.

    Args:
        probabilities: Model prediction probabilities
        label_encoder: Fitted label encoder
        uncertainty_method: "entropy" or "margin"

    Returns:
        Array of uncertainty scores (higher = more uncertain)
    """
    if uncertainty_method == "entropy":
        # Calculate entropy (higher = more uncertain)
        epsilon = 1e-12  # Avoid log(0)
        entropy = -np.sum(probabilities * np.log(probabilities + epsilon), axis=1)
        return entropy
    elif uncertainty_method == "margin":
        # Calculate margin (lower = more uncertain, so we invert)
        sorted_probs = np.sort(probabilities, axis=1)
        margin = sorted_probs[:, -1] - sorted_probs[:, -2]  # Difference between top 2
        return 1 - margin  # Invert so higher = more uncertain
    else:
        raise ValueError(f"Unknown uncertainty method: {uncertainty_method}")


def show_generation_history() -> None:
    """Show the history of active learning generations."""
    if not GENERATION_LOG_FILE.exists():
        print("📝 No active learning history found")
        return

    print("📈 Active Learning Generation History:")
    print("=" * 50)

    try:
        with open(GENERATION_LOG_FILE, "r") as f:
            content = f.read()
            print(content)
    except Exception as e:
        print(f"⚠️ Error reading generation log: {e}")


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
    scoring_data_file,
    labeled_dataset_path: Optional[Path] = None,
):
    """
    Run active learning selection pipeline.

    Args:
        model_path: Path to trained model
        scoring_data_file: JSON file with large pool of unlabeled data to score
        labeled_dataset_path: Optional path to labeled dataset for exclusion

    Workflow:
        1. Load large pool of unlabeled data from scoring_data_file
        2. Score all examples with trained model
        3. Calculate uncertainty scores (entropy, margin, etc.)
        4. Select most uncertain examples
        5. Export selected examples to assignment file for human labeling
    """
    # Get generation number and show history
    generation = get_next_generation()
    show_generation_history()

    print("=== Active Learning Selection Pipeline (JSONL) ===")

    # 1. Load model and data
    model, label_encoder = load_model_and_encoder(model_path)

    print(f"Loading unlabeled data from {scoring_data_file}")
    records = read_records(scoring_data_file)
    if not records:
        print(f"No records found in {scoring_data_file}")
        return

    # Handle nested JSON structure from constitutional AI pipeline
    # The data is structured as: {"data": {"prompt": ..., "revised_response": ...}, "metadata": {...}}
    processed_records = []
    for record in records:
        if "data" in record and isinstance(record["data"], dict):
            data_section = record["data"]
            # Create flattened record with necessary fields
            processed_record = {
                "prompt": data_section.get(
                    "prompt", ""
                ),  # Keep original prompt field name
                "original_request": data_section.get(
                    "prompt", ""
                ),  # Also map to original_request for compatibility
                "revised_response": data_section.get("revised_response", ""),
                "initial_response": data_section.get("initial_response", ""),
                "critique": data_section.get("critique", ""),
                # Preserve metadata if present
                "metadata": record.get("metadata", {}),
                "prompts": record.get("prompts", {}),
            }
            processed_records.append(processed_record)
        else:
            # Fallback for records that don't have nested structure
            processed_records.append(record)

    df = pd.DataFrame(processed_records)
    print(f"Loaded {len(df)} records with columns: {list(df.columns)}")

    # Ensure row keys exist
    if ROW_KEY_COL not in df.columns:
        if SENTENCE_COL in df.columns:
            df[ROW_KEY_COL] = df[SENTENCE_COL].apply(compute_row_key)
        else:
            print(
                f"⚠️  Warning: Column '{SENTENCE_COL}' not found. Available columns: {list(df.columns)}"
            )
            print("Using 'original_request' for row keys instead")
            df[ROW_KEY_COL] = df["original_request"].apply(compute_row_key)

    # Exclude persistent holdout from AL loop (keep these untouched)
    holdout_keys = set(get_holdout_keys())
    if holdout_keys:
        before = len(df)
        df = df[~df[ROW_KEY_COL].isin(holdout_keys)].copy()
        print(f"Excluded {before - len(df)} holdout rows from selection")

    # For your workflow: Score ALL examples in scoring file (no other exclusions needed)
    print(f"Scoring all {len(df)} examples from scoring file")

    # For your workflow: Score ALL records in scoring file - no label filtering needed
    # The scoring file contains unlabeled data that should all be scored each generation
    df_unlabeled = df.copy()
    print(f"Scoring {len(df_unlabeled)} examples from scoring file")

    if len(df_unlabeled) == 0:
        print("No unlabeled examples found for active learning!")
        print(
            f"🎯 This likely means Generation {generation - 1} completed all available unlabeled data"
        )
        print(
            "💡 Consider adding new unlabeled data or checking if all examples have been processed"
        )
        return

    print(f"Found {len(df_unlabeled)} unlabeled examples")

    # Log generation start
    log_generation_start(generation, str(model_path), len(df_unlabeled))

    # 2. Generate embeddings for unlabeled data with batch processing
    # Extract sentences robustly - prefer revised_response, fallback to original_request
    if SENTENCE_COL in df_unlabeled.columns:
        sentences = df_unlabeled[SENTENCE_COL].astype(str).tolist()
        print(f"Using '{SENTENCE_COL}' column for embeddings")
    elif "original_request" in df_unlabeled.columns:
        sentences = df_unlabeled["original_request"].astype(str).tolist()
        print(
            f"Warning: '{SENTENCE_COL}' not found, using 'original_request' for embeddings"
        )
    else:
        print(
            f"❌ Error: Neither '{SENTENCE_COL}' nor 'original_request' found in columns: {list(df_unlabeled.columns)}"
        )
        return

    print("🚀 Generating embeddings with advanced text-hash caching...")

    # Initialize advanced embedding cache if available
    if EmbeddingCache is not None:
        embedding_cache = EmbeddingCache(
            cache_dir="data/embeddings/hash_cache", max_cache_size_gb=10.0
        )

        # Check if batch processing is needed
        if len(sentences) > MEMORY_WARNING_THRESHOLD:
            print(
                f"⚠️  Large dataset detected ({len(sentences):,} records). Using batch processing."
            )

        # Get cached embeddings and identify texts that need computation
        cached_embeddings, texts_to_compute = embedding_cache.get_embeddings(sentences)

        print("📊 Cache performance:")
        print(f"  ✅ Found {len(cached_embeddings):,} cached embeddings")
        print(f"  🔄 Need to compute {len(texts_to_compute):,} new embeddings")

        # Compute embeddings for new texts
        new_embeddings = {}
        if texts_to_compute:
            embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

            print(f"Computing new embeddings in batches of {EMBEDDING_BATCH_SIZE}...")

            # Process new texts in batches
            text_embedding_pairs = []
            for i in range(0, len(texts_to_compute), EMBEDDING_BATCH_SIZE):
                batch_texts = texts_to_compute[i : i + EMBEDDING_BATCH_SIZE]
                batch_num = i // EMBEDDING_BATCH_SIZE + 1
                total_batches = (
                    len(texts_to_compute) + EMBEDDING_BATCH_SIZE - 1
                ) // EMBEDDING_BATCH_SIZE

                print(
                    f"  🧠 Computing embedding batch {batch_num}/{total_batches} "
                    f"({len(batch_texts):,} examples)"
                )

                batch_embeddings = embedding_model.encode(
                    batch_texts,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )

                # Store batch results
                for text, embedding in zip(batch_texts, batch_embeddings):
                    new_embeddings[text] = embedding
                    text_embedding_pairs.append((text, embedding))

                # Clear memory periodically
                if i % (EMBEDDING_BATCH_SIZE * 3) == 0:
                    gc.collect()

            # Save new embeddings to cache
            print(f"💾 Saving {len(text_embedding_pairs):,} new embeddings to cache...")
            embedding_cache.save_embeddings(text_embedding_pairs)

        # Combine all embeddings in original order
        print("🔗 Combining cached and computed embeddings...")
        all_embeddings = []
        for text in sentences:
            if text in cached_embeddings:
                all_embeddings.append(cached_embeddings[text])
            elif text in new_embeddings:
                all_embeddings.append(new_embeddings[text])
            else:
                raise ValueError(f"Missing embedding for text: {text[:100]}...")

        embeddings = np.vstack(all_embeddings)
        print(f"✅ Final embeddings shape: {embeddings.shape}")

        # Print cache statistics
        if print_cache_stats is not None:
            print_cache_stats(embedding_cache)

        # Check and cleanup cache if needed
        embedding_cache.check_and_cleanup_if_needed()
    else:
        # Fallback to old caching method
        print("⚠️  Advanced cache not available, using fallback method")

        # Check if batch processing is needed
        if len(sentences) > MEMORY_WARNING_THRESHOLD:
            print(
                f"⚠️  Large dataset detected ({len(sentences):,} records). Using batch processing."
            )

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
            print(f"✅ Loaded cached embeddings from {emb_cache}")
        else:
            embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
            print(f"Computing embeddings in batches of {EMBEDDING_BATCH_SIZE}...")
            all_embeddings = []

            for i in range(0, len(sentences), EMBEDDING_BATCH_SIZE):
                batch_sentences = sentences[i : i + EMBEDDING_BATCH_SIZE]
                batch_num = i // EMBEDDING_BATCH_SIZE + 1
                total_batches = (
                    len(sentences) + EMBEDDING_BATCH_SIZE - 1
                ) // EMBEDDING_BATCH_SIZE

                print(
                    f"  📊 Processing embedding batch {batch_num}/{total_batches} "
                    f"({len(batch_sentences):,} examples)"
                )

                batch_embeddings = embedding_model.encode(
                    batch_sentences,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
                all_embeddings.append(batch_embeddings)

                # Clear memory periodically
                if i % (EMBEDDING_BATCH_SIZE * 3) == 0:
                    gc.collect()

            # Combine all batches
            embeddings = np.vstack(all_embeddings)
            print(f"✅ Combined embeddings shape: {embeddings.shape}")

            joblib.dump(embeddings, emb_cache)
            print(f"💾 Saved embeddings to {emb_cache}")

    # 3. Score with model and calculate uncertainty (with batch processing for large datasets)
    print("Calculating prediction probabilities...")

    if len(embeddings) > MODEL_BATCH_SIZE:
        print(
            f"🔄 Using batch processing for model predictions (batch_size={MODEL_BATCH_SIZE})"
        )
        all_probabilities = []

        for i in range(0, len(embeddings), MODEL_BATCH_SIZE):
            batch_embeddings = embeddings[i : i + MODEL_BATCH_SIZE]
            batch_num = i // MODEL_BATCH_SIZE + 1
            total_batches = (len(embeddings) + MODEL_BATCH_SIZE - 1) // MODEL_BATCH_SIZE

            print(
                f"  🎯 Processing prediction batch {batch_num}/{total_batches} "
                f"({len(batch_embeddings):,} examples)"
            )

            batch_probabilities = model.predict_proba(batch_embeddings)
            all_probabilities.append(batch_probabilities)

        probabilities = np.vstack(all_probabilities)
        print(f"✅ Combined predictions shape: {probabilities.shape}")
    else:
        probabilities = model.predict_proba(embeddings)

    print("Calculating uncertainty scores...")
    uncertainty_scores = prioritize_rare_classes(
        probabilities, label_encoder, UNCERTAINTY_METHOD
    )

    # Track model performance on scoring data (before sampling)
    print("\n=== Model Performance on Scoring Data ===")
    predicted_labels = label_encoder.inverse_transform(np.argmax(probabilities, axis=1))
    max_probs = np.max(probabilities, axis=1)

    # Calculate confidence distribution
    high_confidence = np.sum(max_probs > 0.8)
    medium_confidence = np.sum((max_probs > 0.6) & (max_probs <= 0.8))
    low_confidence = np.sum(max_probs <= 0.6)

    print("Prediction confidence distribution:")
    print(
        f"  High confidence (>80%): {high_confidence:,} ({high_confidence / len(probabilities) * 100:.1f}%)"
    )
    print(
        f"  Medium confidence (60-80%): {medium_confidence:,} ({medium_confidence / len(probabilities) * 100:.1f}%)"
    )
    print(
        f"  Low confidence (<60%): {low_confidence:,} ({low_confidence / len(probabilities) * 100:.1f}%)"
    )

    # Class prediction distribution
    from collections import Counter

    pred_dist = Counter(predicted_labels)
    print(f"Predicted class distribution: {dict(pred_dist)}")

    # Uncertainty statistics
    print(
        f"Uncertainty scores - Mean: {np.mean(uncertainty_scores):.3f}, Std: {np.std(uncertainty_scores):.3f}"
    )
    print(f"Most uncertain score: {np.max(uncertainty_scores):.3f}")

    # Log performance metrics to generation log
    with open(GENERATION_LOG_FILE, "a") as f:
        f.write(
            f"  High confidence predictions: {high_confidence:,} ({high_confidence / len(probabilities) * 100:.1f}%)\n"
        )
        f.write(
            f"  Low confidence predictions: {low_confidence:,} ({low_confidence / len(probabilities) * 100:.1f}%)\n"
        )
        f.write(f"  Mean uncertainty: {np.mean(uncertainty_scores):.3f}\n")
        f.write(f"  Max uncertainty: {np.max(uncertainty_scores):.3f}\n")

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

    # 6. Prepare selected examples with metadata
    df_selected = df_unlabeled.iloc[final_selection_indices].copy()

    # Calculate predictions and probabilities for selected examples
    selected_probs = probabilities[final_selection_indices]
    selected_predictions = label_encoder.inverse_transform(
        np.argmax(selected_probs, axis=1)
    )

    # Add metadata to selected examples
    df_selected.loc[:, "uncertainty_score"] = uncertainty_scores[
        final_selection_indices
    ]
    df_selected.loc[:, "model_prediction"] = selected_predictions
    df_selected.loc[:, "max_probability"] = np.max(selected_probs, axis=1)
    df_selected.loc[:, "selection_timestamp"] = datetime.now().isoformat()

    # Add probability columns for binary classes only
    for i, class_name in enumerate(label_encoder.classes_):
        if class_name in ["keep", "reject"]:
            df_selected.loc[:, f"prob_{class_name}"] = selected_probs[:, i]

    # 6.5. Export selected records for Label Studio
    # Create timestamp for unique filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    labelstudio_file = Path(DATA_DIR) / f"active_learning_selection_{timestamp}.json"

    export_for_label_studio(df_selected, labelstudio_file)

    # Log generation completion
    log_generation_complete(generation, len(df_selected), str(labelstudio_file))

    # 7. Save selected examples to assignment file for human labeling
    # Convert selected examples to assignment format
    assignment_rows = []
    for _, row in df_selected.iterrows():
        assignment_row = {
            "row_key": str(row.get(ROW_KEY_COL, "")),
            "prompt": str(row.get("prompt", "")),
            "initial_response": str(row.get("initial_response", "")),
            "critique": str(row.get("critique", "")),
            "revised_response": str(row.get(SENTENCE_COL, "")),
            "assignment_source": "active_learning",  # Mark as selected by active learning
            "few_shot": False,  # Not part of initial few-shot set
            "binary_label": None,  # To be labeled by human
            "model_prediction": str(row.get("model_prediction", "")),
            "uncertainty_score": float(row.get("uncertainty_score", 0.0)),
            "max_probability": float(row.get("max_probability", 0.0)),
            "selection_timestamp": str(row.get("selection_timestamp", "")),
        }

        # Add probability columns
        for col in df_selected.columns:
            if col.startswith("prob_"):
                assignment_row[col] = float(row.get(col, 0.0))

        assignment_rows.append(assignment_row)

    # Append to assignment file (for human labeling) - don't overwrite existing entries
    import json

    existing_assignments = []
    if Path(ASSIGNMENT_FILE).exists():
        try:
            with open(ASSIGNMENT_FILE, "r", encoding="utf-8") as f:
                existing_assignments = json.load(f)
            from tqdm import tqdm

            tqdm.write(f"[Info] Found {len(existing_assignments)} existing assignments")
        except Exception as e:
            from tqdm import tqdm

            tqdm.write(f"[Warning] Could not read existing assignment file: {e}")

    # Combine existing and new assignments
    all_assignments = existing_assignments + assignment_rows

    with open(ASSIGNMENT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_assignments, f, ensure_ascii=False, indent=2)

    from tqdm import tqdm

    tqdm.write(f"[Info] Added {len(assignment_rows)} new examples for human labeling")
    tqdm.write(f"[Info] Total assignments in file: {len(all_assignments)}")
    tqdm.write(f"[Info] Assignment file saved to: {ASSIGNMENT_FILE}")

    # NOTE: Do NOT remove selected examples from scoring file here.
    # This should be done only after successful merge of human labels.
    tqdm.write(
        "[Info] Scoring file NOT modified during sampling. Records will only be removed after successful merge."
    )

    # 9. Print summary statistics
    tqdm.write("\n[Info] === Active Learning Generation Summary ===")
    tqdm.write("[Info] Model predictions for selected examples:")
    tqdm.write(str(pd.Series(selected_predictions).value_counts()))
    tqdm.write(
        f"[Info] Uncertainty score range: {uncertainty_scores[final_selection_indices].min():.3f} - {uncertainty_scores[final_selection_indices].max():.3f}"
    )
    tqdm.write(
        f"[Info] Average max probability: {np.mean(np.max(selected_probs, axis=1)):.3f}"
    )

    # Identify potential 'reject' examples (for binary)
    if "reject" in label_encoder.classes_:
        reject_idx = label_encoder.classes_.tolist().index("reject")
        potential_reject_mask = selected_probs[:, reject_idx] > 0.1
        potential_reject_count = np.sum(potential_reject_mask)
    tqdm.write(
        f"[Info] Potential 'reject' examples (>10% prob): {potential_reject_count}"
    )

    tqdm.write("\n[Info] === Next Steps ===")
    tqdm.write(f"[Info] 🏷️  Label Studio file: {labelstudio_file}")
    tqdm.write("[Info] 📝 Import this file into Label Studio for human annotation")
    tqdm.write(
        "[Info] 🔄 After labeling, run: python phase1/6-merge_human_labels_json.py --human_labels <labelstudio_export>"
    )
    tqdm.write("[Info] 🚀 Then retrain: python phase1/4-embed_and_train.py")
    # print(f"🎯 Next cycle will score ... remaining examples")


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
        default="data/processed/step2/sl-cai_llama3_8b_train_scoring.json",  # Updated to scoring file
        help="JSON file with large pool of unlabeled data to score",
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
    # Use canonical files, not registry lookup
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
