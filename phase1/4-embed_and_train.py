import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sentence_transformers import SentenceTransformer
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

# JSON IO helpers
try:
    from phase1.json_io import read_records
except Exception:
    from json_io import read_records

# Local registry utils import (works when running as a script)
_THIS_DIR = os.path.dirname(__file__)
if _THIS_DIR not in sys.path:
    sys.path.append(_THIS_DIR)
# Archive imports - removed for simplification

# =============================================================================
# CONFIGURATION
# =============================================================================

# Directory paths
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data", "processed")
EMB_DIR = os.path.join(PROJECT_DIR, "data", "embeddings")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
MODEL_REGISTRY = os.path.join(MODEL_DIR, "registry")


# File paths (JSONL pipeline)
TRAIN_FILE = os.path.join(DATA_DIR, "step2", "sl-cai_llama3_8b_train_assignment.json")
INFER_FILE = os.path.join(DATA_DIR, "sentences.csv")
HOLDOUT_KEYS_FILE = os.path.join(DATA_DIR, "holdout_row_keys.txt")

# Column configuration for unified CSV approach
SENTENCE_COL = "revised_response"  # Text to classify
LABEL_COL = "final_label"  # Target: reconciled labels (human > LLM > binary)
LABEL_SOURCE_COL = "label_source"  # human/llm/binary

# Logging configuration
TRAINING_LOG_FILE = os.path.join(PROJECT_DIR, "training_metrics.log")

# Model configuration
EMB_MODEL = "all-MiniLM-L6-v2"
RANDOM_SEED = 42
TEST_SIZE = 0.2

# XGBoost parameters
XGBOOST_PARAMS = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
}

# "Keep and Weight" workflow configuration
HUMAN_WEIGHT_MULTIPLIER = 5.0  # Highest quality labels
LLM_WEIGHT_MULTIPLIER = 1.0  # Medium quality labels
BINARY_WEIGHT_MULTIPLIER = 1.0  # Binary fallback labels (baseline)
ENABLE_SOURCE_WEIGHTING = True  # Apply source-based weighting

# Ensure directories exist
for directory in [EMB_DIR, MODEL_DIR, MODEL_REGISTRY]:
    os.makedirs(directory, exist_ok=True)


# =============================================================================
# METRICS LOGGING
# =============================================================================


def log_training_metrics(
    evaluation_results: Dict[str, Any],
    training_data_stats: Dict[str, Any],
    model_path: str,
    timestamp: str | None = None,
) -> None:
    """
    Log training metrics to a persistent log file for tracking improvements over time.

    Args:
        evaluation_results: Results from train_and_evaluate_model
        training_data_stats: Statistics about training data distribution
        model_path: Path to saved model
        timestamp: Optional timestamp, will generate if not provided
    """
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Prepare log entry
    log_entry = {
        "timestamp": timestamp,
        "model_path": model_path,
        "training_data": training_data_stats,
        "validation_metrics": evaluation_results.get("overall", {}),
        "validation_by_source": evaluation_results.get("by_source", {}),
        "holdout_metrics": evaluation_results.get("holdout", {}),
        "training_samples": evaluation_results.get("training_samples", 0),
        "validation_samples": evaluation_results.get("validation_samples", 0),
    }

    # Extract key metrics for summary
    overall_metrics = evaluation_results.get("overall", {})
    accuracy = overall_metrics.get("accuracy", 0.0)
    macro_f1 = overall_metrics.get("macro avg", {}).get("f1-score", 0.0)
    weighted_f1 = overall_metrics.get("weighted avg", {}).get("f1-score", 0.0)

    # Write to log file
    try:
        with open(TRAINING_LOG_FILE, "a", encoding="utf-8") as f:
            # Write summary line
            f.write(f"\n{'=' * 80}\n")
            f.write(f"Training Run: {timestamp}\n")
            f.write(f"Model: {os.path.basename(model_path)}\n")
            f.write(
                f"Training samples: {log_entry['training_samples']}, Validation samples: {log_entry['validation_samples']}\n"
            )
            f.write(
                f"Accuracy: {accuracy:.3f}, Macro F1: {macro_f1:.3f}, Weighted F1: {weighted_f1:.3f}\n"
            )

            # Write training data distribution
            f.write("\nTraining Data Distribution:\n")
            for source, stats in training_data_stats.items():
                if isinstance(stats, dict):
                    f.write(f"  {source}: {stats}\n")
                else:
                    f.write(f"  {source}: {stats}\n")

            # Write full metrics as JSON
            f.write("\nFull Metrics JSON:\n")
            f.write(json.dumps(log_entry, indent=2))
            f.write(f"\n{'=' * 80}\n")

        print(f"\n✅ Metrics logged to: {TRAINING_LOG_FILE}")
        print(
            f"📊 Summary: Accuracy={accuracy:.3f}, Macro F1={macro_f1:.3f}, Weighted F1={weighted_f1:.3f}"
        )

    except Exception as e:
        print(f"⚠️  Failed to log metrics: {e}")


def get_training_data_stats(
    labels: List[str], label_sources: List[str]
) -> Dict[str, Any]:
    """
    Calculate statistics about the training data distribution.

    Args:
        labels: List of training labels
        label_sources: List of label sources (human/llm/xgboost)

    Returns:
        Dictionary with training data statistics
    """
    from collections import Counter

    # Overall distribution
    label_dist = Counter(labels)
    source_dist = Counter(label_sources)

    # Distribution by source
    source_label_dist = {}
    for source in set(label_sources):
        source_labels = [
            label for label, src in zip(labels, label_sources) if src == source
        ]
        source_label_dist[source] = dict(Counter(source_labels))

    return {
        "total_samples": len(labels),
        "label_distribution": dict(label_dist),
        "source_distribution": dict(source_dist),
        "label_by_source": source_label_dist,
    }


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================


def setup_random_seeds(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for reproducibility across all libraries."""
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def compute_data_hash(df: pd.DataFrame) -> str:
    """
    Compute SHA256 hash of DataFrame for provenance tracking.

    Args:
        df: DataFrame to hash

    Returns:
        SHA256 hash string
    """
    hash_arr = pd.util.hash_pandas_object(df, index=True).values
    hash_bytes = np.asarray(hash_arr).tobytes()
    return hashlib.sha256(hash_bytes).hexdigest()


def compute_row_key(text: str) -> str:
    """Compute a stable key for a row based on its sentence text."""
    if text is None:
        text = ""
    s = str(text).strip()
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def compute_keys_signature(keys: List[str]) -> str:
    """Compute a compact signature for an ordered list of row keys."""
    h = hashlib.sha1()
    for k in keys:
        # Handle None, NaN, and float values by converting to string
        key_str = (
            str(k)
            if k is not None and not (isinstance(k, float) and pd.isna(k))
            else ""
        )
        h.update(key_str.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def validate_dataframe(df: pd.DataFrame) -> List[str]:
    """
    Validate DataFrame schema and return list of issues.

    Args:
        df: DataFrame to validate

    Returns:
        List of validation issues (empty if valid)
    """
    issues = []

    # Check required columns
    required_cols = [SENTENCE_COL, LABEL_SOURCE_COL]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        issues.append(f"Missing required columns: {missing_cols}")

    # Check for empty sentences
    if SENTENCE_COL in df.columns:
        empty_count = df[SENTENCE_COL].isna().sum()
        if empty_count > 0:
            issues.append(f"{empty_count} rows have empty sentences")

    # Check valid label sources
    if LABEL_SOURCE_COL in df.columns:
        valid_sources = {"human", "llm", "binary", "xgboost", "unknown"}
        invalid_sources = set(df[LABEL_SOURCE_COL].unique()) - valid_sources
        if invalid_sources:
            issues.append(f"Invalid label sources: {invalid_sources}")

    return issues


def unify_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Unified label processing for reconciled dataset.
    Expects final_label and label_source columns from reconciliation process.
    """
    df = df.copy()

    def norm_binary(v):
        """Normalize labels to keep/reject binary format."""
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

    # Ensure we have the expected reconciled columns
    if LABEL_COL not in df.columns:
        raise ValueError(
            f"Expected reconciled column '{LABEL_COL}' not found in dataset"
        )
    if LABEL_SOURCE_COL not in df.columns:
        raise ValueError(f"Expected column '{LABEL_SOURCE_COL}' not found in dataset")

    # Normalize labels to binary format
    df[LABEL_COL] = df[LABEL_COL].apply(norm_binary)

    # Clean up any invalid label sources
    valid_sources = {"human", "llm", "binary", "xgboost"}
    df.loc[~df[LABEL_SOURCE_COL].isin(valid_sources), LABEL_SOURCE_COL] = "unknown"

    # Drop rows with invalid labels
    before_count = len(df)
    df = df[df[LABEL_COL].notna()].copy()
    after_count = len(df)

    if before_count != after_count:
        print(f"Dropped {before_count - after_count} rows with invalid labels")

    return df


def print_dataset_summary(df: pd.DataFrame) -> None:
    """Print comprehensive dataset summary with distributions."""
    print(f"Loaded {len(df)} total examples")

    # Source distribution
    if LABEL_SOURCE_COL in df.columns:
        source_counts = df[LABEL_SOURCE_COL].value_counts()
        print("\nSource distribution:")
        for source, count in source_counts.items():
            print(f"  {source}: {count}")

    # Label distribution (if available)
    if LABEL_COL in df.columns and not df[LABEL_COL].isna().all():
        label_counts = df[LABEL_COL].value_counts()
        print("\nLabel distribution:")
        for label, count in label_counts.items():
            print(f"  {label}: {count}")

        # Check for class imbalance
        if len(label_counts) > 1:
            imbalance_ratio = label_counts.min() / label_counts.max()
            if imbalance_ratio < 0.2:
                print(
                    f"\nWARNING: Significant class imbalance detected (ratio: {imbalance_ratio:.3f})"
                )

        # Cross-tabulation by source
        if LABEL_SOURCE_COL in df.columns:
            print("\nLabel distribution by source:")
            crosstab = pd.crosstab(df[LABEL_SOURCE_COL], df[LABEL_COL])
            print(crosstab)


# =============================================================================
# EMBEDDING FUNCTIONS
# =============================================================================


def generate_embeddings(
    sentences: List[str], model_name: str = EMB_MODEL
) -> np.ndarray:
    """
    Generate sentence embeddings using SentenceTransformer.

    Args:
        sentences: List of sentences to embed
        model_name: Name of the sentence transformer model

    Returns:
        Numpy array of embeddings
    """
    print(f"Generating embeddings using {model_name}...")
    model = SentenceTransformer(model_name)
    return model.encode(sentences, show_progress_bar=True, convert_to_numpy=True)


def save_embeddings(embeddings: np.ndarray, file_path: str) -> None:
    """Save embeddings to file using joblib."""
    joblib.dump(embeddings, file_path)
    print(f"Saved embeddings to {file_path}")


def load_embeddings(file_path: str) -> np.ndarray:
    """Load embeddings from file using joblib."""
    return joblib.load(file_path)


def get_or_create_embeddings(
    sentences: List[str], cache_path: str, model_name: str = EMB_MODEL
) -> np.ndarray:
    """
    Load cached embeddings or generate new ones if cache doesn't exist.

    Args:
        sentences: List of sentences to embed
        cache_path: Path to embedding cache file
        model_name: Name of the sentence transformer model

    Returns:
        Numpy array of embeddings
    """
    if os.path.exists(cache_path):
        print(f"Loading cached embeddings from {cache_path}")
        return load_embeddings(cache_path)
    else:
        print("Generating new embeddings...")
        embeddings = generate_embeddings(sentences, model_name)
        save_embeddings(embeddings, cache_path)
        return embeddings


# =============================================================================
# WEIGHTING AND TRAINING FUNCTIONS
# =============================================================================


def load_unified_dataset() -> pd.DataFrame:
    """
    Load and validate unified training data with 'Keep and Weight' workflow (JSONL pipeline).
    Returns:
        Validated and cleaned DataFrame
    Raises:
        FileNotFoundError: If training file not found
        ValueError: If validation fails
    """
    if not os.path.exists(TRAIN_FILE):
        raise FileNotFoundError(f"Training file not found: {TRAIN_FILE}")

    # Load JSONL
    records = read_records(TRAIN_FILE)
    if not records:
        raise ValueError(f"No records found in {TRAIN_FILE}")
    df = pd.DataFrame(records)

    # Unify labels before validation so downstream sees LABEL_COL
    df = unify_labels(df)

    # Validate
    issues = validate_dataframe(df)
    if issues:
        raise ValueError(
            "Data validation failed:\n" + "\n".join(f"- {issue}" for issue in issues)
        )

    # Ensure label column exists after unification
    if LABEL_COL not in df.columns:
        raise ValueError(
            f"Unified label column '{LABEL_COL}' is missing after unification."
        )

    # Clean data
    df = df.dropna(subset=[SENTENCE_COL])

    print_dataset_summary(df)
    return df


def get_or_create_holdout_keys(df: pd.DataFrame) -> List[str]:
    """
    Create a stratified holdout set of 500-1000 examples reserved for final scoring.
    Uses the full dataset (sl-cai_llama3_8b_train.jsonl) for consistent holdout across training runs.
    Persist row keys to HOLDOUT_KEYS_FILE. If file exists, load and return keys.
    """
    # Load existing
    if os.path.exists(HOLDOUT_KEYS_FILE):
        with open(HOLDOUT_KEYS_FILE, "r") as f:
            keys = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(keys)} holdout keys from {HOLDOUT_KEYS_FILE}")
        return keys

    # Use the full dataset for holdout generation instead of the current training file
    full_dataset_path = os.path.join(DATA_DIR, "sl-cai_llama3_8b_train.jsonl")
    if not os.path.exists(full_dataset_path):
        print(
            f"Warning: Full dataset {full_dataset_path} not found, using current training file for holdout"
        )
        df_full = df
    else:
        print(f"Loading full dataset from {full_dataset_path} for holdout generation")
        full_records = read_records(full_dataset_path)
        df_full = pd.DataFrame(full_records)

        # Add row keys if not present
        if "row_key" not in df_full.columns:
            # Use the appropriate text column for row key generation
            text_col = (
                SENTENCE_COL if SENTENCE_COL in df_full.columns else "revised_response"
            )
            if text_col in df_full.columns:
                df_full["row_key"] = df_full[text_col].apply(compute_row_key)
            else:
                print("Warning: No suitable text column found for row key generation")
                df_full["row_key"] = df_full.index.astype(str)

        # Try to create unified labels for stratification
        df_full = unify_labels(df_full)

    # Compute target size based on full dataset
    n = len(df_full)
    if n == 0:
        return []
    target = min(1000, max(500, int(0.1 * n)))

    # Ensure we have labels for stratification - fallback to simple random if no labels
    if LABEL_COL in df_full.columns and not df_full[LABEL_COL].isna().all():
        y = df_full[LABEL_COL].astype(str)
        test_size = max(min(target / float(n), 0.5), 0.01)

        # Stratified split to obtain holdout indices
        _, df_holdout = train_test_split(
            df_full, test_size=test_size, stratify=y, random_state=RANDOM_SEED
        )
    else:
        print("No labels available for stratification, using random sampling")
        test_size = max(min(target / float(n), 0.5), 0.01)
        df_holdout = df_full.sample(frac=test_size, random_state=RANDOM_SEED)

    # Adjust to exact target if needed
    if len(df_holdout) > target:
        df_holdout = df_holdout.sample(n=target, random_state=RANDOM_SEED)

    # Persist keys
    keys = df_holdout["row_key"].tolist() if "row_key" in df_holdout.columns else []
    with open(HOLDOUT_KEYS_FILE, "w") as f:
        for k in keys:
            f.write(k + "\n")
    print(f"Created holdout set: {len(keys)} rows -> {HOLDOUT_KEYS_FILE} (stratified)")
    # Summary by label
    print("Holdout label distribution:")
    print(df_holdout[LABEL_COL].value_counts())
    return keys


def prepare_training_data(
    df: pd.DataFrame,
) -> Tuple[List[str], List[str], List[str], LabelEncoder]:
    """
    Extract and encode training data from DataFrame.

    Args:
        df: Input DataFrame

    Returns:
        Tuple of (sentences, labels, label_sources, fitted_label_encoder)
    """
    sentences = df[SENTENCE_COL].astype(str).tolist()
    labels = df[LABEL_COL].astype(str).tolist()
    label_sources = df[LABEL_SOURCE_COL].astype(str).tolist()

    # Encode labels
    label_encoder = LabelEncoder()
    try:
        label_encoder.fit_transform(labels)
        print(f"Label encoder fitted with classes: {list(label_encoder.classes_)}")
    except ValueError as e:
        print(f"Label encoding failed: {e}")
        print(f"Unique labels found: {sorted(set(labels))}")
        raise

    return sentences, labels, label_sources, label_encoder


# =============================================================================
# WEIGHTING AND TRAINING FUNCTIONS
# =============================================================================


def calculate_sample_weights(
    labels: List[str], label_sources: List[str], label_encoder: LabelEncoder
) -> np.ndarray:
    """
    Calculate sample weights implementing 'Keep and Weight' strategy.

    Human labels get highest weight (5x), LLM medium (2x), XGBoost baseline (1x).
    Also applies class balancing for rare classes like 'Harmful'.

    Args:
        labels: List of label strings
        label_sources: List of label source strings (human/llm/xgboost)
        label_encoder: Fitted label encoder

    Returns:
        Array of sample weights
    """

    # --- Class weighting: inverse frequency ---
    from collections import Counter

    class_counts = Counter(labels)
    n_samples = len(labels)
    n_classes = len(class_counts)
    class_weights = {
        cls: n_samples / (n_classes * count) for cls, count in class_counts.items()
    }

    sample_weights = np.ones(n_samples)
    for i, label in enumerate(labels):
        sample_weights[i] *= class_weights[label]

    # --- Source-based weighting (Keep and Weight) ---
    if ENABLE_SOURCE_WEIGHTING:
        source_counts = {}
        for source in ["human", "llm", "binary", "xgboost"]:
            source_counts[source] = sum(1 for s in label_sources if s == source)

        for i, source in enumerate(label_sources):
            if source == "human":
                sample_weights[i] *= HUMAN_WEIGHT_MULTIPLIER
            elif source == "llm":
                sample_weights[i] *= LLM_WEIGHT_MULTIPLIER
            elif source == "binary":
                sample_weights[i] *= BINARY_WEIGHT_MULTIPLIER
            # xgboost and unknown sources get weight 1.0 (default)

        print("Source weighting applied:")
        print(
            f"  Human examples ({source_counts.get('human', 0)}): {HUMAN_WEIGHT_MULTIPLIER}x weight"
        )
        print(
            f"  LLM examples ({source_counts.get('llm', 0)}): {LLM_WEIGHT_MULTIPLIER}x weight"
        )
        print(
            f"  Binary examples ({source_counts.get('binary', 0)}): {BINARY_WEIGHT_MULTIPLIER}x weight"
        )
        if source_counts.get("xgboost", 0) > 0:
            print(
                f"  XGBoost examples ({source_counts.get('xgboost', 0)}): 1.0x weight"
            )

    print(f"Class weights: {class_weights}")
    print(
        f"Final sample weights: min={sample_weights.min():.3f}, max={sample_weights.max():.3f}, mean={sample_weights.mean():.3f}"
    )

    return sample_weights


def create_xgboost_model(n_classes: int, seed: int = RANDOM_SEED) -> xgb.XGBClassifier:
    """
    Create properly configured XGBoost classifier.

    Args:
        n_classes: Number of target classes
        seed: Random seed

    Returns:
        Configured XGBoost classifier
    """
    objective = "multi:softprob" if n_classes > 2 else "binary:logistic"

    return xgb.XGBClassifier(objective=objective, random_state=seed, **XGBOOST_PARAMS)


def train_and_evaluate_model(
    embeddings: np.ndarray,
    encoded_labels: np.ndarray,
    sample_weights: np.ndarray,
    label_sources: List[str],
    label_encoder: LabelEncoder,
    seed: int = RANDOM_SEED,
) -> Tuple[xgb.XGBClassifier, Dict[str, Any]]:
    """
    Train XGBoost model and perform comprehensive evaluation.

    Args:
        embeddings: Sentence embeddings
        encoded_labels: Integer-encoded labels
        sample_weights: Sample weights array
        label_sources: Label sources for evaluation breakdown
        label_encoder: Fitted label encoder
        seed: Random seed

    Returns:
        Tuple of (trained_model, evaluation_results)
    """
    # --- Stratified K-Fold Cross-Validation ---
    N_SPLITS = 5
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    fold_accuracies = []
    fold_f1s = []
    fold_reports = []
    best_fold_model = create_xgboost_model(len(label_encoder.classes_), seed)
    best_fold_score = -1.0

    from xgboost.callback import EarlyStopping

    for fold, (train_idx, val_idx) in enumerate(skf.split(embeddings, encoded_labels)):
        X_train, X_val = embeddings[train_idx], embeddings[val_idx]
        y_train, y_val = encoded_labels[train_idx], encoded_labels[val_idx]
        weights_train = sample_weights[train_idx]
        model = create_xgboost_model(len(label_encoder.classes_), seed)
        model.set_params(n_estimators=1000)  # High value for early stopping
        # Attach EarlyStopping callback in constructor, not fit()
        model.set_params(callbacks=[EarlyStopping(rounds=20)])
        print(f"\nTraining fold {fold + 1}/{N_SPLITS}...")
        model.fit(
            X_train,
            y_train,
            sample_weight=weights_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        y_pred = model.predict(X_val)
        y_val_decoded = label_encoder.inverse_transform(y_val)
        y_pred_decoded = label_encoder.inverse_transform(y_pred)
        report = classification_report(y_val_decoded, y_pred_decoded, output_dict=True)
        if isinstance(report, dict):
            acc = float(report.get("accuracy", 0.0))
            f1 = float(report.get("weighted avg", {}).get("f1-score", 0.0))
        else:
            acc = 0.0
            f1 = 0.0
        fold_accuracies.append(acc)
        fold_f1s.append(f1)
        fold_reports.append(report)
        print(f"Fold {fold + 1} accuracy: {acc:.3f}, weighted F1: {f1:.3f}")
        if acc > best_fold_score:
            best_fold_score = acc
            best_fold_model = model

    print(
        f"\nCross-validated accuracy: {np.mean(fold_accuracies):.3f} ± {np.std(fold_accuracies):.3f}"
    )
    print(
        f"Cross-validated weighted F1: {np.mean(fold_f1s):.3f} ± {np.std(fold_f1s):.3f}"
    )

    # Aggregate overall report (mean of folds)
    overall_report = fold_reports[0] if fold_reports else {}
    evaluation_results = {
        "overall": overall_report,
        "cv_accuracy_mean": float(np.mean(fold_accuracies)),
        "cv_accuracy_std": float(np.std(fold_accuracies)),
        "cv_f1_mean": float(np.mean(fold_f1s)),
        "cv_f1_std": float(np.std(fold_f1s)),
        "training_samples": int(len(embeddings) * (N_SPLITS - 1) / N_SPLITS),
        "validation_samples": int(len(embeddings) / N_SPLITS),
    }
    # Always return a model (never None)
    return best_fold_model, evaluation_results


def evaluate_on_holdout(
    model: xgb.XGBClassifier,
    label_encoder: LabelEncoder,
    df_holdout: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Evaluate the trained model on the persistent holdout set if available.
    """
    if df_holdout is None or df_holdout.empty:
        print("No holdout set available for evaluation.")
        return {}

    print("\nEvaluating on persistent holdout set...")
    sentences = df_holdout[SENTENCE_COL].astype(str).tolist()
    # Cache embeddings for holdout keyed by row-key signature
    holdout_keys = df_holdout.get("row_key", pd.Series(dtype=str)).tolist()
    if not holdout_keys:
        holdout_keys = [compute_row_key(t) for t in sentences]
    holdout_sig = compute_keys_signature(holdout_keys)[:12]
    emb_holdout_path = os.path.join(EMB_DIR, f"holdout_embeddings_{holdout_sig}.pkl")
    emb_holdout = get_or_create_embeddings(sentences, emb_holdout_path)

    y_true = df_holdout[LABEL_COL].astype(str).tolist()
    y_true_enc = label_encoder.transform(y_true)
    y_pred_enc = model.predict(emb_holdout)
    y_true_dec = label_encoder.inverse_transform(y_true_enc)
    y_pred_dec = label_encoder.inverse_transform(y_pred_enc)

    report = classification_report(y_true_dec, y_pred_dec, output_dict=True)
    print(classification_report(y_true_dec, y_pred_dec))

    return {"report": report, "samples": len(df_holdout)}


# =============================================================================
# MODEL PERSISTENCE AND METADATA
# =============================================================================


def save_model_with_metadata(
    model: xgb.XGBClassifier,
    label_encoder: LabelEncoder,
    df_training: pd.DataFrame,
    evaluation_results: Dict[str, Any],
    labels: List[str],
    label_sources: List[str],
) -> Tuple[str, str]:
    """
    Save model with comprehensive metadata and versioning.

    Args:
        model: Trained XGBoost model
        label_encoder: Fitted label encoder
        df_training: Training DataFrame for hashing
        evaluation_results: Evaluation results
        labels: Training labels for distribution
        label_sources: Training label sources for distribution

    Returns:
        Tuple of (model_path, metadata_path)
    """
    # Generate timestamp and paths
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"xgb_sentence_classifier_{timestamp}.pkl"
    model_path = os.path.join(MODEL_REGISTRY, model_name)

    # Save model and label encoder
    joblib.dump(model, model_path)
    label_encoder_path = f"{model_path}.label_encoder.pkl"
    joblib.dump(label_encoder, label_encoder_path)

    print(f"Model saved to {model_path}")
    print(f"Label encoder saved to {label_encoder_path}")

    # Create comprehensive metadata
    label_counts = pd.Series(labels).value_counts()
    source_dist = (
        df_training.groupby([LABEL_SOURCE_COL, LABEL_COL]).size().unstack(fill_value=0)
    )

    metadata = {
        "timestamp": timestamp,
        "model_file": model_name,
        "label_encoder_file": f"{model_name}.label_encoder.pkl",
        "label_encoder_classes": list(label_encoder.classes_),
        "configuration": {
            "label_col": LABEL_COL,
            "sentence_col": SENTENCE_COL,
            "label_source_col": LABEL_SOURCE_COL,
            "embedding_model": EMB_MODEL,
            "xgboost_params": XGBOOST_PARAMS,
            "test_size": TEST_SIZE,
            "random_seed": RANDOM_SEED,
        },
        "weighting_config": {
            "human_weight_multiplier": HUMAN_WEIGHT_MULTIPLIER,
            "llm_weight_multiplier": LLM_WEIGHT_MULTIPLIER,
            "binary_weight_multiplier": BINARY_WEIGHT_MULTIPLIER,
            "enable_source_weighting": ENABLE_SOURCE_WEIGHTING,
        },
        "data_info": {
            "train_data_hash": compute_data_hash(df_training),
            "label_distribution": label_counts.to_dict(),
            "source_distribution": source_dist.to_dict()
            if not source_dist.empty
            else {},
            "dataset_counts": {
                "total": len(df_training),
                "human": sum(1 for s in label_sources if s == "human"),
                "llm": sum(1 for s in label_sources if s == "llm"),
                "binary": sum(1 for s in label_sources if s == "binary"),
                "xgboost": sum(1 for s in label_sources if s == "xgboost"),
            },
        },
        "evaluation_results": evaluation_results,
    }

    # Save metadata
    meta_path = os.path.join(MODEL_REGISTRY, f"{model_name}.meta.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Model metadata saved to {meta_path}")

    # Update 'latest' symlink
    latest_link = os.path.join(MODEL_REGISTRY, "latest.pkl")
    if os.path.islink(latest_link) or os.path.exists(latest_link):
        os.remove(latest_link)
    os.symlink(os.path.abspath(model_path), latest_link)
    print(f"Latest model symlinked to {latest_link}")

    return model_path, meta_path


def generate_predictions_on_inference_data(
    model: xgb.XGBClassifier, label_encoder: LabelEncoder, timestamp: str
) -> None:
    """
    Generate predictions on inference data if available.

    Args:
        model: Trained model
        label_encoder: Fitted label encoder
        timestamp: Timestamp for output file naming
    """
    if not os.path.exists(INFER_FILE):
        return

    print("\nGenerating predictions on inference data...")
    df_infer = pd.read_csv(INFER_FILE)
    sentences_infer = df_infer[SENTENCE_COL].astype(str).tolist()
    # Build a cache path keyed by dataset signature
    infer_keys = [compute_row_key(t) for t in sentences_infer]
    infer_sig = compute_keys_signature(infer_keys)[:12]

    # Get embeddings
    emb_infer_path = os.path.join(EMB_DIR, f"infer_embeddings_{infer_sig}.pkl")
    emb_infer = get_or_create_embeddings(sentences_infer, emb_infer_path)

    # Generate predictions
    predictions = model.predict(emb_infer)
    pred_proba = model.predict_proba(emb_infer)
    predictions_decoded = label_encoder.inverse_transform(predictions)

    # Add predictions to dataframe
    df_infer["predicted_label"] = predictions_decoded
    for i, class_name in enumerate(label_encoder.classes_):
        df_infer[f"prob_{class_name}"] = pred_proba[:, i]

    # Save predictions
    pred_file = os.path.join(DATA_DIR, f"predictions_{timestamp}.csv")
    df_infer.to_csv(pred_file, index=False)
    print(f"Predictions saved to {pred_file}")


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================


def main(seed: int = RANDOM_SEED) -> None:
    """
    Main training function implementing 'Keep and Weight' workflow.

    Args:
        seed: Random seed for reproducibility
    """
    # Set random seeds for reproducibility
    setup_random_seeds(seed)

    print("=== Constitutional AI Training with 'Keep and Weight' Workflow ===")

    # 1. Load and validate full data
    df_all = load_unified_dataset()
    # Ensure stable row keys exist before defining holdout
    if "row_key" not in df_all.columns:
        df_all["row_key"] = df_all[SENTENCE_COL].apply(compute_row_key)

    # 1b. Create/respect persistent holdout set and filter it out from training
    holdout_keys = get_or_create_holdout_keys(df_all)
    df_holdout = (
        df_all[df_all["row_key"].isin(holdout_keys)].copy()
        if holdout_keys
        else pd.DataFrame()
    )
    df_combined = (
        df_all[~df_all["row_key"].isin(holdout_keys)].copy()
        if holdout_keys
        else df_all.copy()
    )
    if holdout_keys:
        print(
            f"Training set after excluding holdout: {len(df_combined)} rows (removed {len(df_all) - len(df_combined)})"
        )

    sentences, labels, label_sources, label_encoder = prepare_training_data(df_combined)

    # 2. Generate/reuse embeddings keyed by training set signature
    train_keys = (
        df_combined["row_key"].tolist() if "row_key" in df_combined.columns else []
    )
    if not train_keys:
        train_keys = [compute_row_key(t) for t in sentences]
    train_sig = compute_keys_signature(train_keys)[:12]
    emb_train_path = os.path.join(EMB_DIR, f"train_embeddings_{train_sig}.pkl")
    embeddings = get_or_create_embeddings(sentences, emb_train_path)

    # 3. Calculate sample weights
    sample_weights = calculate_sample_weights(labels, label_sources, label_encoder)

    # 4. Encode labels for training
    encoded_labels = label_encoder.transform(labels)

    # 5. Train and evaluate model
    model, evaluation_results = train_and_evaluate_model(
        embeddings,
        np.array(encoded_labels),
        sample_weights,
        label_sources,
        label_encoder,
        seed,
    )

    # 5b. Evaluate on persistent holdout set (not used in training)
    holdout_eval = evaluate_on_holdout(model, label_encoder, df_holdout)
    if holdout_eval:
        evaluation_results["holdout"] = holdout_eval

    # 6. Save model with metadata
    model_path, meta_path = save_model_with_metadata(
        model, label_encoder, df_combined, evaluation_results, labels, label_sources
    )

    # 6b. Log training metrics for tracking improvements
    training_data_stats = get_training_data_stats(labels, label_sources)
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_training_metrics(
        evaluation_results, training_data_stats, model_path, timestamp_str
    )

    # 7. Generate predictions on inference data (if available)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    generate_predictions_on_inference_data(model, label_encoder, timestamp)

    print("\n=== Training Complete ===")
    print(f"Model: {model_path}")
    print(f"Metadata: {meta_path}")
    print("Ready for active learning cycle!")


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Constitutional AI Training with 'Keep and Weight' Workflow"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for reproducibility (default: {RANDOM_SEED})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    main(args.seed)
