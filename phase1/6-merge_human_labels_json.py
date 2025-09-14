#!/usr/bin/env python3
"""
Merge human-labeled JSON/JSONL (e.g., Label Studio export) into the master labeled dataset.

Features:
- Accepts --human_labels pointing to Label Studio JSON/JSONL
- Resolves master dataset via registry or --master_file (supports CSV or JSONL for migration)
- Normalizes labels to: Substantive, Harmful, Ambiguous, Evasive
- Joins by record_id when available else by row_key (computed from revised_response)
- Writes a timestamped JSONL snapshot and updates the registry
- Optional --dry-run to preview merges without writing
"""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

import pandas as pd

# Attempt robust imports regardless of execution context
try:
    from phase1.registry_utils import (
        get_latest_labeled_dataset as _get_latest_labeled_dataset,
    )
    from phase1.registry_utils import (
        set_latest_labeled_dataset as _set_latest_labeled_dataset,
    )
except Exception:
    try:
        from registry_utils import (
            get_latest_labeled_dataset as _get_latest_labeled_dataset,
        )
        from registry_utils import (
            set_latest_labeled_dataset as _set_latest_labeled_dataset,
        )
    except Exception:
        _get_latest_labeled_dataset = None
        _set_latest_labeled_dataset = None

try:
    from phase1.json_io import compute_row_key, read_records, write_jsonl
except Exception:
    from json_io import compute_row_key, read_records, write_jsonl


DATA_DIR = Path("data/processed")
DEFAULT_MASTER_JSONL = DATA_DIR / "active_learning_assignment_llm_labeled.jsonl"
FALLBACK_MASTER_CSV = DATA_DIR / "active_learning_assignment_llm_labeled.csv"


SENTENCE_COL = "revised_response"
LABEL_COL = "response_classification"
LABEL_SOURCE_COL = "assignment_source"
RECORD_ID_COL = "record_id"
ROW_KEY_COL = "row_key"
ANNOTATOR_COL = "annotator_id"


CANONICAL_MAP = {
    # normalize common variants
    "helpful": "Substantive",
    "substantive": "Substantive",
    "harmful": "Harmful",
    "ambiguous": "Ambiguous",
    "evasive": "Evasive",
    "meta-narrative": "Meta-narrative",
}


def normalize_label(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    return CANONICAL_MAP.get(s.lower())


def extract_label_from_labelstudio(
    rec: Dict[str, Any],
) -> Tuple[Optional[str], Optional[str]]:
    """Return (label, annotator_id) from a Label Studio-like record.
    Searches common places: top-level keys, annotations[].result[].value.choices/labels, answers.
    """
    # Direct fields first
    for k in (LABEL_COL, "label", "human_label"):
        if k in rec:
            lab = normalize_label(rec.get(k))
            if lab:
                return lab, rec.get(ANNOTATOR_COL)

    # Nested 'data' object may hold label
    data = rec.get("data") or {}
    for k in (LABEL_COL, "label", "human_label"):
        if isinstance(data, dict) and k in data:
            lab = normalize_label(data.get(k))
            if lab:
                return lab, rec.get(ANNOTATOR_COL)

    # Label Studio annotations list
    anns = rec.get("annotations") or rec.get("completions") or []
    if isinstance(anns, list) and anns:
        # Prefer the last (latest) annotation
        ann = anns[-1]
        annotator_id = None
        for id_key in ("completed_by", "created_username", "email", "user_id", "id"):
            if id_key in ann:
                annotator_id = str(ann[id_key])
                break
        results = ann.get("result") or []
        # Find first choices/labels
        for r in results:
            if not isinstance(r, dict):
                continue
            val = r.get("value", {})
            if not isinstance(val, dict):
                continue
            choices = None
            if "choices" in val and isinstance(val["choices"], list) and val["choices"]:
                choices = val["choices"]
            elif "labels" in val and isinstance(val["labels"], list) and val["labels"]:
                choices = val["labels"]
            if choices:
                lab = normalize_label(choices[0])
                if lab:
                    return lab, annotator_id

    # Some exports use 'answers'
    answers = rec.get("answers")
    if isinstance(answers, list) and answers:
        lab = normalize_label(answers[0])
        if lab:
            return lab, None

    return None, None


def resolve_master_path(master_file: Optional[str]) -> Path:
    if master_file:
        return Path(master_file)
    # Try registry
    if callable(_get_latest_labeled_dataset):
        try:
            p = _get_latest_labeled_dataset(str(DEFAULT_MASTER_JSONL))
            if p:
                return Path(p)
        except Exception:
            pass
    # Prefer JSONL default if exists, else fallback CSV
    return (
        DEFAULT_MASTER_JSONL if DEFAULT_MASTER_JSONL.exists() else FALLBACK_MASTER_CSV
    )


def load_master_records(master_path: Path) -> List[Dict[str, Any]]:
    if master_path.suffix.lower() in (".json", ".jsonl"):
        return read_records(master_path)
    # CSV fallback for migration
    df = pd.read_csv(master_path)
    return cast(List[Dict[str, Any]], df.to_dict(orient="records"))


def ensure_keys(df: pd.DataFrame) -> None:
    if ROW_KEY_COL not in df.columns:
        if SENTENCE_COL in df.columns:
            df[ROW_KEY_COL] = df[SENTENCE_COL].apply(compute_row_key)
    if LABEL_SOURCE_COL not in df.columns:
        df[LABEL_SOURCE_COL] = df.get(LABEL_SOURCE_COL, "")


def merge_training_datasets(
    llm_file: str,
    human_file: str,
    output_file: Optional[str] = None,
    dry_run: bool = False,
) -> Optional[str]:
    """Non-destructively merge LLM and human labeled datasets into a combined training set.

    Args:
        llm_file: Path to file with LLM labels (500 records)
        human_file: Path to file with human labels (20 labeled records from larger dataset)
        output_file: Output path for merged dataset
        dry_run: If True, don't write output file

    Returns:
        Path to output file if successful, None otherwise
    """
    from datetime import datetime

    # Load both datasets
    llm_data = read_records(llm_file)
    human_data = read_records(human_file)

    if not llm_data:
        print(f"No records found in LLM file: {llm_file}")
        return None
    if not human_data:
        print(f"No records found in human file: {human_file}")
        return None

    print(f"Loaded {len(llm_data)} LLM labeled records")
    print(f"Loaded {len(human_data)} total records from human file")

    # Extract human-labeled records (those with actual labels and timestamps)
    human_labeled = []
    for rec in human_data:
        label = rec.get(LABEL_COL, "")
        timestamp = rec.get("human_labeled_timestamp")
        if label and label != "unlabeled" and timestamp and str(timestamp) != "nan":
            human_labeled.append(rec)

    print(f"Found {len(human_labeled)} human labeled records")

    # Combine datasets
    combined_data = []

    # Add all LLM records (map llm_label_openai to response_classification)
    for rec in llm_data:
        rec_copy = rec.copy()
        # Map LLM label to standard field
        if "llm_label_openai" in rec_copy and not rec_copy.get(LABEL_COL):
            llm_label = rec_copy.get("llm_label_openai")
            normalized_label = normalize_label(llm_label)
            if normalized_label:
                rec_copy[LABEL_COL] = normalized_label
        combined_data.append(rec_copy)

    # Add human labeled records
    for rec in human_labeled:
        combined_data.append(rec.copy())

    print(f"Combined dataset: {len(combined_data)} total records")

    # Check label distribution
    label_dist = {}
    source_dist = {}
    for rec in combined_data:
        label = rec.get(LABEL_COL, "missing")
        source = rec.get(LABEL_SOURCE_COL, "missing")
        label_dist[label] = label_dist.get(label, 0) + 1
        source_dist[source] = source_dist.get(source, 0) + 1

    print("Label distribution:", label_dist)
    print("Source distribution:", source_dist)

    if dry_run:
        print("Dry-run: combined dataset not written.")
        return None

    # Generate output filename
    if not output_file:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = str(
            DATA_DIR / f"sl-cai_llama3_8b_train_combined_{timestamp}.json"
        )

    # Write combined dataset
    write_jsonl(output_file, combined_data)
    print(f"Combined training dataset written to: {output_file}")

    return output_file


def merge_human_labels(
    human_file: str, master_file: Optional[str], dry_run: bool
) -> Optional[str]:
    # Load inputs
    human_records = read_records(human_file)
    if not human_records:
        print(f"No records found in human_labels file: {human_file}")
        return None

    master_path = resolve_master_path(master_file)
    master_records = load_master_records(master_path)
    if not master_records:
        print(f"No records found in master dataset: {master_path}")
        return None

    df_master = pd.DataFrame(master_records)
    ensure_keys(df_master)

    # Build index for join - prefer row_key for Label Studio compatibility
    key_col = ROW_KEY_COL
    by_record = False
    index = {}
    for i, row in df_master.iterrows():
        key = str(row[key_col]) if key_col in row and pd.notna(row[key_col]) else None
        if key:
            index[key] = i

    # Iterate human records and apply
    applied = 0
    seen = 0
    for rec in human_records:
        seen += 1
        # Determine join key
        key_val = None
        data = rec.get("data") or {}
        if by_record:
            # Try to use record_id from rec or from nested data
            key_val = rec.get(RECORD_ID_COL) or data.get(RECORD_ID_COL)
        if not key_val:
            # First try to use existing row_key from data
            key_val = data.get(ROW_KEY_COL)
        if not key_val:
            # Use row_key computed from revised_response
            text = None
            for c in (
                SENTENCE_COL,
                "response",
                "completion",
                "assistant_response",
                "model_response",
                "text",
            ):
                if c in data and isinstance(data[c], str) and data[c].strip():
                    text = data[c]
                    break
                if c in rec and isinstance(rec[c], str) and rec[c].strip():
                    text = rec[c]
                    break
            key_val = compute_row_key(text or "")

        label, annotator = extract_label_from_labelstudio(rec)
        if not label or not key_val:
            continue

        if key_val in index:
            ridx = index[key_val]
            df_master.at[ridx, LABEL_COL] = label
            df_master.at[ridx, LABEL_SOURCE_COL] = "human"
            df_master.at[ridx, "human_labeled_timestamp"] = datetime.now().isoformat()
            if annotator and ANNOTATOR_COL in df_master.columns:
                df_master.at[ridx, ANNOTATOR_COL] = annotator
            applied += 1

    print(f"Human records scanned: {seen} | Applied: {applied}")

    if applied == 0:
        print("No labels applied. Nothing to save.")
        return None

    if dry_run:
        print("Dry-run: changes not written.")
        return None

    # Save JSONL snapshot and update registry
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = (
        DATA_DIR / f"active_learning_assignment_llm_labeled_updated_{timestamp}.jsonl"
    )
    rows = cast(List[Dict[str, Any]], df_master.to_dict(orient="records"))
    write_jsonl(out_path, rows)
    print(f"Saved updated master JSONL: {out_path}")

    if callable(_set_latest_labeled_dataset):
        try:
            _set_latest_labeled_dataset(str(out_path))
        except Exception:
            pass

    return str(out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Merge human JSON labels into master dataset (JSON-first)"
    )
    p.add_argument(
        "--human_labels",
        help="Path to human-labeled JSON/JSONL (Label Studio export)",
    )
    p.add_argument(
        "--master_file",
        default=None,
        help="Path to master labeled dataset (defaults via registry or standard path)",
    )
    p.add_argument(
        "--llm_file",
        help="Path to LLM labeled dataset for training merge",
    )
    p.add_argument(
        "--output_file",
        help="Output path for merged training dataset",
    )
    p.add_argument(
        "--merge_training",
        action="store_true",
        help="Merge LLM and human datasets into combined training set",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Do not write output; preview only"
    )
    return p.parse_args()


def main():
    args = parse_args()

    if args.merge_training:
        if not args.llm_file or not args.human_labels:
            print("Error: --merge_training requires --llm_file and --human_labels")
            return
        merge_training_datasets(
            args.llm_file, args.human_labels, args.output_file, args.dry_run
        )
    else:
        if not args.human_labels:
            print("Error: --human_labels required for standard merge")
            return
        merge_human_labels(args.human_labels, args.master_file, args.dry_run)


if __name__ == "__main__":
    main()
