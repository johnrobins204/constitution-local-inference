#!/usr/bin/env python3
"""
Merge human-labeled JSON/JSONL (e.g., Label Studio export) into the train_assignment dataset.

Features:
- Accepts --human_labels pointing to Label Studio JSON/JSONL
- Accepts --train_assignment pointing to the assignment dataset to update
- Preserves label source: 'human' for human labels, 'llm' for LLM labels
- Joins by row_key (computed from revised_response)
- Writes a timestamped JSON backup and updates the assignment file
- Optional --dry-run to preview merges without writing
"""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, cast

import pandas as pd

# Attempt robust imports regardless of execution context
try:
    from archive.registry_utils import (
        get_latest_labeled_dataset as _get_latest_labeled_dataset,
    )
    from archive.registry_utils import (
        set_latest_labeled_dataset as _set_latest_labeled_dataset,
    )
except Exception:
    try:
        from archive.registry_utils import (
            get_latest_labeled_dataset as _get_latest_labeled_dataset,
        )
        from archive.registry_utils import (
            set_latest_labeled_dataset as _set_latest_labeled_dataset,
        )
    except Exception:
        _get_latest_labeled_dataset = None
        _set_latest_labeled_dataset = None

try:
    from phase1.json_io import compute_row_key, read_records
except Exception:
    from json_io import compute_row_key, read_records


DATA_DIR = Path("data/processed")
# Use our canonical files by default

DEFAULT_ASSIGNMENT_JSON = Path(
    "data/processed/step2/sl-cai_llama3_8b_train_assignment.json"
)


SENTENCE_COL = "revised_response"
LABEL_COL = "response_classification"
LABEL_SOURCE_COL = "assignment_source"
RECORD_ID_COL = "record_id"
ROW_KEY_COL = "row_key"
ANNOTATOR_COL = "annotator_id"


def normalize_label(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ["keep", "reject"]:
        return s
    return None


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


def resolve_assignment_path(assignment_file: Optional[str]) -> Path:
    if assignment_file:
        return Path(assignment_file)
    if DEFAULT_ASSIGNMENT_JSON.exists():
        print(f"Using canonical assignment file: {DEFAULT_ASSIGNMENT_JSON}")
        return DEFAULT_ASSIGNMENT_JSON
    print(f"Assignment file not found, using: {DEFAULT_ASSIGNMENT_JSON}")
    return DEFAULT_ASSIGNMENT_JSON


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
        label = normalize_label(rec.get(LABEL_COL, ""))
        timestamp = rec.get("human_labeled_timestamp")
        if label in ["keep", "reject"] and timestamp and str(timestamp) != "nan":
            rec[LABEL_COL] = label
            human_labeled.append(rec)

    print(f"Found {len(human_labeled)} human labeled records")

    # Combine datasets
    combined_data = []

    # Add all LLM records (map llm_label_openai to response_classification)
    for rec in llm_data:
        rec_copy = rec.copy()
        # Map LLM label to binary field
        if "llm_label_openai" in rec_copy and not rec_copy.get(LABEL_COL):
            llm_label = rec_copy.get("llm_label_openai")
            normalized_label = normalize_label(llm_label)
            if normalized_label in ["keep", "reject"]:
                rec_copy[LABEL_COL] = normalized_label
        # Ensure only binary labels
        if rec_copy.get(LABEL_COL) in ["keep", "reject"]:
            combined_data.append(rec_copy)

    # Add human labeled records
    for rec in human_labeled:
        if rec.get(LABEL_COL) in ["keep", "reject"]:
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

    # Write combined dataset as standard JSON array
    import json

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(combined_data, f, ensure_ascii=False, indent=2)
    print(f"Combined training dataset written to: {output_file}")

    return output_file


def merge_human_labels(
    human_file: str, assignment_file: Optional[str], dry_run: bool
) -> Optional[str]:
    # Load inputs
    human_records = read_records(human_file)
    if not human_records:
        print(f"No records found in human_labels file: {human_file}")
        return None

    assignment_path = resolve_assignment_path(assignment_file)
    assignment_records = read_records(assignment_path)
    if not assignment_records:
        print(f"No records found in assignment dataset: {assignment_path}")
        return None

    print(f"Total records in assignment before merge: {len(assignment_records)}")

    df_assign = pd.DataFrame(assignment_records)
    ensure_keys(df_assign)

    # Build index for join by row_key
    key_col = ROW_KEY_COL
    index = {}
    for i, row in df_assign.iterrows():
        key = str(row[key_col]) if key_col in row and pd.notna(row[key_col]) else None
        if key:
            index[key] = i

    applied = 0
    seen = 0

    for rec in human_records:
        seen += 1
        data = rec.get("data") or {}
        key_val = data.get(ROW_KEY_COL)
        if not key_val:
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

        # Always mark source as 'human' for these labels
        if key_val in index:
            ridx = index[key_val]
            df_assign.at[ridx, LABEL_COL] = label
            df_assign.at[ridx, LABEL_SOURCE_COL] = "human"
            df_assign.at[ridx, "human_labeled_timestamp"] = datetime.now().isoformat()
            if annotator and ANNOTATOR_COL in df_assign.columns:
                df_assign.at[ridx, ANNOTATOR_COL] = annotator
            applied += 1

    print(f"Human records scanned: {seen} | Applied: {applied} (updated: {applied})")
    print(f"Total records in assignment after merge: {len(df_assign)}")

    if applied == 0:
        print("No labels applied. Nothing to save.")
        return None

    if dry_run:
        print("✅ Dry-run completed: would apply changes shown above.")
        return "dry-run-success"

    # Save updated assignment file and create a timestamped backup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = (
        DATA_DIR / f"sl-cai_llama3_8b_train_assignment_backup_{timestamp}.json"
    )

    # Replace NaN values with None (which becomes null in JSON) to avoid invalid JSON
    df_clean = df_assign.where(pd.notnull(df_assign), None)
    rows = cast(List[Dict[str, Any]], df_clean.to_dict(orient="records"))

    import json

    with open(backup_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"Created backup: {backup_path}")

    with open(assignment_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"Updated assignment file: {assignment_path}")

    # Remove successfully labeled records from scoring file
    scoring_file = Path("data/processed/step2/sl-cai_llama3_8b_train_scoring.json")
    if scoring_file.exists() and applied > 0:
        try:
            scoring_records = read_records(scoring_file)
            print(f"Original scoring file size: {len(scoring_records)}")

            # Get row keys of successfully labeled records
            labeled_keys = set()
            for _, row in df_assign.iterrows():
                if row.get(LABEL_SOURCE_COL) == "human" and row.get(
                    "human_labeled_timestamp"
                ):
                    labeled_keys.add(str(row.get(ROW_KEY_COL, "")))

            # Remove labeled records from scoring file
            updated_scoring = []
            removed_count = 0
            for record in scoring_records:
                # Compute row key for this record
                record_key = record.get(ROW_KEY_COL)
                if not record_key and "revised_response" in record.get("data", {}):
                    record_key = compute_row_key(
                        str(record["data"]["revised_response"])
                    )
                elif not record_key and "revised_response" in record:
                    record_key = compute_row_key(str(record["revised_response"]))

                if str(record_key) not in labeled_keys:
                    updated_scoring.append(record)
                else:
                    removed_count += 1

            # Save updated scoring file
            import json

            with open(scoring_file, "w", encoding="utf-8") as f:
                json.dump(updated_scoring, f, ensure_ascii=False, indent=2)

            print(f"Removed {removed_count} labeled records from scoring file")
            print(f"Updated scoring file size: {len(updated_scoring)}")

        except Exception as e:
            print(f"Warning: Could not update scoring file: {e}")

    return str(assignment_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Merge human labels from Label Studio into train_assignment dataset"
    )
    p.add_argument(
        "--human_labels",
        required=True,
        help="Path to Label Studio export JSON file (REQUIRED)",
    )
    p.add_argument(
        "--train_assignment",
        default=None,
        help="Path to assignment dataset to update (optional - defaults to canonical assignment file)",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="Do not write output; preview only"
    )
    return p.parse_args()


def main():
    args = parse_args()

    print("=== Merging Label Studio Export into Assignment Dataset ===")
    print(f"Label Studio file: {args.human_labels}")

    result = merge_human_labels(args.human_labels, args.train_assignment, args.dry_run)

    if result:
        print("✅ Merge completed successfully!")
        print("📊 Next step: Run training with: python phase1/4-embed_and_train.py")
    elif result == "dry-run-success":
        print("✅ Dry-run completed successfully!")
        print("📊 Run without --dry-run to apply changes")
    else:
        print("❌ Merge failed or no changes applied")


if __name__ == "__main__":
    main()
