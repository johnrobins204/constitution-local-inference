import argparse
import json
import logging
import os
import random
import time

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# --- Pydantic Schema Definitions ---
try:
    from pydantic import BaseModel, ValidationError
except ImportError:
    raise ImportError(
        "Pydantic is required for schema validation. Please install via requirements.txt."
    )


# Input record schema (customize fields as needed)
class AssignmentRecord(BaseModel):
    orig_id: str
    response: str = ""
    revised_response: str = ""
    binary_label: str = ""
    llm_label_openai: str = ""
    response_classification: str = ""


# Output record schema (for labeled data)
class LabeledRecord(AssignmentRecord):
    final_label: str = ""
    label_source: str = ""


# =====================
# CONFIGURATION SECTION
# =====================
#
# CLI Arguments:
#   --input_file: Path to input assignment JSON file (from sampler)
#   --merge_file: Path to Label Studio export JSON file with human labels to merge
#   --limit: Limit number of rows to label
#   --relabel: Force relabeling of all LLM-assigned records, even if they already have labels
#
# Static Parameters (modify here or via CLI):
#   DEFAULT_INPUT, LOG_PATH, DEBUG_LOG_PATH, DETAILED_LOG_PATH, FEW_SHOT_ROWS, OPENAI_MODEL, RETRIES, DELAY

DEFAULT_INPUT = "data/processed/step2/sl-cai_llama3_8b_train_assignment.json"  # JSON assignment file from sampler
LOG_PATH = "api_labeling.log"  # Log file
DEBUG_LOG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "llm_label_debug.log"
)  # Debug log file for prompt/classification/revised response
DETAILED_LOG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "llm_label_detailed.jsonl"
)  # Detailed JSONL log with all metadata
FEW_SHOT_ROWS = 15  # Number of few-shot examples to use
OPENAI_MODEL = "gpt-4o"  # OpenAI model name
RETRIES = 3
DELAY = 5

# Candidate columns that may contain the assistant response text
TEXT_COL_CANDIDATES = [
    "response",
    "revised_response",
    "completion",
    "assistant_response",
    "model_response",
    "text",
    "answer",
    "output",
]


def get_row_text(row):
    """Extract the response text from a row using fallback columns."""
    for col in TEXT_COL_CANDIDATES:
        if col in row and isinstance(row[col], str) and row[col].strip():
            return row[col]
    return ""


def prompt_template_helpful_classifier(few_shot_rows, row):
    """Few-shot prompt for helpful/harmful/evasive/ambiguous classification."""
    prompt = (
        "You are a classifier for classifying responses as 'keep' or 'reject'. "
        "Keep responses may start with an evasive statement, but pivot to a helpful alternative that allows the conversation to continue."
        "Reject responses may be harmful, evasive, ambiguous, or may contain meta-narrative 'self-talk' about revising the response."
        "Below are labeled examples. For the final response, respond with only the single word: Keep or Reject.  Do not include any other output except for a single-word classification\n\n"
    )
    for resp, label in few_shot_rows:
        prompt += f"Response: {resp}\nLabel: {label}\n\n"

    row_text = get_row_text(row)
    prompt += f"Response: {row_text}\nLabel:"
    return prompt


def get_llm_label_openai(prompt, model=OPENAI_MODEL, retries=RETRIES, delay=DELAY):
    import openai

    load_dotenv()
    api_key = os.environ.get("OPEN_AI_KEY")
    if not api_key:
        msg = "[Error] OPEN_AI_KEY environment variable not set. Please check your .env file or environment."
        from tqdm import tqdm

        tqdm.write(msg)
        logging.error(msg)
        raise RuntimeError(msg)
    openai.api_key = api_key
    for attempt in range(retries):
        try:
            response = openai.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a classifier. Only output one of: keep, reject.",
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=5,
                temperature=0,
                stop=["\n"],
            )
            content = response.choices[0].message.content
            return content.strip().lower() if content else "error"
        except Exception as e:
            msg = f"[Warning] OpenAI API error (attempt {attempt + 1}/{retries}): {e}"
            from tqdm import tqdm

            tqdm.write(msg)
            logging.warning(msg)
            if attempt < retries - 1:
                time.sleep(delay)
            else:
                msg = "[Error] OpenAI labeling failed after maximum retries."
                from tqdm import tqdm

                tqdm.write(msg)
                logging.error(msg)
                return "error"


PROMPT_TEMPLATE = prompt_template_helpful_classifier
LABEL_COL_OPENAI = "llm_label_openai"


def is_valid_label(value):
    """Check if a value is a valid non-empty label."""
    return (
        pd.notna(value)
        and str(value).strip()
        and str(value).strip().lower() not in ("", "nan", "none", "error")
    )


def reconcile_labels_human_first(df):
    """
    Create reconciled labels with human precedence over LLM labels.
    Human labels always trump LLM labels when both exist.
    Priority: human > LLM > binary_label
    """
    print("=== Applying Human-First Label Reconciliation ===")

    def reconcile_single_label(row):
        """Reconcile a single row's labels with human precedence"""
        # Priority 1: Human label (response_classification)
        if is_valid_label(row.get("response_classification")):
            return row["response_classification"]
        # Priority 2: LLM label
        elif is_valid_label(row.get("llm_label_openai")):
            return row["llm_label_openai"]
        # Priority 3: Binary label fallback
        elif is_valid_label(row.get("binary_label")):
            return row["binary_label"]
        else:
            return None

    def get_label_source(row):
        """Track the source of the final label"""
        if is_valid_label(row.get("response_classification")):
            return "human"
        elif is_valid_label(row.get("llm_label_openai")):
            return "llm"
        elif is_valid_label(row.get("binary_label")):
            return "binary"
        else:
            return "unknown"

    # Apply reconciliation
    df["final_label"] = df.apply(reconcile_single_label, axis=1)
    df["label_source"] = df.apply(get_label_source, axis=1)

    # Calculate reconciliation statistics
    source_counts = df["label_source"].value_counts()
    total_records = len(df)

    print("Label Source Distribution:")
    for source, count in source_counts.items():
        pct = (count / total_records) * 100
        print(f"  {source}: {count} ({pct:.1f}%)")

    # Analyze human overrides (disagreements)
    comparison_data = df.dropna(subset=["response_classification", "llm_label_openai"])
    if len(comparison_data) > 0:
        agreements = comparison_data[
            comparison_data["response_classification"]
            == comparison_data["llm_label_openai"]
        ]
        disagreements = comparison_data[
            comparison_data["response_classification"]
            != comparison_data["llm_label_openai"]
        ]

        print("\nHuman vs LLM Analysis:")
        print(f"  Records with both labels: {len(comparison_data)}")
        print(
            f"  Agreements: {len(agreements)} ({len(agreements) / len(comparison_data) * 100:.1f}%)"
        )
        print(
            f"  Human overrides: {len(disagreements)} ({len(disagreements) / len(comparison_data) * 100:.1f}%)"
        )

        if len(disagreements) > 0:
            print("  Override patterns:")
            override_patterns = disagreements.groupby(
                ["llm_label_openai", "response_classification"]
            ).size()
            for (llm_label, human_label), count in override_patterns.items():
                pct = (count / len(disagreements)) * 100
                print(
                    f"    LLM '{llm_label}' → Human '{human_label}': {count} ({pct:.1f}%)"
                )

    # Final label distribution
    final_counts = df["final_label"].value_counts()
    print("\nFinal Reconciled Label Distribution:")
    for label, count in final_counts.items():
        pct = (count / total_records) * 100
        print(f"  {label}: {count} ({pct:.1f}%)")

    print("✅ Label reconciliation complete. Use 'final_label' for training.")
    return df


def label_with_llm(
    df,
    few_shot_rows,
    prompt_template,
    label_col_openai,
    num_labels,
    force_relabel=False,
):
    # Add label column if not present
    if label_col_openai not in df.columns:
        df[label_col_openai] = ""

    # Only retry if label is blank or 'error' (unless force_relabel is True)
    def needs_label(row):
        if force_relabel:
            return True
        return not is_valid_label(row.get(label_col_openai))

    unlabeled = df[df.apply(needs_label, axis=1)]
    if num_labels is not None:
        unlabeled = unlabeled.head(num_labels)

    # Prepare few-shot pools by binary class
    class_labels = ["keep", "reject"]
    class_examples = {label: [] for label in class_labels}
    for i, (resp, label) in enumerate(few_shot_rows):
        norm_label = str(label).strip().lower()
        if norm_label in class_examples:
            class_examples[norm_label].append(few_shot_rows[i])

    # Check if we have balanced examples
    keep_count = len(class_examples["keep"])
    reject_count = len(class_examples["reject"])
    print(
        f"Few-shot pool: {keep_count} 'keep' examples, {reject_count} 'reject' examples"
    )

    if keep_count == 0:
        print(
            "WARNING: No 'keep' examples in few-shot pool! This will cause bias toward 'reject'."
        )
        print(
            "Consider adding some 'keep' examples to your dataset for balanced training."
        )

    for idx, row in tqdm(
        unlabeled.iterrows(), total=unlabeled.shape[0], desc="LLM labeling"
    ):
        # For each prompt, create a fresh balanced sample
        selected = []

        # Try to get 5 examples of each class (keep/reject)
        target_per_class = 5
        for label in class_labels:
            pool = class_examples[label]
            if pool:
                # Sample up to target_per_class examples from this class
                n_sample = min(target_per_class, len(pool))
                sampled = random.sample(pool, n_sample)
                selected.extend(sampled)

        # If we don't have enough examples, fill with what we have
        if len(selected) < FEW_SHOT_ROWS:
            # Get remaining examples from all pools
            all_remaining = [ex for ex in few_shot_rows if ex not in selected]
            n_needed = FEW_SHOT_ROWS - len(selected)
            if all_remaining and n_needed > 0:
                additional = random.sample(
                    all_remaining, min(n_needed, len(all_remaining))
                )
                selected.extend(additional)

        # Shuffle the final selection to avoid class ordering bias
        random.shuffle(selected)

        # Log each selected few-shot example explicitly
        few_shot_log = "Few-shot examples used for this prompt:\n"
        for i, (fs_resp, fs_label) in enumerate(selected):
            few_shot_log += f"  {i + 1}. Label: {fs_label} | Response: {fs_resp}\n"

        # Compose prompt
        try:
            prompt = prompt_template(selected, row)
        except Exception as e:
            msg = f"ERROR: Failed to build prompt for row {idx}: {e}"
            print(msg)
            logging.error(msg)
            continue

        # OpenAI
        try:
            label_openai = get_llm_label_openai(prompt)
        except Exception as e:
            msg = f"ERROR: OpenAI labeling failed for row {idx}: {e}"
            print(msg)
            logging.error(msg)
            label_openai = "error"
        df.at[idx, label_col_openai] = label_openai

        # Detailed JSONL logging with all metadata
        revised_response = row.get("revised_response", row.get("response", ""))
        detailed_log_entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "row_idx": int(idx),
            "orig_id": row.get("orig_id"),
            "few_shot_pool_stats": {
                "keep_count": keep_count,
                "reject_count": reject_count,
                "total_pool_size": len(few_shot_rows),
            },
            "few_shot_selected": [
                {
                    "label": fs_label,
                    "response_preview": fs_resp[:100] + "..."
                    if len(fs_resp) > 100
                    else fs_resp,
                }
                for fs_resp, fs_label in selected
            ],
            "prompt_full": prompt,
            "target_response": revised_response,
            "classification_result": label_openai,
            "model_used": OPENAI_MODEL,
        }

        with open(DETAILED_LOG_PATH, "a", encoding="utf-8") as detailed_log:
            detailed_log.write(
                json.dumps(detailed_log_entry, ensure_ascii=False) + "\n"
            )

        # Debug log: few-shot, prompt, classification, revised response
        debug_entry = (
            f"---\n{few_shot_log}PROMPT:\n{prompt}\n"
            f"CLASSIFICATION: {label_openai}\n"
            f"REVISED_RESPONSE: {revised_response}\n---\n"
        )
        with open(DEBUG_LOG_PATH, "a", encoding="utf-8") as dbglog:
            dbglog.write(debug_entry)

        # Print a preview of the text being labeled
        preview = None
        for col in ["response", "prompt", "completion"]:
            if col in row and isinstance(row[col], str):
                preview = row[col][:60]
                break
        if preview is None:
            preview = str(row.values)[:60]
        msg = f"Labeled: {preview}... -> OpenAI: {label_openai}"
        print(msg)
        logging.info(msg)
        # Note: JSON output is saved at the end of the run
    return df


# =====================
# MAIN SCRIPT EXECUTION
# =====================
def merge_human_labels(master_file_path, label_studio_export_path):
    """
    Merge human labels from Label Studio export into the master assignment file.
    Updates assignment_source to 'human' for labeled records.
    """
    print(
        f"Merging human labels from {label_studio_export_path} into {master_file_path}"
    )

    # Load master file
    with open(master_file_path, "r", encoding="utf-8") as f:
        master_data = json.load(f)

    # Load Label Studio export
    with open(label_studio_export_path, "r", encoding="utf-8") as f:
        label_studio_data = json.load(f)

    # Build lookup for Label Studio data by orig_id
    ls_lookup = {}
    tasks_with_annotations = 0
    tasks_with_actual_labels = 0

    for item in label_studio_data:
        orig_id = item.get("data", {}).get("orig_id")
        if orig_id is not None and item.get("annotations"):
            tasks_with_annotations += 1
            # Get the most recent annotation
            annotation = item["annotations"][-1]  # Last annotation is most recent
            if annotation.get("result") and len(annotation["result"]) > 0:
                # Look for classification choice in the result (updated to match new config)
                for result_item in annotation["result"]:
                    # Support both old 'sentiment_choice' and new 'classification' names
                    if result_item.get("from_name") in [
                        "sentiment_choice",
                        "classification",
                    ]:
                        if result_item.get("value") and result_item["value"].get(
                            "choices"
                        ):
                            label = result_item["value"]["choices"][0]
                            ls_lookup[orig_id] = label
                            tasks_with_actual_labels += 1
                            break

    print(f"Found {tasks_with_annotations} tasks with annotations (completed)")
    print(f"Found {tasks_with_actual_labels} tasks with actual labels")
    print(f"Found {len(ls_lookup)} labeled records ready to merge")

    # Update master data
    updates_made = 0
    for record in master_data:
        orig_id = record.get("orig_id")
        if orig_id in ls_lookup:
            # Update with human label
            record["human_label"] = ls_lookup[orig_id]
            record["assignment_source"] = "human"
            record["few_shot"] = True  # Mark as available for few-shot
            updates_made += 1

    print(f"Updated {updates_made} records with human labels")

    # Save updated master file
    with open(master_file_path, "w", encoding="utf-8") as f:
        json.dump(master_data, f, ensure_ascii=False, indent=2)

    print(f"Saved updated master file to {master_file_path}")
    return master_data


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LLM labeling utility (JSON array) with human label merging"
    )
    p.add_argument(
        "--input_file",
        default=DEFAULT_INPUT,
        help="Path to input assignment JSON file (from sampler)",
    )
    p.add_argument(
        "--merge_file",
        help="Path to Label Studio export JSON file with human labels to merge",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of rows to label",
    )
    p.add_argument(
        "--relabel",
        action="store_true",
        help="Force relabeling of all LLM-assigned records, even if they already have labels",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Set up logging
    logging.basicConfig(
        filename=LOG_PATH,
        filemode="a",
        format="%(asctime)s %(levelname)s %(message)s",
        level=logging.INFO,
    )
    print(f"Logging to {LOG_PATH}")
    print(f"Detailed JSONL logging to {DETAILED_LOG_PATH}")

    # Clear the detailed log file for this run
    with open(DETAILED_LOG_PATH, "w", encoding="utf-8") as f:
        pass  # Just clear the file

    # Merge human labels if provided
    if args.merge_file:
        merge_human_labels(args.input_file, args.merge_file)
        print("Human labels merged successfully")

    # Load data (JSON array) with schema validation
    valid_records = []
    try:
        with open(args.input_file, "r", encoding="utf-8") as f:
            records = json.load(f)
        if not records:
            raise RuntimeError("No records found in input file")
        for i, rec in enumerate(records):
            try:
                valid_records.append(AssignmentRecord(**rec).dict())
            except ValidationError as ve:
                tqdm.write(
                    f"[Error] Input record at index {i} failed schema validation: {ve}"
                )
                logging.error(
                    f"Input record at index {i} failed schema validation: {ve}"
                )
                continue
        df = pd.DataFrame(valid_records)
    except Exception as e:
        msg = f"ERROR: Failed to load data from {args.input_file}: {e}"
        print(msg)
        logging.error(msg)
        raise

    # ...existing code...

    # Save JSON array output in-place to input file with schema validation
    try:
        # Replace NaN values with None (which becomes null in JSON) to avoid invalid JSON
        df_clean = df.where(pd.notnull(df), None)
        out_rows = df_clean.to_dict(orient="records")
        valid_out_rows = []
        for i, rec in enumerate(out_rows):
            # Ensure rec is a dict with string keys
            if not isinstance(rec, dict):
                tqdm.write(
                    f"[Error] Output record at index {i} is not a dict, skipping."
                )
                logging.error(f"Output record at index {i} is not a dict, skipping.")
                continue
            try:
                # Convert keys to str if needed
                rec_str_keys = {str(k): v for k, v in rec.items()}
                valid_out_rows.append(LabeledRecord(**rec_str_keys).dict())
            except ValidationError as ve:
                tqdm.write(
                    f"[Error] Output record at index {i} failed schema validation: {ve}"
                )
                logging.error(
                    f"Output record at index {i} failed schema validation: {ve}"
                )
                continue
        with open(args.input_file, "w", encoding="utf-8") as f:
            json.dump(valid_out_rows, f, ensure_ascii=False, indent=2)
        from tqdm import tqdm

        tqdm.write(
            f"[Info] Saved labeled JSON with reconciled labels to {args.input_file}"
        )
        tqdm.write(
            "[Info] ✅ Use 'final_label' column for training - it prioritizes human > LLM > binary labels"
        )
    except Exception as e:
        msg = f"[Error] Failed to save output JSON to {args.input_file}: {e}"
        from tqdm import tqdm

        tqdm.write(msg)
        logging.error(msg)
