"""
Sampling script for active learning workflow (prompt-level sampling):
- Sample N_HUMAN_PROMPTS prompts for initial human labeling (all iterations included).
- Sample N_LLM_PROMPTS prompts for LLM labeling (all iterations included).
- Mark remaining prompts for XGBoost/active learning.
- All iterations travel with their prompt - no iteration-level calculations.
"""

import json
import logging
import os
import random
from datetime import datetime

# Parameters (prompt-level sampling)
N_HUMAN_PROMPTS = 5  # Number of prompts for human labeling (all iterations included)
N_LLM_PROMPTS = 50  # Number of prompts for LLM labeling (all iterations included)
HOLDOUT_FRAC = 0.05  # 5% holdout
DATA_PATH = "data/processed/step1/sl-cai_llama3_8b_train.jsonl"

# Setup logging
os.makedirs("data/processed/step2", exist_ok=True)
log_filename = f"data/processed/step2/active_learning_assignment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler(),  # Also log to console
    ],
)
logger = logging.getLogger(__name__)

logger.info("=== Active Learning Assignment Script Started ===")
logger.info(
    f"Parameters: N_HUMAN_PROMPTS={N_HUMAN_PROMPTS}, N_LLM_PROMPTS={N_LLM_PROMPTS}, HOLDOUT_FRAC={HOLDOUT_FRAC}"
)
logger.info(f"Data source: {DATA_PATH}")
logger.info(f"Log file: {log_filename}")


# Load pool
logger.info("Loading data from source file...")
records = []
try:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    logger.info(f"Successfully loaded {len(records)} records from {DATA_PATH}")
except Exception as e:
    logger.error(f"Failed to load data from {DATA_PATH}: {e}")
    raise RuntimeError(f"Failed to load data: {e}")

random.seed(42)
logger.info("Random seed set to 42 for reproducibility")


# Group records by prompt (or prompt_index if available)
logger.info("Grouping records by prompt...")
prompt_to_records = {}
for i, rec in enumerate(records):
    data = rec.get("data", {})
    prompt_key = data.get("prompt_index", data.get("prompt", ""))
    if prompt_key not in prompt_to_records:
        prompt_to_records[prompt_key] = []
    prompt_to_records[prompt_key].append((i, rec))

all_prompts = list(prompt_to_records.keys())
random.shuffle(all_prompts)
logger.info(f"Grouped records into {len(all_prompts)} unique prompts")

# Sample prompts for each set (pure prompt-level sampling)
logger.info("Performing prompt-level sampling...")
n_prompts = len(all_prompts)
n_holdout_prompts = int(HOLDOUT_FRAC * n_prompts)
holdout_prompts = set(all_prompts[:n_holdout_prompts])
remaining_prompts = [p for p in all_prompts if p not in holdout_prompts]

logger.info(f"Total prompts: {n_prompts}")
logger.info(f"Holdout prompts: {n_holdout_prompts}")
logger.info(f"Available for sampling: {len(remaining_prompts)}")

print(f"Total prompts: {n_prompts}")
print(f"Holdout prompts: {n_holdout_prompts}")
print(f"Available for sampling: {len(remaining_prompts)}")

# Sample prompts directly (no estimation needed)
assignment_prompts_human = set(remaining_prompts[:N_HUMAN_PROMPTS])
assignment_prompts_llm = set(
    remaining_prompts[N_HUMAN_PROMPTS : N_HUMAN_PROMPTS + N_LLM_PROMPTS]
)
assignment_prompts = assignment_prompts_human | assignment_prompts_llm
scoring_prompts = set(remaining_prompts[N_HUMAN_PROMPTS + N_LLM_PROMPTS :])

logger.info(f"Sampled {len(assignment_prompts_human)} prompts for human labeling")
logger.info(f"Sampled {len(assignment_prompts_llm)} prompts for LLM labeling")
logger.info(f"Reserved {len(scoring_prompts)} prompts for active learning scoring")

print(
    f"Human labeling prompts: {len(assignment_prompts_human)} (all iterations included)"
)
print(f"LLM labeling prompts: {len(assignment_prompts_llm)} (all iterations included)")
print(f"Scoring prompts: {len(scoring_prompts)} (remaining for active learning)")


# Write holdout set (all iterations per prompt) as JSON array
logger.info("Creating holdout dataset...")
holdout_path = "data/processed/step2/sl-cai_llama3_8b_train_holdout.json"
holdout_records = []
for p in holdout_prompts:
    for idx, rec in prompt_to_records[p]:
        holdout_records.append(rec)

logger.info(f"Writing {len(holdout_records)} holdout records to {holdout_path}")
with open(holdout_path, "w", encoding="utf-8") as f:
    json.dump(holdout_records, f, ensure_ascii=False, indent=2)
logger.info("Holdout set successfully saved")
print(f"Holdout set saved to {holdout_path} ({len(holdout_records)} records)")

# Build assignment set (all iterations per prompt)
logger.info("Building assignment dataset...")
assignment_rows = []
human_count = 0
llm_count = 0

for p in assignment_prompts:
    # Determine if this prompt is for human or LLM labeling
    is_human_prompt = p in assignment_prompts_human

    for idx, rec in prompt_to_records[p]:
        data = rec.get("data", {})

        # Set assignment source (this is the only "labeling" - assignment to human vs LLM)
        if is_human_prompt:
            assignment_source = "human"
            human_count += 1
        else:
            assignment_source = "llm"
            llm_count += 1

        row = {
            "orig_id": rec.get("id", idx),
            "record_id": idx,
            "prompt": data.get("prompt", ""),
            "initial_response": data.get("initial_response", ""),
            "critique_prompt": data.get("critique_prompt", ""),
            "critique": data.get("critique", ""),
            "revision_prompt": data.get("revision_prompt", ""),
            "revised_response": data.get("revised_response", ""),
            "assignment_source": assignment_source,
        }
        assignment_rows.append(row)


# Save assignment set as JSON array
logger.info(
    f"Saving assignment dataset with {len(assignment_rows)} records ({human_count} human, {llm_count} LLM)"
)
assignment_path = "data/processed/step2/sl-cai_llama3_8b_train_assignment.json"
with open(assignment_path, "w", encoding="utf-8") as f:
    json.dump(assignment_rows, f, ensure_ascii=False, indent=2)
logger.info(f"Assignment file successfully saved to {assignment_path}")
print(f"Assignment file saved to {assignment_path} ({len(assignment_rows)} records)")
print(f"  - Human labeling: {human_count} records")
print(f"  - LLM labeling: {llm_count} records")


# Scoring set: all iterations per remaining prompt as JSON array
logger.info("Creating scoring dataset...")
scoring_path = "data/processed/step2/sl-cai_llama3_8b_train_scoring.json"
scoring_records = []
for p in scoring_prompts:
    for idx, rec in prompt_to_records[p]:
        scoring_records.append(rec)

logger.info(f"Writing {len(scoring_records)} scoring records to {scoring_path}")
with open(scoring_path, "w", encoding="utf-8") as f:
    json.dump(scoring_records, f, ensure_ascii=False, indent=2)
logger.info("Scoring set successfully saved")
print(f"Scoring set saved to {scoring_path} ({len(scoring_records)} records)")

# Print summary
logger.info("=== Final Summary ===")
logger.info(f"Human labeling prompts: {len(assignment_prompts_human)}")
logger.info(f"LLM labeling prompts: {len(assignment_prompts_llm)}")
logger.info(f"Holdout prompts: {len(holdout_prompts)}")
logger.info(f"Scoring prompts: {len(scoring_prompts)}")
logger.info(f"Total prompts: {len(all_prompts)}")
logger.info("=== Active Learning Assignment Script Completed Successfully ===")

print("\nAssignment summary:")
print(f"Human labeling prompts: {len(assignment_prompts_human)}")
print(f"LLM labeling prompts: {len(assignment_prompts_llm)}")
print(f"Holdout prompts: {len(holdout_prompts)}")
print(f"Scoring prompts: {len(scoring_prompts)}")
print(f"Total prompts: {len(all_prompts)}")
