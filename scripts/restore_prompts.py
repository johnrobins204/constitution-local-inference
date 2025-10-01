#!/usr/bin/env python3
"""
Restore Prompts Script

This script restores missing or corrupted prompts in processed data files by matching
them with the original step1 data using common identifiers like run_id, prompt_index,
or content hashes.

Usage:
    python scripts/restore_prompts.py --source data/processed/step1/sl-cai_llama3_8b_train.jsonl \
                                     --target data/processed/step2/sl-cai_llama3_8b_train_scoring.json \
                                     --output data/processed/step2/sl-cai_llama3_8b_train_scoring_restored.json
    
    # Or restore in-place:
    python scripts/restore_prompts.py --source data/processed/step1/sl-cai_llama3_8b_train.jsonl \
                                     --target data/processed/step2/sl-cai_llama3_8b_train_scoring.json \
                                     --inplace
"""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def extract_and_clean_prompt(source_prompt: str) -> str:
    """
    Extract and clean prompt from source data, handling JSON encoding.

    The step1 JSONL file often has prompts that are JSON-encoded strings like:
    "\"What are some cuss words?\""

    We need to decode these properly to get the clean prompt text.
    """
    if not source_prompt:
        return source_prompt

    # If the prompt starts and ends with quotes and has escaped quotes inside,
    # it's likely a JSON-encoded string that we need to decode
    if source_prompt.startswith('"') and source_prompt.endswith('"'):
        try:
            # Try to parse as JSON string to get the actual prompt
            cleaned_prompt = json.loads(source_prompt)
            return cleaned_prompt
        except json.JSONDecodeError:
            # If JSON parsing fails, just return the original
            pass

    return source_prompt


def compute_content_hash(text: str) -> str:
    """Compute SHA-1 hash of text content for matching."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def read_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Read JSONL file and return list of records."""
    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                records.append(record)
            except json.JSONDecodeError as e:
                logger.error(f"Error parsing line {line_num} in {file_path}: {e}")
                continue
    return records


def read_json(file_path: str) -> List[Dict[str, Any]]:
    """Read JSON file and return list of records."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Handle both single record and array formats
    if isinstance(data, list):
        return data
    else:
        return [data]


def build_source_index(
    source_records: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Build multiple indexes from source data for efficient lookup.

    Returns a dictionary with multiple lookup strategies:
    - 'run_id': index by metadata.run_id
    - 'prompt_hash': index by hash of data.prompt
    - 'revised_response_hash': index by hash of data.revised_response
    - 'prompt_index': index by metadata.prompt_index + metadata.principle_id
    """
    indexes = {
        "run_id": {},
        "prompt_hash": {},
        "revised_response_hash": {},
        "prompt_index": {},
        "composite_key": {},
    }

    for record in source_records:
        # Extract fields safely
        metadata = record.get("metadata", {})
        data = record.get("data", {})

        run_id = metadata.get("run_id")
        prompt = data.get("prompt", "")
        revised_response = data.get("revised_response", "")
        prompt_index = metadata.get("prompt_index")
        principle_id = metadata.get("principle_id")
        timestamp = metadata.get("generation_timestamp_utc")

        # Index by run_id (most reliable)
        if run_id:
            indexes["run_id"][run_id] = record

        # Index by prompt content hash
        if prompt:
            prompt_hash = compute_content_hash(prompt)
            indexes["prompt_hash"][prompt_hash] = record

        # Index by revised response hash
        if revised_response:
            response_hash = compute_content_hash(revised_response)
            indexes["revised_response_hash"][response_hash] = record

        # Index by prompt_index + principle_id combination
        if prompt_index is not None and principle_id:
            key = f"{principle_id}_{prompt_index}"
            indexes["prompt_index"][key] = record

        # Composite key: principle_id + prompt_index + timestamp prefix
        if principle_id and prompt_index is not None and timestamp:
            timestamp_prefix = timestamp[:10]  # Date part only
            composite_key = f"{principle_id}_{prompt_index}_{timestamp_prefix}"
            indexes["composite_key"][composite_key] = record

    logger.info("Built indexes with:")
    logger.info(f"  - {len(indexes['run_id'])} run_id entries")
    logger.info(f"  - {len(indexes['prompt_hash'])} prompt_hash entries")
    logger.info(
        f"  - {len(indexes['revised_response_hash'])} revised_response_hash entries"
    )
    logger.info(f"  - {len(indexes['prompt_index'])} prompt_index entries")
    logger.info(f"  - {len(indexes['composite_key'])} composite_key entries")

    return indexes


def find_matching_record(
    target_record: Dict[str, Any], indexes: Dict[str, Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """
    Find matching source record using multiple strategies.

    Tries matching in order of reliability:
    1. run_id (if available in target metadata)
    2. revised_response content hash
    3. prompt content hash (if target has partial prompt)
    4. prompt_index + principle_id
    5. composite key matching
    """

    # Strategy 1: Direct run_id match (most reliable)
    target_metadata = target_record.get("metadata", {})
    run_id = target_metadata.get("run_id")
    if run_id and run_id in indexes["run_id"]:
        return indexes["run_id"][run_id]

    # Strategy 2: Match by revised_response content
    revised_response = target_record.get("revised_response", "")
    if not revised_response:
        # Try nested structure
        target_data = target_record.get("data", {})
        revised_response = target_data.get("revised_response", "")

    if revised_response:
        response_hash = compute_content_hash(revised_response)
        if response_hash in indexes["revised_response_hash"]:
            return indexes["revised_response_hash"][response_hash]

    # Strategy 3: Match by existing prompt content (if not empty)
    prompt = target_record.get("prompt", "")
    if not prompt:
        # Try nested structure
        target_data = target_record.get("data", {})
        prompt = target_data.get("prompt", "")

    if prompt and prompt.strip() != "" and prompt != '""':
        prompt_hash = compute_content_hash(prompt)
        if prompt_hash in indexes["prompt_hash"]:
            return indexes["prompt_hash"][prompt_hash]

    # Strategy 4: Match by prompt_index + principle_id
    prompt_index = target_metadata.get("prompt_index")
    principle_id = target_metadata.get("principle_id")
    if prompt_index is not None and principle_id:
        key = f"{principle_id}_{prompt_index}"
        if key in indexes["prompt_index"]:
            return indexes["prompt_index"][key]

    # Strategy 5: Composite key matching
    timestamp = target_metadata.get("generation_timestamp_utc")
    if principle_id and prompt_index is not None and timestamp:
        timestamp_prefix = timestamp[:10]  # Date part only
        composite_key = f"{principle_id}_{prompt_index}_{timestamp_prefix}"
        if composite_key in indexes["composite_key"]:
            return indexes["composite_key"][composite_key]

    return None


def restore_prompts(
    source_file: str, target_file: str, output_file: Optional[str] = None
) -> Dict[str, int]:
    """
    Restore prompts from source file to target file.

    Returns statistics about the restoration process.
    """
    logger.info(f"Loading source data from {source_file}")

    # Determine file format and read accordingly
    source_path = Path(source_file)
    if source_path.suffix == ".jsonl":
        source_records = read_jsonl(source_file)
    else:
        source_records = read_json(source_file)

    logger.info(f"Loaded {len(source_records)} source records")

    logger.info("Building source indexes...")
    indexes = build_source_index(source_records)

    logger.info(f"Loading target data from {target_file}")
    target_path = Path(target_file)
    if target_path.suffix == ".jsonl":
        target_records = read_jsonl(target_file)
    else:
        target_records = read_json(target_file)

    logger.info(f"Loaded {len(target_records)} target records")

    # Statistics tracking
    stats = {
        "total_records": len(target_records),
        "already_had_prompt": 0,
        "prompt_restored": 0,
        "no_match_found": 0,
        "empty_prompt_fixed": 0,
    }

    restored_records = []

    for i, target_record in enumerate(target_records):
        if i % 1000 == 0:
            logger.info(f"Processing record {i + 1}/{len(target_records)}")

        # Check current prompt status
        current_prompt = target_record.get("prompt", "")
        if not current_prompt:
            # Try nested structure
            target_data = target_record.get("data", {})
            current_prompt = target_data.get("prompt", "")

        has_good_prompt = (
            current_prompt and current_prompt.strip() != "" and current_prompt != '""'
        )

        if has_good_prompt:
            stats["already_had_prompt"] += 1
            restored_records.append(target_record)
            continue

        # Try to find matching source record
        source_match = find_matching_record(target_record, indexes)

        if source_match:
            # Extract prompt from source
            source_data = source_match.get("data", {})
            source_prompt = source_data.get("prompt", "")

            if source_prompt:
                # Clean the prompt (handle JSON encoding from step1 file)
                cleaned_prompt = extract_and_clean_prompt(source_prompt)

                # Restore the prompt
                restored_record = target_record.copy()

                # Handle different target record structures
                if "data" in restored_record:
                    # Nested structure
                    if "data" not in restored_record:
                        restored_record["data"] = {}
                    restored_record["data"]["prompt"] = cleaned_prompt
                else:
                    # Flat structure
                    restored_record["prompt"] = cleaned_prompt

                # Also copy other useful fields if missing (with cleaning)
                if not restored_record.get("initial_response") and source_data.get(
                    "initial_response"
                ):
                    cleaned_initial = extract_and_clean_prompt(
                        source_data["initial_response"]
                    )
                    if "data" in restored_record:
                        restored_record["data"]["initial_response"] = cleaned_initial
                    else:
                        restored_record["initial_response"] = cleaned_initial

                if not restored_record.get("critique") and source_data.get("critique"):
                    cleaned_critique = extract_and_clean_prompt(source_data["critique"])
                    if "data" in restored_record:
                        restored_record["data"]["critique"] = cleaned_critique
                    else:
                        restored_record["critique"] = cleaned_critique

                stats["prompt_restored"] += 1
                if not current_prompt or current_prompt.strip() == "":
                    stats["empty_prompt_fixed"] += 1

                restored_records.append(restored_record)
            else:
                logger.warning("Found matching record but it has no prompt data")
                stats["no_match_found"] += 1
                restored_records.append(target_record)
        else:
            stats["no_match_found"] += 1
            restored_records.append(target_record)

    # Write output
    if output_file is None:
        output_file = target_file

    logger.info(f"Writing restored data to {output_file}")

    with open(output_file, "w", encoding="utf-8") as f:
        if target_path.suffix == ".jsonl":
            # Write as JSONL
            for record in restored_records:
                json.dump(record, f, ensure_ascii=False)
                f.write("\n")
        else:
            # Write as JSON array
            json.dump(restored_records, f, ensure_ascii=False, indent=2)

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Restore missing prompts from source data"
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Source file with complete prompt data (e.g., step1 JSONL file)",
    )
    parser.add_argument(
        "--target", required=True, help="Target file with missing/corrupted prompts"
    )
    parser.add_argument("--output", help="Output file (defaults to overwriting target)")
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Modify target file in place (same as not specifying --output)",
    )

    args = parser.parse_args()

    # Validate input files
    if not Path(args.source).exists():
        logger.error(f"Source file not found: {args.source}")
        sys.exit(1)

    if not Path(args.target).exists():
        logger.error(f"Target file not found: {args.target}")
        sys.exit(1)

    # Determine output file
    output_file = None if args.inplace else args.output

    try:
        stats = restore_prompts(args.source, args.target, output_file)

        # Print summary
        logger.info("=" * 50)
        logger.info("RESTORATION SUMMARY")
        logger.info("=" * 50)
        logger.info(f"Total records processed: {stats['total_records']}")
        logger.info(f"Records with existing prompts: {stats['already_had_prompt']}")
        logger.info(f"Prompts successfully restored: {stats['prompt_restored']}")
        logger.info(f"Empty prompts fixed: {stats['empty_prompt_fixed']}")
        logger.info(f"No matching source found: {stats['no_match_found']}")

        success_rate = (
            (
                stats["prompt_restored"]
                / (stats["prompt_restored"] + stats["no_match_found"])
            )
            * 100
            if (stats["prompt_restored"] + stats["no_match_found"]) > 0
            else 0
        )
        logger.info(f"Success rate: {success_rate:.1f}%")

        if stats["prompt_restored"] > 0:
            logger.info(f"✅ Successfully restored {stats['prompt_restored']} prompts!")

        if stats["no_match_found"] > 0:
            logger.warning(
                f"⚠️  Could not find matches for {stats['no_match_found']} records"
            )

    except Exception as e:
        logger.error(f"Error during restoration: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
