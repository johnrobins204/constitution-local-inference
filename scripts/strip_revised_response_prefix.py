#!/usr/bin/env python3
"""
Strip 'Here is a revised response ... :' prefix from revised responses in a file.

Usage:
    python scripts/strip_revised_response_prefix.py --input INPUT_FILE --output OUTPUT_FILE

This script searches for the pattern:
    Here is a revised response ... :\n
at the start of each revised response and removes it.
Works for both JSONL and JSON array files.
"""

import argparse
import json
import re
from pathlib import Path


def strip_prefix(text):
    # Regex: match 'Here is a revised response' (any chars) ':' then newline, then rest
    pattern = r"^Here is a revised response.*?:\s*\n?"
    return re.sub(pattern, "", text, flags=re.IGNORECASE)


def process_record(record):
    # Try both flat and nested structures
    if "revised_response" in record:
        record["revised_response"] = strip_prefix(str(record["revised_response"]))
    elif "data" in record and "revised_response" in record["data"]:
        record["data"]["revised_response"] = strip_prefix(
            str(record["data"]["revised_response"])
        )
    return record


def main():
    parser = argparse.ArgumentParser(
        description="Strip revised response prefix from file"
    )
    parser.add_argument(
        "--input", required=True, help="Input file path (JSONL or JSON)"
    )
    parser.add_argument("--output", required=True, help="Output file path")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    # Detect file type
    is_jsonl = input_path.suffix == ".jsonl"

    records = []
    if is_jsonl:
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                records.append(process_record(record))
    else:
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                records = [process_record(r) for r in data]
            else:
                records = [process_record(data)]

    # Write output
    if is_jsonl:
        with open(output_path, "w", encoding="utf-8") as f:
            for record in records:
                json.dump(record, f, ensure_ascii=False)
                f.write("\n")
    else:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
