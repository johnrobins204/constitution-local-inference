#!/usr/bin/env python3
"""
Fix JSON file for Label Studio import by replacing NaN values with null
"""

import argparse
import json

import pandas as pd


def fix_json_for_label_studio(input_file, output_file=None):
    """
    Fix JSON file for Label Studio import by:
    1. Replacing NaN values with null
    2. Ensuring proper JSON formatting
    """

    if output_file is None:
        output_file = input_file.replace(".json", "_fixed.json")

    print(f"Reading {input_file}...")

    # Read the JSON file
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"JSON decode error: {e}")
        # Try reading as pandas and fixing
        print("Attempting to fix using pandas...")
        df = pd.read_json(input_file)
        # Convert NaN to None (which becomes null in JSON)
        df = df.where(pd.notnull(df), None)
        data = df.to_dict("records")

    print(f"Processing {len(data)} records...")

    # Fix any remaining NaN values recursively
    def fix_nan_values(obj):
        if isinstance(obj, dict):
            return {k: fix_nan_values(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [fix_nan_values(item) for item in obj]
        elif pd.isna(obj):
            return None
        else:
            return obj

    fixed_data = fix_nan_values(data)

    print(f"Writing fixed JSON to {output_file}...")

    # Write the fixed JSON
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(fixed_data, f, indent=2, ensure_ascii=False)

    print(f"Fixed JSON saved to {output_file}")
    return output_file


def main():
    parser = argparse.ArgumentParser(
        description="Fix JSON file for Label Studio import"
    )
    parser.add_argument("input_file", help="Input JSON file to fix")
    parser.add_argument("-o", "--output", help="Output file path (optional)")

    args = parser.parse_args()

    fixed_file = fix_json_for_label_studio(args.input_file, args.output)
    print(f"\nTo import into Label Studio, use: {fixed_file}")


if __name__ == "__main__":
    main()
