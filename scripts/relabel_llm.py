import json
import sys

import pandas as pd


def relabel_assignment_source(input_path, output_path=None):
    with open(input_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    df = pd.DataFrame(records)
    # Relabel assignment_source to 'llm' if response_classification is missing/empty/NaN
    mask = df["response_classification"].isnull() | df[
        "response_classification"
    ].astype(str).str.strip().eq("")
    df.loc[mask, "assignment_source"] = "llm"
    out_path = output_path or input_path
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, ensure_ascii=False, indent=2)
    print(f"Updated file written to: {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python relabel_llm.py <input_json> [output_json]")
        sys.exit(1)
    relabel_assignment_source(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
