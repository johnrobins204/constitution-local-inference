# Sentence Extraction Error Analysis Bootstrap
#
# This script loads the offset debug log and provides tools to:
# - Summarize error types and frequency
# - Visualize error patterns
# - Output samples for manual review
# - Suggest rule improvements

import datetime
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# Load the debug log
log_path = "data/processed/sentences_offset_debug.csv"
df = pd.read_csv(log_path)

# --- Quantitative Error Analysis & Summary ---

metrics_log_path = "error_analysis_metrics.log"
metrics_lines = []
metrics_lines.append(f"\n--- Quantitative Error Analysis ({datetime.datetime.now().isoformat()}) ---")

# Error type frequency
if "error_type" in df.columns:
    error_type_counts = df["error_type"].value_counts()
    metrics_lines.append("Most frequent error types:")
    metrics_lines.append(str(error_type_counts.head(10)))
    print("Most frequent error types:")
    print(error_type_counts.head(10))
else:
    metrics_lines.append("No 'error_type' column found. Skipping error type frequency analysis.")
    print("No 'error_type' column found. Skipping error type frequency analysis.")

# Error rate by section/paragraph
if "section_id" in df.columns and "paragraph_id" in df.columns:
    error_counts = df.groupby(["section_id", "paragraph_id"]).size().reset_index(name="error_count")
    metrics_lines.append("\nError count by section and paragraph (top 10):")
    metrics_lines.append(str(error_counts.sort_values("error_count", ascending=False).head(10)))
    metrics_lines.append("\nError count by section and paragraph (first 5):")
    metrics_lines.append(str(error_counts.head()))
    print("\nError count by section and paragraph (top 10):")
    print(error_counts.sort_values("error_count", ascending=False).head(10))
    print("\nError count by section and paragraph (first 5):")
    print(error_counts.head())
else:
    metrics_lines.append("No section/paragraph columns found. Skipping error rate by section/paragraph.")
    print("No section/paragraph columns found. Skipping error rate by section/paragraph.")

# Error length distribution
if "sentence" in df.columns:
    df["sent_len"] = df["sentence"].astype(str).str.len()
    metrics_lines.append("\nSentence length stats (all errors):")
    metrics_lines.append(str(df["sent_len"].describe()))
    print("\nSentence length stats (all errors):")
    print(df["sent_len"].describe())
else:
    metrics_lines.append("No 'sentence' column found. Skipping sentence length stats.")
    print("No 'sentence' column found. Skipping sentence length stats.")

# Error summary
metrics_lines.append(f"\nTotal errors: {len(df)}")
print(f"\nTotal errors: {len(df)}")

# Write metrics to log file (append mode)
with open(metrics_log_path, "a", encoding="utf-8") as logf:
    for line in metrics_lines:
        logf.write(str(line) + "\n")

# 3. Visualize error distribution by section/paragraph
plt.figure(figsize=(10, 4))
sns.histplot(df["sent_len"], bins=30, kde=True)
plt.title("Distribution of Sentence Lengths (Errors)")
plt.xlabel("Sentence Length")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# 4. Show most frequent error substrings (truncation, boundary issues)
def show_samples(n=5):
    print("\n--- Sample Error Cases ---")
    for i, row in df.sample(n=min(n, len(df))).iterrows():
        print(
            f"Line {row['line_num']} | Section {row['section_id']} | Para {row['paragraph_id']}"
        )
        print(f"Sentence:   {row['sentence']}")
        print(f"Para_sub:   {row['para_sub']}")
        print(f"Offsets:    [{row['start_char']}:{row['end_char']}]")
        print(
            f"Parent para (excerpt): ...{row['parent_paragraph'][max(0, row['start_char'] - 40) : row['end_char'] + 40]}..."
        )
        print("-" * 60)


show_samples(5)

# 5. Suggest next steps
print("\n--- Suggestions ---")
print(
    "- Review above samples for common patterns (e.g., truncation, bullet/markdown confusion, off-by-one errors).\n"
    "- If many errors are at the start/end of bullets or markdown, refine your regex/rule-based SBD.\n"
    "- If errors are due to normalization, consider mapping offsets from normalized to original text.\n"
    "- For persistent errors, consider labeling a set and training a classifier to predict/correct boundaries."
)
