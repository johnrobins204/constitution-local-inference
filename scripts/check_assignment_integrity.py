import json
from collections import defaultdict

ASSIGNMENT_PATH = "data/processed/step1/sl-cai_llama3_8b_train_assignment.json"
POOL_PATH = "data/processed/step1/sl-cai_llama3_8b_train.jsonl"

# Load assignment file
with open(ASSIGNMENT_PATH, "r", encoding="utf-8") as f:
    assignment = json.load(f)

# Load full pool
pool_keys = set()
with open(POOL_PATH, "r", encoding="utf-8") as f:
    for line in f:
        try:
            rec = json.loads(line)
            pool_keys.add(str(rec.get("id", rec.get("record_id"))))
        except Exception:
            continue

# Integrity checks
missing_label = []
wrong_source = []
duplicates = defaultdict(list)
missing_in_pool = []
rowkey_set = set()

for i, rec in enumerate(assignment):
    rec_id = str(rec.get("orig_id", rec.get("record_id", i)))
    row_key = str(rec.get("row_key", ""))
    source = rec.get("assignment_source", "xgboost")
    label = rec.get("response_classification", "unlabeled")
    # Check for missing label
    if source in ["human", "llm"] and label == "unlabeled":
        missing_label.append(rec_id)
    # Check for wrong source
    if source == "xgboost" and label != "unlabeled":
        wrong_source.append(rec_id)
    # Check for duplicates
    if row_key:
        if row_key in rowkey_set:
            duplicates[row_key].append(rec_id)
        else:
            rowkey_set.add(row_key)
    # Check for missing in pool
    if rec_id not in pool_keys:
        missing_in_pool.append(rec_id)

print("=== Assignment Integrity Check ===")
print(f"Total records in assignment: {len(assignment)}")
print(f"Total records in pool: {len(pool_keys)}")
print(f"Records missing label (should be labeled): {len(missing_label)}")
if missing_label:
    print(f"  Example IDs: {missing_label[:5]}")
print(f"Records with wrong source (xgboost but labeled): {len(wrong_source)}")
if wrong_source:
    print(f"  Example IDs: {wrong_source[:5]}")
print(f"Duplicate row_keys: {len(duplicates)}")
if duplicates:
    print(f"  Example row_keys: {list(duplicates.keys())[:5]}")
print(f"Records missing in pool: {len(missing_in_pool)}")
if missing_in_pool:
    print(f"  Example IDs: {missing_in_pool[:5]}")
print("=== End of Check ===")
