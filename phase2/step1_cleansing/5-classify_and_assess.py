import csv
import os

import joblib
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import classification_report

# --- Config ---
DATA_DIR = "data/processed"
EMB_DIR = "data/embeddings"
MODEL_DIR = "models"
MODEL_REGISTRY = os.path.join(MODEL_DIR, "registry")
INFER_FILE = os.path.join(DATA_DIR, "sentences.csv")
SENTENCE_COL = "sentence"


# Find latest model and encoder (absolute paths)
registry_files = os.listdir(MODEL_REGISTRY)
model_files = sorted(
    [
        f
        for f in registry_files
        if f.endswith(".pkl") and not f.endswith("label_encoder.pkl")
    ]
)
assert model_files, "No trained model found in registry."
latest_model = model_files[-1]
model_path = os.path.abspath(os.path.join(MODEL_REGISTRY, latest_model))
# Try both encoder naming conventions
encoder_path1 = model_path.replace(".pkl", ".label_encoder.pkl")
encoder_path2 = model_path + ".label_encoder.pkl"
print(f"Resolved model path: {model_path}")
print(f"Trying encoder path: {encoder_path1}")
print(f"Trying encoder path: {encoder_path2}")
if os.path.exists(encoder_path1):
    encoder_path = encoder_path1
elif os.path.exists(encoder_path2):
    encoder_path = encoder_path2
else:
    raise FileNotFoundError(
        f"Label encoder not found at {encoder_path1} or {encoder_path2}"
    )

# Load model and encoder
clf = joblib.load(model_path)
label_encoder = joblib.load(encoder_path)

# Load inference data
infer_path = os.path.join(DATA_DIR, "sentences.csv")
df_infer = pd.read_csv(infer_path)
sentences = df_infer[SENTENCE_COL].astype(str).tolist()

# Load or generate embeddings
emb_infer_path = os.path.join(EMB_DIR, "inference_embeddings.pkl")
if os.path.exists(emb_infer_path):
    X_infer = joblib.load(emb_infer_path)
else:
    print("Generating embeddings for inference data...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    X_infer = model.encode(sentences, show_progress_bar=True, convert_to_numpy=True)
    joblib.dump(X_infer, emb_infer_path)

# Predict

# Predict labels and probabilities
preds = clf.predict(X_infer)
probs = clf.predict_proba(X_infer)
preds_decoded = label_encoder.inverse_transform(preds)
df_infer["xgb_pred_label"] = preds_decoded

# Add probability columns for each class
class_names = label_encoder.classes_
for i, class_name in enumerate(class_names):
    df_infer[f"prob_{class_name}"] = probs[:, i]

# Select and export 50 lowest-confidence samples for human labeling
df_infer["max_confidence"] = probs.max(axis=1)
lowest_conf_df = df_infer.nsmallest(50, "max_confidence")
active_learning_path = os.path.join(DATA_DIR, "active_learning_batch.csv")
# Force safe quoting for fields (handles embedded newlines, commas, and quotes)
lowest_conf_df.to_csv(active_learning_path, index=False, quoting=csv.QUOTE_ALL)
print(
    f"Lowest-confidence 50 samples exported for human labeling to {active_learning_path}"
)

# Save results
output_path = os.path.join(DATA_DIR, "sentences_xgb_labeled.csv")
df_infer.to_csv(output_path, index=False)
print(f"Classification complete. Results saved to {output_path}")

# Optional: show label distribution
print("Predicted label distribution:")
print(df_infer["xgb_pred_label"].value_counts())

# Compare to gold-standard labels if available
GOLD_LABEL_COLS = ["human_label", "meta_label_openai", "llm_label_openai"]
gold_cols = [col for col in GOLD_LABEL_COLS if col in df_infer.columns]
if gold_cols:
    for gold_col in gold_cols:
        gold_labels = df_infer[gold_col].dropna()
        compare_idx = gold_labels.index
        if len(compare_idx) > 0:
            y_true = df_infer.loc[compare_idx, gold_col].astype(str)
            y_pred = df_infer.loc[compare_idx, "xgb_pred_label"].astype(str)
            print(f"\nComparison to gold standard: {gold_col}")
            print(classification_report(y_true, y_pred))
else:
    print("No gold-standard label columns found for comparison.")
