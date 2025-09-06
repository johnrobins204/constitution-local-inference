import logging
import os
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

# --- Config ---
MAIN_FILE = "data/processed/sentences_xgb_labeled.csv"
ACTIVE_BATCH_FILE = "data/processed/active_learning_batch.csv"
EMB_DIR = "data/embeddings"
MODEL_REGISTRY = "models/registry"
LOG_FILE = "api_labeling.log"
SENTENCE_COL = "sentence"
GEN_LABEL_PREFIX = "human_label_gen"
GEN_PRED_PREFIX = "xgb_pred_label_gen"

# --- Logging setup ---
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger()

logger.info("=== Starting integration and retraining script ===")

# --- Load main data ---
if not os.path.exists(MAIN_FILE):
    logger.error(f"Main file {MAIN_FILE} not found.")
    sys.exit(1)
df_main = pd.read_csv(MAIN_FILE)
logger.info(f"Loaded main data: {df_main.shape[0]} rows.")

# --- Detect current generation ---
gen_cols = [col for col in df_main.columns if col.startswith(GEN_LABEL_PREFIX)]
if gen_cols:
    gen_nums = [int(col.replace(GEN_LABEL_PREFIX, "")) for col in gen_cols]
    next_gen = max(gen_nums) + 1
else:
    next_gen = 1
new_label_col = f"{GEN_LABEL_PREFIX}{next_gen}"
new_pred_col = f"{GEN_PRED_PREFIX}{next_gen}"
logger.info(f"Detected next generation: {next_gen}")

# --- Load new human labels ---
if not os.path.exists(ACTIVE_BATCH_FILE):
    logger.error(f"Active learning batch file {ACTIVE_BATCH_FILE} not found.")
    sys.exit(1)
df_batch = pd.read_csv(ACTIVE_BATCH_FILE)
logger.info(f"Loaded active learning batch: {df_batch.shape[0]} rows.")

# --- Integrate new labels (non-destructive) ---
# Use record_id as key if available, else sentence
key_col = (
    "record_id"
    if "record_id" in df_main.columns and "record_id" in df_batch.columns
    else SENTENCE_COL
)
batch_labels = df_batch[[key_col, "human_label"]].dropna(subset=["human_label"])
logger.info(
    f"Integrating {batch_labels.shape[0]} new human labels using key: {key_col}"
)

# Add new generation label column, default to NaN
if new_label_col not in df_main.columns:
    df_main[new_label_col] = pd.Series([np.nan] * len(df_main), dtype=object)
# Update only rows present in batch, clean and standardize labels
for idx, row in batch_labels.iterrows():
    match = df_main[key_col] == row[key_col]
    # Clean label: strip whitespace, lower-case, remove non-printables
    clean_label = str(row["human_label"]).strip()
    df_main.loc[match, new_label_col] = clean_label
logger.info(f"Integrated new labels into column: {new_label_col}")

# --- Prepare training data (all available human labels, all generations) ---
label_cols = [col for col in df_main.columns if col.startswith(GEN_LABEL_PREFIX)]
train_rows = df_main[label_cols].notnull().any(axis=1)
df_train = df_main.loc[train_rows].copy()
# Use the most recent available label for each row
most_recent_label = df_train[label_cols].bfill(axis=1).iloc[:, 0]
# Clean all labels for training
most_recent_label = most_recent_label.astype(str).str.strip()
X_sentences = df_train[SENTENCE_COL].astype(str).tolist()
y_labels = most_recent_label.tolist()
logger.info(f"Prepared training set: {len(X_sentences)} samples.")

# --- Debug: Show label distribution before encoding ---
print("Unique labels in y_labels:", set(y_labels))
print("Label counts:", pd.Series(y_labels).value_counts())
print("Number of training samples:", len(y_labels))
logger.info(f"Unique labels in y_labels: {set(y_labels)}")
logger.info(f"Label counts: {pd.Series(y_labels).value_counts().to_dict()}")

# --- Always regenerate embeddings for current training sentences ---
emb_train_path = os.path.join(EMB_DIR, f"train_embeddings_gen{next_gen}.pkl")
logger.info("Generating embeddings for training data (always regenerating)...")
model = SentenceTransformer("all-MiniLM-L6-v2")
X_emb = model.encode(X_sentences, show_progress_bar=True, convert_to_numpy=True)
joblib.dump(X_emb, emb_train_path)
logger.info(f"Saved embeddings to {emb_train_path}")

# --- Encode labels ---
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_labels)
logger.info(f"Label classes: {list(label_encoder.classes_)}")

# --- Compute class weights ---
class_weights = compute_class_weight(
    "balanced", classes=np.unique(y_encoded), y=y_encoded
)
class_weight_dict = {i: w for i, w in enumerate(class_weights)}
logger.info(f"Class weights: {class_weight_dict}")

# --- Train XGBoost classifier ---
clf = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    use_label_encoder=False,
    eval_metric="logloss",
    scale_pos_weight=None,
    objective="binary:logistic",
    tree_method="auto",
    verbosity=1,
)
if not isinstance(y_encoded, np.ndarray):
    y_encoded_arr = np.array(y_encoded)
else:
    y_encoded_arr = y_encoded
y_encoded_flat = y_encoded_arr.flatten()
sample_weights = [class_weight_dict[i] for i in y_encoded_flat]
print("X_emb shape:", X_emb.shape)
print("y_encoded_flat shape:", y_encoded_flat.shape)
print("Sample weight length:", len(sample_weights))
print("y_encoded_flat unique values:", np.unique(y_encoded_flat))
print("y_encoded_flat dtype:", y_encoded_flat.dtype)
print("Any NaNs in X_emb?", np.isnan(X_emb).any())
print("Any infs in X_emb?", np.isinf(X_emb).any())
print("Any NaNs in y_encoded_flat?", np.isnan(y_encoded_flat).any())
print("Any infs in y_encoded_flat?", np.isinf(y_encoded_flat).any())
print("class_weight_dict:", class_weight_dict)
print("First 5 X_emb rows:\n", X_emb[:5])
print("First 5 y_encoded_flat:", y_encoded_flat[:5])
print("First 5 sample_weights:", sample_weights[:5])
logger.info(f"X_emb shape: {X_emb.shape}")
logger.info(f"y_encoded_flat shape: {y_encoded_flat.shape}")
logger.info(f"Sample weight length: {len(sample_weights)}")
clf.fit(X_emb, y_encoded_flat, sample_weight=sample_weights)
logger.info("Model training complete.")

# --- Save model, encoder, and metadata ---
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
model_path = os.path.join(
    MODEL_REGISTRY, f"xgb_sentence_classifier_gen{next_gen}_{timestamp}.pkl"
)
encoder_path = model_path + ".label_encoder.pkl"
meta_path = model_path + ".meta.json"
joblib.dump(clf, model_path)
joblib.dump(label_encoder, encoder_path)
with open(meta_path, "w") as f:
    f.write(
        f"{{\n  'timestamp': '{timestamp}',\n  'generation': {next_gen},\n  'label_classes': {list(label_encoder.classes_)},\n  'train_size': {len(X_sentences)}\n}}\n"
    )
logger.info(f"Saved model to {model_path}")
logger.info(f"Saved label encoder to {encoder_path}")
logger.info(f"Saved metadata to {meta_path}")

# --- Evaluate and log stats ---
y_pred = clf.predict(X_emb)
report = classification_report(y_encoded, y_pred, target_names=label_encoder.classes_)
cm = confusion_matrix(y_encoded, y_pred)
if not isinstance(report, str):
    report = str(report)
logger.info("Classification report:\n" + report)
logger.info("Confusion matrix:\n" + np.array2string(cm))
print("Classification report:\n", report)
print("Confusion matrix:\n", cm)

# --- Save updated main file (non-destructive) ---
df_main.to_csv(MAIN_FILE, index=False)
logger.info(f"Updated main file saved to {MAIN_FILE}")

print(f"Retraining complete. Model saved to {model_path}. Log written to {LOG_FILE}.")
