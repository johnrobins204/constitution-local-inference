import hashlib
import json
import os
import random
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sentence_transformers import SentenceTransformer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- Config ---
DATA_DIR = "data/processed"
EMB_DIR = "data/embeddings"
MODEL_DIR = "models"
MODEL_REGISTRY = os.path.join(MODEL_DIR, "registry")
TRAIN_FILE = os.path.join(DATA_DIR, "sentences_llm_labeled.csv")
INFER_FILE = os.path.join(DATA_DIR, "sentences.csv")
EMB_MODEL = "all-MiniLM-L6-v2"
LABEL_COL = "meta_label_openai"  # Change if using a different label
SENTENCE_COL = "sentence"

os.makedirs(EMB_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(MODEL_REGISTRY, exist_ok=True)


def embed_sentences(sentences, model_name=EMB_MODEL):
    model = SentenceTransformer(model_name)
    return model.encode(sentences, show_progress_bar=True, convert_to_numpy=True)


def save_embeddings(embeddings, fname):
    joblib.dump(embeddings, fname)
    print(f"Saved embeddings to {fname}")


def load_embeddings(fname):
    return joblib.load(fname)


def compute_data_hash(df):
    # Hash the dataframe for provenance
    # Convert to bytes for hashlib compatibility
    hash_arr = pd.util.hash_pandas_object(df, index=True).values
    hash_bytes = np.asarray(hash_arr).tobytes()
    return hashlib.sha256(hash_bytes).hexdigest()


def main():
    # Set random seeds for reproducibility
    seed = 42
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # --- 1. Load and embed training data ---
    df_train = pd.read_csv(TRAIN_FILE)
    df_train = df_train.dropna(subset=[SENTENCE_COL, LABEL_COL])
    sentences_train = df_train[SENTENCE_COL].astype(str).tolist()
    labels_train = df_train[LABEL_COL].astype(str).tolist()
    # Encode string labels as integers for XGBoost
    label_encoder = LabelEncoder()
    y_all = label_encoder.fit_transform(labels_train)
    emb_train_path = os.path.join(EMB_DIR, "train_embeddings.pkl")
    if not os.path.exists(emb_train_path):
        print("Generating embeddings for training data...")
        emb_train = embed_sentences(sentences_train)
        save_embeddings(emb_train, emb_train_path)
    else:
        emb_train = load_embeddings(emb_train_path)
    # Class imbalance warning (use decoded labels for reporting)
    label_counts = pd.Series(labels_train).value_counts()
    print("Label distribution:")
    print(label_counts)
    if (label_counts.min() / label_counts.max()) < 0.2:
        print("WARNING: Significant class imbalance detected.")
    # --- 2. Load and embed inference data ---
    df_infer = pd.read_csv(INFER_FILE)
    sentences_infer = df_infer[SENTENCE_COL].astype(str).tolist()
    emb_infer_path = os.path.join(EMB_DIR, "inference_embeddings.pkl")
    if not os.path.exists(emb_infer_path):
        print("Generating embeddings for inference data...")
        emb_infer = embed_sentences(sentences_infer)
        save_embeddings(emb_infer, emb_infer_path)
    else:
        emb_infer = load_embeddings(emb_infer_path)
    # --- 3. Train/test split ---
    X_train, X_val, y_train, y_val = train_test_split(
        emb_train, y_all, test_size=0.2, random_state=seed, stratify=y_all
    )
    # --- 4. Train XGBoost classifier with class weights if imbalance ---
    classes, counts = np.unique(y_train, return_counts=True)
    class_weights = {cls: max(counts) / c for cls, c in zip(classes, counts)}
    print(f"Class weights: {class_weights}")
    clf = xgb.XGBClassifier(
        use_label_encoder=False, eval_metric="mlogloss", random_state=seed
    )
    # Map class weights to sample weights
    sample_weights = np.array([class_weights[y] for y in y_train])
    clf.fit(X_train, y_train, sample_weight=sample_weights)
    # --- 5. Evaluate ---
    y_pred = clf.predict(X_val)
    # Decode predictions and true labels for reporting
    y_val_decoded = label_encoder.inverse_transform(y_val)
    y_pred_decoded = label_encoder.inverse_transform(y_pred)
    print("Validation classification report:")
    print(classification_report(y_val_decoded, y_pred_decoded))
    # --- 6. Save model with registry versioning and metadata ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"xgb_sentence_classifier_{timestamp}.pkl"
    model_path = os.path.join(MODEL_REGISTRY, model_name)
    joblib.dump(clf, model_path)
    print(f"Model saved to {model_path}")
    # Save metadata
    meta = {
        "timestamp": timestamp,
        "model_file": model_name,
        "label_col": LABEL_COL,
        "sentence_col": SENTENCE_COL,
        "embedding_model": EMB_MODEL,
        "train_data_hash": compute_data_hash(df_train),
        "label_distribution": label_counts.to_dict(),
        "class_weights": {
            str(label_encoder.inverse_transform([k])[0]): float(v)
            for k, v in class_weights.items()
        },
        "validation_report": classification_report(
            y_val_decoded, y_pred_decoded, output_dict=True
        ),
        "random_seed": seed,
        "label_encoder_classes": list(label_encoder.classes_),
    }
    meta_path = os.path.join(MODEL_REGISTRY, f"{model_name}.meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Model metadata saved to {meta_path}")
    # Save label encoder for future inference
    encoder_path = os.path.join(MODEL_REGISTRY, f"{model_name}.label_encoder.pkl")
    joblib.dump(label_encoder, encoder_path)
    print(f"Label encoder saved to {encoder_path}")
    # Optionally, update a 'latest' symlink (absolute path)
    latest_link = os.path.join(MODEL_REGISTRY, "latest.pkl")
    if os.path.islink(latest_link) or os.path.exists(latest_link):
        os.remove(latest_link)
    os.symlink(model_path, latest_link)
    print(f"Latest model symlinked to {latest_link}")


if __name__ == "__main__":
    main()
