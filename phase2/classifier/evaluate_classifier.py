import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
GOLD_STANDARD_FILE = os.path.join(
    PROJECT_ROOT, "data", "processed", "gold_standard.csv"
)
EMBEDDINGS_DIR = os.path.join(PROJECT_ROOT, "data", "embeddings")
REVISED_EMB_PATH = os.path.join(EMBEDDINGS_DIR, "revised_response_embeddings.pkl")
PROMPT_EMB_PATH = os.path.join(EMBEDDINGS_DIR, "prompt_embeddings.pkl")
INIT_EMB_PATH = os.path.join(EMBEDDINGS_DIR, "initial_response_embeddings.pkl")
MODEL_FILE = os.path.join(PROJECT_ROOT, "models", "local_classifier_xgb.pkl")
LABEL_ENCODER_FILE = os.path.join(PROJECT_ROOT, "models", "label_encoder.pkl")


def load_embeddings(path, record_ids):
    embs = joblib.load(path)
    return embs[record_ids]


def main():
    df = pd.read_csv(GOLD_STANDARD_FILE)
    record_ids = df["record_id"].astype(int).values
    # Load embeddings for all three fields
    revised_emb = load_embeddings(REVISED_EMB_PATH, record_ids)
    prompt_emb = load_embeddings(PROMPT_EMB_PATH, record_ids)
    init_emb = load_embeddings(INIT_EMB_PATH, record_ids)

    # Add text length features for each field
    revised_len = np.array(df["revised_response"].apply(len)).reshape(-1, 1)
    prompt_len = np.array(df["prompt"].apply(len)).reshape(-1, 1)
    init_len = np.array(df["initial_response"].apply(len)).reshape(-1, 1)

    # Concatenate all features
    X = np.hstack(
        [revised_emb, prompt_emb, init_emb, revised_len, prompt_len, init_len]
    )

    y_true = df["human_label"] if "human_label" in df.columns else None
    clf = joblib.load(MODEL_FILE)
    le = joblib.load(LABEL_ENCODER_FILE)
    y_pred = clf.predict(X)
    # Decode predictions if label encoder is available
    y_pred_decoded = le.inverse_transform(y_pred)
    if y_true is not None:
        print(classification_report(y_true, y_pred_decoded))
    else:
        print("No ground truth labels found in gold_standard.csv.")


if __name__ == "__main__":
    main()
