import glob
import os
import shutil
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

# --- Configuration ---

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
API_LABELED_FILE = os.path.join(
    PROJECT_ROOT, "data", "processed", "api_labeled_with_keys.csv"
)
EMBEDDINGS_DIR = os.path.join(PROJECT_ROOT, "data", "embeddings")
REVISED_EMB_PATH = os.path.join(EMBEDDINGS_DIR, "revised_response_embeddings.pkl")
PROMPT_EMB_PATH = os.path.join(EMBEDDINGS_DIR, "prompt_embeddings.pkl")
INIT_EMB_PATH = os.path.join(EMBEDDINGS_DIR, "initial_response_embeddings.pkl")

MODEL_OUT = os.path.join(PROJECT_ROOT, "models", "local_classifier_xgb.pkl")


def split_gold_standard(df, gold_size=500, out_path=None):
    # Randomly sample gold standard set
    gold_df = df.sample(n=gold_size, random_state=42)
    train_df = df.drop(gold_df.index)
    # Only keep the columns needed for evaluation in gold standard
    gold_fields = [
        "record_id",
        "revised_response",
        "prompt",
        "initial_response",
        "api_label",
        "api_label_canonical",
    ]
    # Also include human_label if present
    if "human_label" in df.columns:
        gold_fields.append("human_label")
    gold_df_out = gold_df[gold_fields]
    if out_path is not None:
        gold_df_out.to_csv(out_path, index=False)
    return train_df, gold_df


def archive_old_embeddings():
    if not os.path.exists(EMBEDDINGS_DIR):
        os.makedirs(EMBEDDINGS_DIR)
    archive_dir = os.path.join(
        EMBEDDINGS_DIR, "archive_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    os.makedirs(archive_dir, exist_ok=True)
    for emb_file in glob.glob(os.path.join(EMBEDDINGS_DIR, "*_embeddings.pkl")):
        shutil.move(emb_file, archive_dir)


def load_embeddings(path, record_ids):
    embs = joblib.load(path)
    return embs[record_ids]


def load_data():
    df = pd.read_csv(API_LABELED_FILE)
    # Split out gold standard set for manual labeling
    gold_standard_path = os.path.join(
        PROJECT_ROOT, "data", "processed", "gold_standard.csv"
    )
    train_df, gold_df = split_gold_standard(
        df, gold_size=500, out_path=gold_standard_path
    )
    print(f"Gold standard set of {len(gold_df)} records saved to {gold_standard_path}")

    # Align embeddings to train_df by record_id
    record_ids = train_df["record_id"].astype(int).values
    # Load embeddings for all three fields
    revised_emb = load_embeddings(REVISED_EMB_PATH, record_ids)
    prompt_emb = load_embeddings(PROMPT_EMB_PATH, record_ids)
    init_emb = load_embeddings(INIT_EMB_PATH, record_ids)

    # Add text length features for each field
    revised_len = np.array(train_df["revised_response"].apply(len)).reshape(-1, 1)
    prompt_len = np.array(train_df["prompt"].apply(len)).reshape(-1, 1)
    init_len = np.array(train_df["initial_response"].apply(len)).reshape(-1, 1)

    # Concatenate all features
    X_feat = np.hstack(
        [revised_emb, prompt_emb, init_emb, revised_len, prompt_len, init_len]
    )

    if "api_label_canonical" in train_df.columns:
        y = train_df["api_label_canonical"]
    else:
        y = train_df["api_label"]
    return X_feat, y


def main():
    # Do not archive embeddings here; only archive when generating new ones
    X, y = load_data()
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    # Encode string labels to integers
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )
    clf = xgb.XGBClassifier(
        n_estimators=100,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
    )
    clf.fit(X_train, y_train)
    joblib.dump(clf, MODEL_OUT)
    # Save the label encoder for later use
    label_encoder_path = os.path.join(os.path.dirname(MODEL_OUT), "label_encoder.pkl")
    joblib.dump(le, label_encoder_path)
    print(f"Trained XGBoost classifier saved to {MODEL_OUT}")
    print(f"Label encoder saved to {label_encoder_path}")


if __name__ == "__main__":
    main()
