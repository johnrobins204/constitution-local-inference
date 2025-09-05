import joblib
from sentence_transformers import SentenceTransformer

INPUT_FILE = "sl-cai_llama3_8b_train.jsonl"
EMBEDDINGS_FILE = "revised_response_embeddings.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"  # You can change to another sentence-transformer model


def main():
    print("Loading data...")
    records = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            records.append(data["data"]["revised_response"])
    print(f"Loaded {len(records)} revised responses.")

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    print("Encoding responses...")
    embeddings = model.encode(records, show_progress_bar=True, convert_to_numpy=True)
    joblib.dump(embeddings, EMBEDDINGS_FILE)
    print(f"Saved embeddings to {EMBEDDINGS_FILE}")


if __name__ == "__main__":
    import json

    main()
