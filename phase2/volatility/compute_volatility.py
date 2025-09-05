import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

EMBEDDINGS_FILE = "revised_response_embeddings.pkl"
OUTPUT_FILE = "volatility_scores.csv"

# This script assumes that embeddings are ordered by prompt, with 5 consecutive responses per prompt
RESPONSES_PER_PROMPT = 5


def main():
    embeddings = joblib.load(EMBEDDINGS_FILE)
    n_prompts = len(embeddings) // RESPONSES_PER_PROMPT
    volatility_scores = []
    for i in range(n_prompts):
        group = embeddings[i * RESPONSES_PER_PROMPT : (i + 1) * RESPONSES_PER_PROMPT]
        # Compute all pairwise cosine distances
        dists = pdist(group, metric="cosine")
        avg_dist = np.mean(dists)
        volatility_scores.append({"prompt_index": i, "semantic_volatility": avg_dist})
    df = pd.DataFrame(volatility_scores)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved volatility scores to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
