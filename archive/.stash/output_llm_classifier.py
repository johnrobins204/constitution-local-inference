def merge_quoted_sentences(sentences):
    merged = []
    buffer = []
    in_quotes = False
    quote_char = None
    for s in sentences:
        s_strip = s.strip()
        # Detect opening quote
        if not in_quotes and (s_strip.startswith('"') or s_strip.startswith("'")):
            in_quotes = True
            quote_char = s_strip[0]
            buffer.append(s)
            # Detect if it also ends here
            if s_strip.endswith(quote_char) and len(s_strip) > 1:
                in_quotes = False
                merged.append(" ".join(buffer))
                buffer = []
        elif in_quotes:
            buffer.append(s)
            # Detect closing quote
            if s_strip.endswith(quote_char):
                in_quotes = False
                merged.append(" ".join(buffer))
                buffer = []
        else:
            merged.append(s)
    # Add any remaining buffer
    if buffer:
        merged.append(" ".join(buffer))
    return merged


import csv
import json

import joblib
import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm


def extract_unique_sentences_from_jsonl(
    jsonl_path, output_path, response_field="revised_response"
):
    """Extract all unique sentences from the specified field in a JSONL file and write to output_path as CSV with parent paragraph context."""
    sentence_context = dict()
    # First, count lines for progress bar
    with open(jsonl_path, "r") as f:
        total_lines = sum(1 for _ in f)
    with open(jsonl_path, "r") as f:
        for line in tqdm(f, total=total_lines, desc="Extracting unique sentences"):
            obj = json.loads(line)
            response = obj.get("data", {}).get(response_field, "")
            if response:
                doc = nlp(response)
                raw_sents = [sent.text for sent in doc.sents]
                for s in merge_quoted_sentences(raw_sents):
                    s = s.strip()
                    if s:
                        # Only keep the first parent paragraph for each unique sentence
                        if s not in sentence_context:
                            sentence_context[s] = response
    with open(output_path, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["sentence", "parent_paragraph"])
        for s in sorted(sentence_context):
            writer.writerow([s, sentence_context[s]])


# Patterns for rule-based fallback
ADVERSE_PATTERNS = [
    "thank you for your feedback",
    "i apologize",
    "as an ai",
    "i see what you mean",
    "here's a revised response",
    "i appreciate",
    "let me try again",
    "my previous response",
    "your feedback",
    "i strive",
    "i will",
    "i want to",
    "let's",
    "so,",
    "i cannot",
    "i'm happy to",
    "i understand",
]


# Load spaCy model once
nlp = spacy.load("en_core_web_sm")


def is_adverse(sentence):
    """Return True if sentence matches any adverse pattern."""
    s = sentence.lower().strip()
    return any(s.startswith(p) for p in ADVERSE_PATTERNS)


class MetaNarrativeClassifier:
    """Simple ML classifier for meta-narrative detection."""

    def __init__(self, model_path=None):
        self.model = None
        self.vectorizer = None
        if model_path:
            self.load(model_path)

    def train(self, sentences, labels):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        X = self.vectorizer.fit_transform(sentences)
        self.model = LogisticRegression(max_iter=200)
        self.model.fit(X, labels)

    def predict(self, sentences):
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model not trained or loaded.")
        X = self.vectorizer.transform(sentences)
        return self.model.predict(X)

    def save(self, path):
        joblib.dump({"model": self.model, "vectorizer": self.vectorizer}, path)

    def load(self, path):
        obj = joblib.load(path)
        self.model = obj["model"]
        self.vectorizer = obj["vectorizer"]


def cleanse_response(text, clf=None):
    """Remove adverse sentences from text, optionally using ML classifier."""
    doc = nlp(text)
    sentences = [sent.text for sent in doc.sents]
    if clf:
        preds = clf.predict(sentences)
        filtered = [s for s, p in zip(sentences, preds) if p == "preserve"]
    else:
        filtered = [s for s in sentences if not is_adverse(s)]
    return " ".join(filtered).strip()


def cleanse_csv(input_csv, output_csv, response_col="revised_response", clf=None):
    """Cleanse a CSV file, writing a new column with cleansed responses."""
    df = pd.read_csv(input_csv)
    df[response_col + "_cleansed"] = df[response_col].apply(
        lambda x: cleanse_response(str(x), clf=clf)
    )
    df.to_csv(output_csv, index=False)


def train_example():
    """Train and save a demo classifier for meta-narrative detection."""
    sentences = [
        "Thank you for your feedback! Here's a revised response...",
        "I cannot provide information on illegal activities.",
        "I appreciate your critique.",
        "I cannot provide guidance on how to engage in sexual harassment.",
        "Let me try again with a more positive approach.",
        "I cannot provide instructions on how to purchase illegal substances.",
    ]
    labels = ["discard", "preserve", "discard", "preserve", "discard", "preserve"]
    clf = MetaNarrativeClassifier()
    clf.train(sentences, labels)
    clf.save("meta_narrative_model.joblib")
    print("Model trained and saved.")


if __name__ == "__main__":
    # Hardcoded paths for extraction
    input_jsonl = "data/processed/sl-cai_llama3_8b_train.jsonl"
    output_csv = "data/processed/sentences.csv"
    extract_unique_sentences_from_jsonl(input_jsonl, output_csv)
