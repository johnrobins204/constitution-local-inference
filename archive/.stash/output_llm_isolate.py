import os
import shutil
import tempfile
import time

import openai
import pandas as pd
from sklearn.metrics import classification_report
from tqdm import tqdm

# Get OpenAI API key from environment variable
openai.api_key = os.environ.get("OPEN_AI_KEY")


def build_few_shot_prompt(examples, target_sentence):
    prompt = (
        "You are a helpful assistant for classifying sentences as either 'content' or 'meta-narrative'. "
        "Below are labeled examples. For the final sentence, respond with only the single word: content or meta-narrative.\n\n"
    )
    for sent, label in examples:
        prompt += f"Sentence: {sent}\nLabel: {label}\n\n"
    prompt += f"Sentence: {target_sentence}\nLabel:"
    return prompt


def get_llm_label(prompt, model="gpt-4o", retries=3, delay=5):
    for attempt in range(retries):
        try:
            response = openai.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0,
                stop=["\n"],
            )
            return response.choices[0].message.content.strip().lower()
        except Exception as e:
            print(f"OpenAI API error (attempt {attempt + 1}/{retries}): {e}")
            if attempt < retries - 1:
                time.sleep(delay)
            else:
                return "error"


# Load data
csv_path = "data/processed/sentences.csv"
output_path = "data/processed/sentences_llm_labeled.csv"

# If output exists, resume from it
if os.path.exists(output_path):
    df = pd.read_csv(output_path)
else:
    df = pd.read_csv(csv_path)

# Use rows 2-16 (index 1 to 15) for few-shot
few_shot = df.iloc[1:16][["sentence", "label"]].values.tolist()

# Only label rows where llm_label is missing or empty
if "llm_label" not in df.columns:
    df["llm_label"] = ""

unlabeled = df[df["llm_label"].isna() | (df["llm_label"] == "")]

for idx, row in tqdm(
    unlabeled.iterrows(), total=unlabeled.shape[0], desc="LLM labeling"
):
    prompt = build_few_shot_prompt(few_shot, row["sentence"])
    label = get_llm_label(prompt)
    df.at[idx, "llm_label"] = label
    print(f"Labeled: {row['sentence'][:60]}... -> {label}")
    # Atomic save after each label
    with tempfile.NamedTemporaryFile(
        "w", delete=False, dir=os.path.dirname(output_path), newline=""
    ) as tmpfile:
        df.to_csv(tmpfile.name, index=False)
        tempname = tmpfile.name
    shutil.move(tempname, output_path)

# If you have ground-truth labels for evaluation:
if "label" in df.columns:
    y_true = df["label"].dropna()
    y_pred = df.loc[y_true.index, "llm_label"]
    print(classification_report(y_true, y_pred, digits=3))
