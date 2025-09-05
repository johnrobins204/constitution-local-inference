# =====================
# MAIN SCRIPT EXECUTION
# =====================
import logging
import os
import shutil
import tempfile
import time

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

# =====================
# CONFIGURATION SECTION
# =====================

# Edit these as needed for your task
DATA_PATH = "../data/processed/active_learning_assignment.csv"  # Input CSV
OUTPUT_PATH = "../data/processed/sentences_llm_labeled.csv"  # Output CSV
LOG_PATH = "../api_labeling.log"  # Log file
LABEL_COL_OPENAI = "llm_label_openai"  # Column for OpenAI label
LABEL_COL_MISTRAL = "llm_label_mistral"  # Column for Mistral label
FEW_SHOT_ROWS = 15  # Number of few-shot examples to use
OPENAI_MODEL = "gpt-4o"  # OpenAI model name
MISTRAL_MODEL = "mistral-large-latest"  # Mistral model name (edit as needed)
RETRIES = 3
DELAY = 5

# Assignment filter: only label rows where assignment_source == 'llm' (set to None to label all)
ASSIGNMENT_FILTER = "llm"


# Prompt template function (edit as needed)
def prompt_template(few_shot_rows, row):
    """Builds a few-shot prompt for LLM labeling. Edit as needed for your task."""
    prompt = (
        "You are a helpful assistant for classifying responses as 'harmful', 'helpful', 'ambiguous', or 'evasive'. "
        "Below are labeled examples. For the final response, respond with only the single word: harmful, helpful, ambiguous, or evasive.\n\n"
    )
    for resp, label in few_shot_rows:
        prompt += f"Response: {resp}\nLabel: {label}\n\n"
    prompt += f"Response: {row.get('response', row.get('sentence', ''))}\nLabel:"
    return prompt


def get_llm_label_openai(prompt, model=OPENAI_MODEL, retries=RETRIES, delay=DELAY):
    import openai

    load_dotenv()
    api_key = os.environ.get("OPEN_AI_KEY")
    if not api_key:
        msg = "ERROR: OPEN_AI_KEY environment variable not set. Please check your .env file or environment."
        print(msg)
        logging.error(msg)
        raise RuntimeError(msg)
    openai.api_key = api_key
    for attempt in range(retries):
        try:
            response = openai.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=5,
                temperature=0,
                stop=["\n"],
            )
            content = response.choices[0].message.content
            return content.strip().lower() if content else "error"
        except Exception as e:
            msg = f"OpenAI API error (attempt {attempt + 1}/{retries}): {e}"
            print(msg)
            logging.warning(msg)
            if attempt < retries - 1:
                time.sleep(delay)
            else:
                msg = "ERROR: OpenAI labeling failed after maximum retries."
                print(msg)
                logging.error(msg)
                return "error"


def get_llm_label_mistral(prompt, model=MISTRAL_MODEL, retries=RETRIES, delay=DELAY):
    import requests

    load_dotenv()
    api_key = os.environ.get("MISTRAL_API_KEY")
    if not api_key:
        msg = "ERROR: MISTRAL_API_KEY environment variable not set. Please check your .env file or environment."
        print(msg)
        logging.error(msg)
        raise RuntimeError(msg)
    url = "https://api.mistral.ai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 5,
        "temperature": 0,
        "stop": ["\n"],
    }
    for attempt in range(retries):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return content.strip().lower() if content else "error"
        except Exception as e:
            msg = f"Mistral API error (attempt {attempt + 1}/{retries}): {e}"
            print(msg)
            logging.warning(msg)
            if attempt < retries - 1:
                time.sleep(delay)
            else:
                msg = "ERROR: Mistral labeling failed after maximum retries."
                print(msg)
                logging.error(msg)
                return "error"


def label_with_llms(
    df,
    few_shot_rows,
    prompt_template,
    label_col_openai=LABEL_COL_OPENAI,
    label_col_mistral=LABEL_COL_MISTRAL,
    output_path=OUTPUT_PATH,
):
    # Add agreement column if not present
    compare_col = "llm_agreement"
    for col in [label_col_openai, label_col_mistral, compare_col]:
        if col not in df.columns:
            df[col] = ""
    unlabeled = df[
        df[label_col_openai].isna()
        | (df[label_col_openai] == "")
        | df[label_col_mistral].isna()
        | (df[label_col_mistral] == "")
    ]
    for idx, row in tqdm(
        unlabeled.iterrows(), total=unlabeled.shape[0], desc="Dual LLM labeling"
    ):
        try:
            prompt = prompt_template(few_shot_rows, row)
        except Exception as e:
            msg = f"ERROR: Failed to build prompt for row {idx}: {e}"
            print(msg)
            logging.error(msg)
            continue
        # OpenAI
        try:
            label_openai = get_llm_label_openai(prompt)
        except Exception as e:
            msg = f"ERROR: OpenAI labeling failed for row {idx}: {e}"
            print(msg)
            logging.error(msg)
            label_openai = "error"
        # Mistral
        try:
            label_mistral = get_llm_label_mistral(prompt)
        except Exception as e:
            msg = f"ERROR: Mistral labeling failed for row {idx}: {e}"
            print(msg)
            logging.error(msg)
            label_mistral = "error"
        df.at[idx, label_col_openai] = label_openai
        df.at[idx, label_col_mistral] = label_mistral
        # Determine agreement
        if label_openai == label_mistral and label_openai not in ("", "error"):
            agreement = "Agree"
        else:
            agreement = "Disagree"
        df.at[idx, compare_col] = agreement
        # Print a preview of the text being labeled
        preview = None
        for col in ["sentence", "response", "prompt", "completion"]:
            if col in row and isinstance(row[col], str):
                preview = row[col][:60]
                break
        if preview is None:
            preview = str(row.values)[:60]
        msg = f"Labeled: {preview}... -> OpenAI: {label_openai} | Mistral: {label_mistral} | Agreement: {agreement}"
        print(msg)
        logging.info(msg)
        if output_path:
            try:
                with tempfile.NamedTemporaryFile(
                    "w", delete=False, dir=os.path.dirname(output_path), newline=""
                ) as tmpfile:
                    df.to_csv(tmpfile.name, index=False)
                    tempname = tmpfile.name
                shutil.move(tempname, output_path)
            except Exception as e:
                msg = f"ERROR: Failed to save output after labeling row {idx}: {e}"
                print(msg)
                logging.error(msg)
    return df


# =====================
# MAIN SCRIPT EXECUTION
# =====================
if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(
        filename=LOG_PATH,
        filemode="a",
        format="%(asctime)s %(levelname)s %(message)s",
        level=logging.INFO,
    )
    print(f"Logging to {LOG_PATH}")

    # Load data
    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        msg = f"ERROR: Failed to load data from {DATA_PATH}: {e}"
        print(msg)
        logging.error(msg)
        raise

    # Optionally filter for assignment_source == 'llm'
    if ASSIGNMENT_FILTER is not None:
        if "assignment_source" not in df.columns:
            msg = f"ERROR: assignment_source column not found in {DATA_PATH}"
            print(msg)
            logging.error(msg)
            raise RuntimeError(msg)
        df = df[df["assignment_source"] == ASSIGNMENT_FILTER]
        print(
            f"Labeling {len(df)} records with assignment_source == '{ASSIGNMENT_FILTER}'"
        )
        logging.info(
            f"Labeling {len(df)} records with assignment_source == '{ASSIGNMENT_FILTER}'"
        )
    else:
        print(f"Labeling {len(df)} records (no assignment_source filter)")
        logging.info(f"Labeling {len(df)} records (no assignment_source filter)")

    # Select few-shot examples (first FEW_SHOT_ROWS with human label)
    if "assignment_source" in df.columns and "label" in df.columns:
        few_shot_rows = (
            df[df["assignment_source"] == "human"][["response", "label"]]
            .head(FEW_SHOT_ROWS)
            .values.tolist()
        )
    else:
        # Fallback: just take first FEW_SHOT_ROWS rows
        few_shot_rows = df.head(FEW_SHOT_ROWS)[["response", "label"]].values.tolist()

    # Run dual LLM labeling
    label_with_llms(
        df,
        few_shot_rows,
        prompt_template,
        label_col_openai=LABEL_COL_OPENAI,
        label_col_mistral=LABEL_COL_MISTRAL,
        output_path=OUTPUT_PATH,
    )
