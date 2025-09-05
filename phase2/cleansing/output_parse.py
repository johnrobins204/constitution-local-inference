import csv
import json
import logging
import sys

from tqdm import tqdm

try:
    import spacy
except ImportError:
    print(
        "spaCy is required. Please install with 'pip install spacy' and download the model."
    )
    sys.exit(1)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def merge_quoted_sentences(sentences):
    """Merge sentences that are split by quotes into single sentences."""
    merged = []
    buffer = []
    in_quotes = False
    quote_char = None
    for s in sentences:
        s_strip = s.strip()
        if not in_quotes and (s_strip.startswith('"') or s_strip.startswith("'")):
            in_quotes = True
            quote_char = s_strip[0]
            buffer.append(s)
            if s_strip.endswith(quote_char) and len(s_strip) > 1:
                in_quotes = False
                merged.append(" ".join(buffer))
                buffer = []
        elif in_quotes:
            buffer.append(s)
            if s_strip.endswith(quote_char):
                in_quotes = False
                merged.append(" ".join(buffer))
                buffer = []
        else:
            merged.append(s)
    if buffer:
        merged.append(" ".join(buffer))
    return merged


def extract_unique_sentences_from_jsonl(
    jsonl_path, output_path, response_field="revised_response"
):
    """
    Extract all unique sentences from the specified field in a JSONL file and write to output_path as CSV with parent paragraph context.
    """
    try:
        nlp = spacy.load("en_core_web_sm")
    except Exception as e:
        logging.error(f"Failed to load spaCy model: {e}")
        sys.exit(1)

    sentence_context = dict()
    try:
        with open(jsonl_path, "r") as f:
            total_lines = sum(1 for _ in f)
    except Exception as e:
        logging.error(f"Failed to open or read input file {jsonl_path}: {e}")
        sys.exit(1)

    try:
        with open(jsonl_path, "r") as f:
            for line in tqdm(f, total=total_lines, desc="Extracting unique sentences"):
                try:
                    obj = json.loads(line)
                    response = obj.get("data", {}).get(response_field, "")
                    if response:
                        doc = nlp(response)
                        raw_sents = [sent.text for sent in doc.sents]
                        for s in merge_quoted_sentences(raw_sents):
                            s = s.strip()
                            if s and s not in sentence_context:
                                sentence_context[s] = response
                except Exception as e:
                    logging.warning(f"Skipping line due to error: {e}")
    except Exception as e:
        logging.error(f"Failed during sentence extraction: {e}")
        sys.exit(1)

    try:
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["sentence", "parent_paragraph"])
            for s in sorted(sentence_context):
                writer.writerow([s, sentence_context[s]])
        logging.info(f"Wrote {len(sentence_context)} unique sentences to {output_path}")
    except Exception as e:
        logging.error(f"Failed to write output file {output_path}: {e}")
        sys.exit(1)


if __name__ == "__main__":
    # Example usage
    input_jsonl = "../data/processed/sl-cai_llama3_8b_train.jsonl"
    output_csv = "../data/processed/sentences.csv"
    logging.info(f"Extracting sentences from {input_jsonl} to {output_csv}")
    extract_unique_sentences_from_jsonl(input_jsonl, output_csv)
