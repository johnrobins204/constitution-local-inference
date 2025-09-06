
import csv
import json
import logging
import os
import re
import shutil
import sys
import unicodedata
from collections import namedtuple
from datetime import datetime
from difflib import SequenceMatcher

from tqdm import tqdm

# --- Editable parameters ---
MAX_RECORDS = 500  # Set to an integer or None for all records

# --- Setup and Imports ---
# pip install spacy tqdm langdetect pysbd spacy-pysbd
# python -m spacy download en_core_web_sm

try:
    from langdetect import detect
except ImportError:
    detect = None
    logging.warning("langdetect not installed; language detection will be skipped.")





try:
    import spacy
    import pysbd
    from spacy.language import Language
except ImportError:
    print(
        "Required libraries not found. Please run: \n"
        "pip install spacy tqdm langdetect pysbd\n"
    )
    sys.exit(1)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

# --- Pre-compiled Regexes and Data Structures ---
_PARA_SPLIT_RE = re.compile(r"\n{2,}")
ARTIFACT_PATTERNS = [
    re.compile(r"^\s*[-*+]\s*$"),  # single bullet
    re.compile(r"^\s*\d+[.)]\s*$"),  # numbered list item
    re.compile(r"^\s*#+\s+.*$"),  # markdown header
    re.compile(r"^\s*```.*$"),  # code block start/end
    re.compile(r"^\s*>.*$"),  # blockquote
    re.compile(r"^\s*\[.*\]:.*$"),  # markdown link ref
    re.compile(r"^\s*\|.*\|\s*$"),  # markdown table row
    re.compile(r"^\s*---+\s*$"),  # horizontal rule
]
# A simple structure to hold sentence data after processing
Sentence = namedtuple("Sentence", ["text", "start_char", "end_char"])


# --- Text Processing Functions ---
def normalize_text(text):
    """Applies all normalization steps in one go."""
    text = unicodedata.normalize("NFKC", text)
    return (
        text.replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .replace("`", "'")
    )


def is_artifact(text):
    """Check if a sentence is likely a markdown artifact or too short."""
    if len(text.strip()) <= 3:
        return True
    return any(pattern.match(text) for pattern in ARTIFACT_PATTERNS)


def merge_quoted_sents(sents_iterator, full_text):
    """
    Post-processes spaCy sentences to merge any that are part of a multi-sentence quotation.
    This corrects segmentation errors within dialogue.
    """
    merged_sents = []
    buffer = []
    in_quote = False
    sents = list(sents_iterator)

    for sent in sents:
        sent_text = sent.text.strip()
        starts_with_quote = sent_text.startswith('"')
        ends_with_quote = sent_text.endswith('"')

        if not in_quote and starts_with_quote and not ends_with_quote:
            in_quote = True
            buffer.append(sent)
        elif in_quote:
            buffer.append(sent)
            if ends_with_quote:
                in_quote = False
                start_char = buffer[0].start_char
                end_char = buffer[-1].end_char
                merged_text = full_text[start_char:end_char]
                merged_sents.append(Sentence(merged_text, start_char, end_char))
                buffer = []
        else:
            merged_sents.append(Sentence(sent.text, sent.start_char, sent.end_char))

    if buffer:  # Flush any unclosed quotes at the end
        start_char = buffer[0].start_char
        end_char = buffer[-1].end_char
        merged_text = full_text[start_char:end_char]
        merged_sents.append(Sentence(merged_text, start_char, end_char))

    return merged_sents


def find_paragraph_context(text, sent_start, sent_end):
    """
    Finds the start and end of the paragraph containing a sentence.
    This provides more specific context than the entire response text.
    """
    para_start = text.rfind("\n\n", 0, sent_start)
    para_start = 0 if para_start == -1 else para_start + 2

    para_end = text.find("\n\n", sent_end)
    para_end = len(text) if para_end == -1 else para_end

    return text[para_start:para_end], para_start, para_end



# Register a robust PySBD sentencizer as a custom spaCy component
@Language.component("pysbd_sentencizer")
def pysbd_sentencizer(doc):
    seg = pysbd.Segmenter(language="en", clean=True)
    sents = list(seg.segment(doc.text))
    start = 0
    spans = []
    for sent in sents:
        start_idx = doc.text.find(sent, start)
        end_idx = start_idx + len(sent)
        span = doc.char_span(start_idx, end_idx)
        if span is not None:
            spans.append(span)
        start = end_idx
    # For spaCy v3+, set custom sentence spans in doc.spans
    doc.spans["sents"] = spans
    return doc

def create_nlp_pipeline():
    """Creates a spaCy NLP pipeline with a robust custom PySBD sentencizer."""
    try:
        nlp = spacy.blank('en')
        nlp.add_pipe("pysbd_sentencizer")
        logging.info("spaCy pipeline with custom pysbd_sentencizer created successfully.")
        return nlp
    except Exception as e:
        logging.error(f"Failed to create spaCy pipeline with custom pysbd_sentencizer: {e}", exc_info=True)
        sys.exit(1)


# --- Main Extraction Logic ---
def extract_unique_sentences_from_jsonl(
    jsonl_path, output_path, response_field="revised_response", max_records=None, verbose=False
):
    """Extracts unique sentences from a JSONL file, providing paragraph context."""
    nlp = create_nlp_pipeline()
    seen_exact, seen_fuzzy, output_rows, error_rows = set(), [], [], []

    try:
        with open(jsonl_path, "r", encoding="utf-8") as f:
            # Read and preprocess all lines up to max_records
            lines = []
            for line_num, line in enumerate(f, 1):
                if max_records and line_num > max_records:
                    break
                try:
                    obj = json.loads(line)
                    response = obj.get("data", {}).get(response_field)
                except json.JSONDecodeError as e:
                    error_rows.append([line_num, "json_error", str(e), line.strip()])
                    continue
                if not isinstance(response, str) or len(response.strip()) <= 3:
                    continue
                response_norm = normalize_text(response)
                lines.append((line_num, response_norm))

            # Parallel processing with spaCy's nlp.pipe
            pbar = tqdm(total=len(lines), desc="Extracting unique sentences (parallel)")
            # nlp.pipe yields docs in order of input
            for (line_num, response_norm), doc in zip(lines, nlp.pipe((r for _, r in lines), n_process=12, batch_size=32)):
                pbar.update(1)
                # Debug: print the first 3 normalized responses if verbose
                if verbose and line_num <= 3:
                    logging.info(f"[DEBUG] Line {line_num} normalized response: {repr(response_norm)}")
                try:
                    sents_list = list(doc.spans.get("sents", []))
                    if verbose and line_num <= 3:
                        logging.info(f"[DEBUG] Line {line_num} found {len(sents_list)} sentences: {[s.text for s in sents_list]}")
                    processed_sents = merge_quoted_sents(sents_list, response_norm)
                except Exception as e:
                    error_rows.append([line_num, "sbd_error", str(e), response_norm])
                    continue
                for sent in processed_sents:
                    s_text = sent.text.strip()
                    if not s_text or is_artifact(s_text):
                        continue
                    s_key = " ".join(s_text.split())
                    is_dup = s_key in seen_exact or any(
                        SequenceMatcher(None, s_key, prev).ratio() > 0.97
                        for prev in reversed(seen_fuzzy)
                    )
                    if is_dup:
                        continue
                    lang = "und"
                    if detect:
                        try:
                            lang = detect(s_text)
                        except Exception:
                            lang = "err"
                    if lang != "en":
                        error_rows.append([line_num, "non_english", lang, s_text])
                        continue
                    start_char, end_char = sent.start_char, sent.end_char
                    parent_para, para_start, para_end = find_paragraph_context(
                        response_norm, start_char, end_char
                    )
                    output_rows.append([
                        s_text, parent_para, start_char, end_char,
                        para_start, para_end, line_num, lang,
                    ])
                    seen_exact.add(s_key)
                    seen_fuzzy.append(s_key)
                    if len(seen_fuzzy) > 2000:
                        seen_fuzzy.pop(0)

    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}", exc_info=True)
        sys.exit(1)
    
    # --- File Output ---
    write_output_files(output_path, output_rows, error_rows)


def write_output_files(output_path, output_rows, error_rows):
    """Handles archiving and writing of output and error CSV files."""
    if os.path.exists(output_path):
        try:
            base, ext = os.path.splitext(output_path)
            archive_path = f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
            shutil.move(output_path, archive_path)
            logging.info(f"Archived previous output to {archive_path}")
        except Exception as e:
            logging.error(f"Failed to archive {output_path}: {e}")

    try:
        with open(output_path, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, quoting=csv.QUOTE_ALL)
            writer.writerow([
                "sentence", "parent_paragraph", "sent_start_char", "sent_end_char",
                "para_start_char", "para_end_char", "source_line", "lang",
            ])
            writer.writerows(output_rows)
        logging.info(f"Wrote {len(output_rows)} unique sentences to {output_path}")
    except Exception as e:
        logging.error(f"Failed to write output to {output_path}: {e}")

    if error_rows:
        error_log_path = output_path.replace(".csv", "_errors.csv")
        try:
            with open(error_log_path, "w", encoding="utf-8", newline="") as errf:
                err_writer = csv.writer(errf, quoting=csv.QUOTE_ALL)
                err_writer.writerow(["line_num", "error_type", "info", "text"])
                err_writer.writerows(error_rows)
            logging.info(f"Wrote {len(error_rows)} errors to {error_log_path}")
        except Exception as e:
            logging.error(f"Failed to write error log to {error_log_path}: {e}")


if __name__ == "__main__":
    import argparse
    if not os.path.exists("data/processed"):
        os.makedirs("data/processed")

    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug output")
    args = parser.parse_args()

    input_jsonl = "data/processed/sl-cai_llama3_8b_train.jsonl"
    if not os.path.exists(input_jsonl):
        print(f"Creating dummy input file: {input_jsonl}")
        with open(input_jsonl, "w", encoding="utf-8") as f:
            f.write('{"data": {"revised_response": "She said, \\"This is the first sentence. This is the second sentence.\\"\\n\\nThis is a new paragraph. It contains another sentence."}}\n')
            f.write('{"data": {"revised_response": "- This is a list item\\n- This is another one"}}\n')

    output_csv = "data/processed/sentences.csv"
    logging.info(f"Extracting sentences from {input_jsonl} to {output_csv} (max_records={MAX_RECORDS})")
    extract_unique_sentences_from_jsonl(input_jsonl, output_csv, max_records=MAX_RECORDS, verbose=args.verbose)
