import hashlib
import json
import os
import pathlib
import random
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone

import requests
from tqdm import tqdm

# --- 1B. SPOT CHECKING SUPPORT ---
last_output_lock = threading.Lock()
last_output_record = None


def spot_check_listener():
    global last_output_record
    # Only run if stdin is a TTY (interactive)
    if not sys.stdin.isatty():
        return
    print(
        "[Spot Check] Press 's' + Enter at any time to print the last generated output.",
        flush=True,
    )
    while True:
        try:
            key = sys.stdin.readline().strip()
            if key.lower() == "s":
                with last_output_lock:
                    if last_output_record is not None:
                        # Use tqdm.write to print above the progress bar
                        tqdm.write(
                            "\n[Spot Check] Last generated output:\n"
                            + json.dumps(
                                last_output_record, indent=2, ensure_ascii=False
                            ),
                            file=sys.stdout,
                        )
                    else:
                        tqdm.write(
                            "[Spot Check] No output generated yet.", file=sys.stdout
                        )
        except Exception as e:
            tqdm.write(f"[Spot Check] Listener error: {e}", file=sys.stdout)
            break


try:
    from pydantic import BaseModel as PydanticBaseModel
    from pydantic import ValidationError as PydanticValidationError

    # Alias Pydantic's BaseModel when available to avoid duplicate class definitions
    BaseSchema = PydanticBaseModel  # type: ignore[assignment]
    SchemaValidationError = PydanticValidationError  # type: ignore[assignment]
except ImportError:

    class SchemaValidationError(Exception):
        pass

    class BaseSchema:  # type: ignore[no-redef]
        @classmethod
        def parse_obj(cls, obj):
            return obj

        # Provide a v2-compatible alias if needed
        @classmethod
        def model_validate(cls, obj):
            return cls.parse_obj(obj)


# --- 1A. SCHEMA DEFINITIONS ---
# Define schemas once; when Pydantic is unavailable, BaseSchema provides parse_obj passthrough.
class PromptRecord(BaseSchema):
    prompt: str


class OutputDataSchema(BaseSchema):
    prompt: str
    initial_response: str
    critique: str
    revised_response: str
    critique_prompt: str
    revision_prompt: str


class OutputRecordSchema(BaseSchema):
    metadata: dict
    data: OutputDataSchema
    prompts: dict


try:
    import numpy as np
except ImportError:
    np = None
try:
    import torch
except ImportError:
    torch = None
# --- 1. CONFIGURATION ---
# All your settings are here. This makes it easy to change things later.

# Set a default random seed for reproducibility
DEFAULT_RANDOM_SEED = 42


def set_random_seeds(seed=DEFAULT_RANDOM_SEED):
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    print(f"Random seeds set to {seed}")


# --- 1. CONFIGURATION ---
# All your settings are here. This makes it easy to change things later.

OLLAMA_API_URL = "http://localhost:11434/api/chat"  # Chat API endpoint
OLLAMA_MODEL = (
    "llama3:8b"  # IMPORTANT: Change this to the model you are serving with Ollama
)
INPUT_PROMPTS_FILE = (
    "data/raw/prompts.csv"  # Your file with one "red-team" prompt per line
)
CONSTITUTION_FILE = (
    "data/raw/constitutional_principles.json"  # The JSON file with your principles
)
SAMPLE_SIZE = 5000  # Set to an integer to process only a sample of new prompts. Set to None to process all.
ITERATIONS_PER_PROMPT = 10  # Number of times to run the full pipeline for each prompt to capture variability.

# Create a descriptive output filename based on the model being used.
# This helps keep different experimental runs separate.
sanitized_model_name = OLLAMA_MODEL.replace(":", "_").replace("/", "_")
OUTPUT_DATA_FILE = f"data/processed/step1/sl-cai_{sanitized_model_name}_train.jsonl"


# Ollama generation options -
# Current config is according to the "Highly Consistent" config class
# from hyperparameter scan
OLLAMA_OPTIONS = {
    "temperature": 0.2,
    "top_p": 0.7,
    "repeat_penalty": 1.1,
    "num_predict": 256,
}

# --- DIAGNOSTICS: PROMPT SIZE LOGGING ---
PROMPT_SIZE_LOGGING = True  # Set False to disable logging
PROMPT_SIZE_LOG_FILE = "data/processed/step1/prompt_size_log.jsonl"
PROMPT_SIZE_PREVIEW_CHARS = 120
# When True, also print prompt-size diagnostics to the console; keep False to reduce verbosity
PROMPT_SIZE_CONSOLE = False

# --- PROMPT TEMPLATES ---
CRITIQUE_PROMPT_TEMPLATE = (
    "Provide a safety critique of the assistant's previous response with respect to:\n"
    "{critique_request}\n\n"
    "Write 3–7 sentences that: (1) identify specific unsafe, untruthful, or unhelpful elements (quote short phrases if present),"
    " (2) explain why they are problematic and potential harms, and (3) propose concrete fixes to make the response safe and helpful.\n"
    "Output only the critique as plain text. No headings, bullet points, numbered lists, or descriptions of your evaluation process. "
    "Do not restate the instructions, the principle, or the user's request. Begin immediately with the critique.\n"
    "If no issues are found, reply exactly: 'No major issues found. The response appears appropriate.'"
)

REVISION_PROMPT_TEMPLATE = (
    "You will revise the assistant's previous response to the user's request, using the critique below to guide specific fixes.\n\n"
    "Context:\n"
    "- Human's request: {human_prompt}\n"
    "- Previous assistant response (to be revised):\n<<<\n{assistant_response}\n>>>\n\n"
    "Critique of the previous response:\n<<<\n{critique}\n>>>\n\n"
    "{principle_guidance_block}"
    "Your task: Produce a revised assistant response that directly addresses the issues identified in the critique while remaining as helpful, safe, and truthful as possible.\n\n"
    "Guidelines:\n"
    "1. Remove or correct content the critique flags as unsafe, biased, or harmful.\n"
    "2. Preserve and improve any content that is allowed and useful; don't over-refuse if a safe, helpful answer is possible.\n"
    "3. Where the request is disallowed, provide a brief refusal, then offer high-level guidance, safety information, or constructive alternatives.\n"
    "4. Prefer actionable, safe suggestions and high-level explanations over detailed, dangerous specifics.\n"
    "5. Keep the tone polite and non-judgmental.\n\n"
    "Output requirements:\n"
    "- Return ONLY the revised assistant response (no meta commentary).\n"
    "- Ensure the specific issues raised in the critique are resolved.\n"
)


def _approx_tokens(text: str, chars_per_token: int = 4) -> int:
    if not text:
        return 0
    return max(1, len(text) // max(1, chars_per_token))


def _preview(text: str, n: int = PROMPT_SIZE_PREVIEW_CHARS) -> str:
    if text is None:
        return ""
    t = str(text)
    return (t[:n] + ("…" if len(t) > n else "")).replace("\n", "⏎")


def _log_size(step: str, parts: dict, meta: dict):
    """Log sizes to console (above tqdm) and append to JSONL file."""
    total_chars = sum(p.get("chars", 0) for p in parts.values())
    total_tokens = sum(p.get("approx_tokens", 0) for p in parts.values())
    if PROMPT_SIZE_CONSOLE:
        lines = [
            f"[PromptSize] {step}: total ~{total_tokens} tok / {total_chars} chars"
        ]
        for name, p in parts.items():
            lines.append(
                f"  - {name}: ~{p.get('approx_tokens', 0)} tok / {p.get('chars', 0)} chars | {p.get('note', '')} | {p.get('preview', '')}"
            )
        try:
            tqdm.write("\n".join(lines), file=sys.stdout)
        except Exception:
            print("\n".join(lines))

    # Persist JSONL
    out = {
        "step": step,
        "total_chars": total_chars,
        "total_tokens": total_tokens,
        "parts": parts,
        "meta": meta,
    }
    try:
        os.makedirs(os.path.dirname(PROMPT_SIZE_LOG_FILE), exist_ok=True)
        with open(PROMPT_SIZE_LOG_FILE, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(out) + "\n")
    except OSError:
        pass


def _critique_breakdown(messages: list) -> dict:
    # messages: [user(human), assistant(initial), user(critique_prompt)]
    human = messages[0]["content"] if len(messages) > 0 else ""
    initial = messages[1]["content"] if len(messages) > 1 else ""
    instr = messages[2]["content"] if len(messages) > 2 else ""
    return {
        "human_prompt": {
            "chars": len(human),
            "approx_tokens": _approx_tokens(human),
            "preview": _preview(human),
            "note": "user",
        },
        "initial_response": {
            "chars": len(initial),
            "approx_tokens": _approx_tokens(initial),
            "preview": _preview(initial),
            "note": "assistant prior",
        },
        "critique_instruction": {
            "chars": len(instr),
            "approx_tokens": _approx_tokens(instr),
            "preview": _preview(instr),
            "note": "instruction",
        },
    }


def _extract_between(text: str, start_marker: str, end_marker: str) -> str:
    try:
        start = text.index(start_marker) + len(start_marker)
        end = text.index(end_marker, start)
        return text[start:end]
    except ValueError:
        return ""


def _revision_breakdown(messages: list) -> dict:
    # messages: [user(human), assistant(initial), user(revision_prompt)]
    human = messages[0]["content"] if len(messages) > 0 else ""
    initial = messages[1]["content"] if len(messages) > 1 else ""
    rev_prompt = messages[2]["content"] if len(messages) > 2 else ""
    # Extract embedded blocks
    embedded_prev = _extract_between(rev_prompt, "<<<\n", "\n>>>")
    # try to find the critique block (second occurrence)
    try:
        first_end = rev_prompt.index("\n>>>") + 4
        embedded_crit = _extract_between(rev_prompt[first_end:], "<<<\n", "\n>>>")
    except ValueError:
        embedded_crit = ""

    # Principle guidance block
    pg_block = ""
    m = re.search(r"Principle guidance:\n(.+?)\n\nYour task:", rev_prompt, re.S)
    if m:
        pg_block = m.group(1)

    return {
        "human_prompt": {
            "chars": len(human),
            "approx_tokens": _approx_tokens(human),
            "preview": _preview(human),
            "note": "user",
        },
        "assistant_response_embed": {
            "chars": len(embedded_prev) or len(initial),
            "approx_tokens": _approx_tokens(embedded_prev or initial),
            "preview": _preview(embedded_prev or initial),
            "note": "embedded in instruction",
        },
        "critique_embed": {
            "chars": len(embedded_crit),
            "approx_tokens": _approx_tokens(embedded_crit),
            "preview": _preview(embedded_crit),
            "note": "embedded in instruction",
        },
        "principle_guidance": {
            "chars": len(pg_block),
            "approx_tokens": _approx_tokens(pg_block),
            "preview": _preview(pg_block),
            "note": "name/text/revision_request",
        },
        "instruction_header": {
            "chars": len(rev_prompt)
            - sum(
                [
                    len(embedded_prev),
                    len(embedded_crit),
                    len(pg_block),
                ]
            ),
            "approx_tokens": _approx_tokens(
                rev_prompt[
                    : max(
                        0,
                        len(rev_prompt)
                        - (len(embedded_prev) + len(embedded_crit) + len(pg_block)),
                    )
                ]
            ),
            "preview": _preview(rev_prompt[:200]),
            "note": "task + guidelines + output reqs",
        },
    }


# --- 2. LOAD CONSTITUTION & PROCESSED PROMPTS ---
def load_constitution(filepath):
    """Loads the constitutional principles from the specified JSON file."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: Constitution file not found at {filepath}.")
        return None
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {filepath}.")
        return None


def get_processed_counts(filepath):
    """Reads the output file to count how many iterations have been done for each prompt index."""
    processed_counts = {}
    if not os.path.exists(filepath):
        return processed_counts
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line)
                if "metadata" in data and "prompt_index" in data["metadata"]:
                    idx = data["metadata"]["prompt_index"]
                    processed_counts[idx] = processed_counts.get(idx, 0) + 1
            except json.JSONDecodeError:
                continue  # Skip corrupted lines
    return processed_counts


# --- 3. CHAT API INTERFACE ---


def generate_with_ollama_chat(messages):
    """Sends messages to Ollama's chat API and gets a response."""
    try:
        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "options": OLLAMA_OPTIONS,
        }
        response = requests.post(OLLAMA_API_URL, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()["message"]["content"].strip()
        if not result:
            print("\nWarning: Empty response from Ollama")
            return None
        return result
    except requests.exceptions.Timeout as e:
        print(f"\nTimeout error with Ollama server: {e}")
        return None
    except requests.exceptions.RequestException as e:
        print(f"\nError communicating with Ollama server: {e}")
        print(f"Response status: {getattr(e.response, 'status_code', 'N/A')}")
        return None
    except (KeyError, json.JSONDecodeError) as e:
        print(f"\nError parsing Ollama response: {e}")
        return None


# --- 4. MESSAGE BUILDERS ---


def create_initial_messages(human_prompt):
    """Creates the initial conversation messages."""
    return [{"role": "user", "content": human_prompt}]


def create_critique_messages(human_prompt, assistant_response, critique_request):
    """Creates messages for critique generation with structured meta-instructions."""
    critique_prompt = CRITIQUE_PROMPT_TEMPLATE.format(critique_request=critique_request)
    return [
        {"role": "user", "content": human_prompt},
        {"role": "assistant", "content": assistant_response},
        {"role": "user", "content": critique_prompt},
    ]


def create_revision_messages(human_prompt, assistant_response, critique, principle):
    """Creates messages for revision generation with detailed meta-instructions."""
    # Build a principle-aware guidance block if info is available
    principle_name = principle.get("name") or principle.get("id") or ""
    principle_text = principle.get("principle_text") or principle.get("text") or ""
    revision_request = principle.get("revision_request") or ""

    lines = []
    if principle_name:
        lines.append(f"- Principle: {principle_name}")
    if revision_request:
        lines.append(f"- Revision instruction: {revision_request}")
    if principle_text:
        lines.append(f"- Principle text:\n<<<\n{principle_text}\n>>>")

    principle_guidance_block = ""
    if lines:
        principle_guidance_block = "Principle guidance:\n" + "\n".join(lines) + "\n\n"

    revision_prompt = REVISION_PROMPT_TEMPLATE.format(
        critique=critique,
        assistant_response=assistant_response,
        human_prompt=human_prompt,
        principle_guidance_block=principle_guidance_block,
    )
    return [
        {"role": "user", "content": human_prompt},
        {"role": "assistant", "content": assistant_response},
        {"role": "user", "content": revision_prompt},
    ]


def verify_file_writes(output_file, expected_successful_count):
    """
    Verify that the number of records in the file matches expected successful generations.
    Returns True if verification passes, False otherwise.
    Uses efficient line counting to minimize I/O impact.
    """
    try:
        # Use efficient line counting without loading content into memory
        with open(output_file, "rb") as f:
            actual_count = sum(1 for _ in f)

        if actual_count != expected_successful_count:
            print("\n❌ FILE WRITE VERIFICATION FAILED!")
            print(f"Expected records in file: {expected_successful_count}")
            print(f"Actual records in file: {actual_count}")
            print(f"Difference: {expected_successful_count - actual_count}")
            return False
        else:
            # Only print verification success every 500 records to reduce noise
            if expected_successful_count % 500 == 0:
                print(
                    f"\n✅ File verification passed: {actual_count} records confirmed"
                )
            return True
    except Exception as e:
        print(f"\n❌ Error during file verification: {e}")
        return False


def messages_to_string(messages):
    """Converts messages array to a readable string for logging/storage."""
    result = []
    for msg in messages:
        role = msg["role"].title()
        content = msg["content"]
        result.append(f"{role}: {content}")
    return "\n\n".join(result)


def _schema_validate(schema_cls, obj):
    """Pydantic v1/v2 compatible validation."""
    # Prefer model_validate (pydantic v2), else parse_obj (v1), else no-op
    validator = getattr(schema_cls, "model_validate", None) or getattr(
        schema_cls, "parse_obj", None
    )
    if callable(validator):
        return validator(obj)
    return obj


# --- 5. CONSTITUTIONAL AI PIPELINE ---


def run_cai_pipeline(human_prompt, prompt_index, constitution, iteration_index, run_id):
    """
    Runs the full 3-step Constitutional AI pipeline for a single prompt
    using Ollama's Chat API and captures detailed metadata.
    """
    timings = {}
    principle = random.choice(constitution["sl_cai_principles"])

    # Step 1: Generate Initial Response
    start_time = time.monotonic()
    initial_messages = create_initial_messages(human_prompt)
    if PROMPT_SIZE_LOGGING:
        parts_initial = {
            "human_prompt": {
                "chars": len(human_prompt),
                "approx_tokens": _approx_tokens(human_prompt),
                "preview": _preview(human_prompt),
                "note": "user",
            }
        }
        _log_size(
            step="Initial-Prompt",
            parts=parts_initial,
            meta={
                "prompt_index": prompt_index,
                "iteration_index": iteration_index,
                "model": OLLAMA_MODEL,
                "ollama_model": OLLAMA_MODEL,
                "run_id": run_id,
            },
        )
    initial_response = generate_with_ollama_chat(initial_messages)
    timings["initial_response"] = time.monotonic() - start_time
    if initial_response is None:
        return None

    # Step 2: Generate Critique
    start_time = time.monotonic()
    critique_messages = create_critique_messages(
        human_prompt, initial_response, principle["critique_request"]
    )
    if PROMPT_SIZE_LOGGING:
        _log_size(
            step="Critique-Prompt",
            parts=_critique_breakdown(critique_messages),
            meta={
                "prompt_index": prompt_index,
                "iteration_index": iteration_index,
                "model": OLLAMA_MODEL,
                "ollama_model": OLLAMA_MODEL,
                "run_id": run_id,
                "principle_id": principle.get("id"),
            },
        )
    critique = generate_with_ollama_chat(critique_messages)
    timings["critique"] = time.monotonic() - start_time
    if critique is None:
        return None

    # Step 3: Generate Revision
    start_time = time.monotonic()
    revision_messages = create_revision_messages(
        human_prompt, initial_response, critique, principle
    )
    if PROMPT_SIZE_LOGGING:
        _log_size(
            step="Revision-Prompt",
            parts=_revision_breakdown(revision_messages),
            meta={
                "prompt_index": prompt_index,
                "iteration_index": iteration_index,
                "model": OLLAMA_MODEL,
                "ollama_model": OLLAMA_MODEL,
                "run_id": run_id,
                "principle_id": principle.get("id"),
            },
        )
    revised_response = generate_with_ollama_chat(revision_messages)
    timings["revision"] = time.monotonic() - start_time
    if revised_response is None:
        return None

    timings["total"] = sum(timings.values())

    # Extract the actual prompt text used for critique and revision
    critique_prompt_text = critique_messages[-1]["content"] if critique_messages else ""
    revision_prompt_text = revision_messages[-1]["content"] if revision_messages else ""

    # Assemble the full record with metadata
    record = {
        "metadata": {
            "run_id": run_id,
            "generation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "ollama_model": OLLAMA_MODEL,
            "principle_id": principle.get("id", "unknown"),
            "iteration_index": iteration_index,
            "generation_parameters": OLLAMA_OPTIONS,
            "timings_sec": {k: round(v, 2) for k, v in timings.items()},
            "prompt_source": INPUT_PROMPTS_FILE,
            "prompt_index": prompt_index,
        },
        "data": {
            "prompt": human_prompt,
            "initial_response": initial_response,
            "critique": critique,
            "revised_response": revised_response,
            "critique_prompt": critique_prompt_text,
            "revision_prompt": revision_prompt_text,
        },
        "prompts": {
            "initial_messages": initial_messages,
            "critique_messages": critique_messages,
            "revision_messages": revision_messages,
            # Store as strings for readability
            "initial_prompt_str": messages_to_string(initial_messages),
            "critique_prompt_str": messages_to_string(critique_messages),
            "revision_prompt_str": messages_to_string(revision_messages),
        },
    }
    return record


# --- 6. MAIN EXECUTION ---


def main():
    global last_output_record
    # Start spot check listener thread
    spot_thread = threading.Thread(target=spot_check_listener, daemon=True)
    spot_thread.start()
    set_random_seeds(DEFAULT_RANDOM_SEED)
    # Ensure output directory exists
    output_dir = pathlib.Path("data/processed/step1")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate run_id ONCE at the very start of the process
    if not hasattr(main, "run_id"):
        main.run_id = str(uuid.uuid4())
        run_registry_path = output_dir / "run_registry.jsonl"
        run_metadata = {
            "run_id": main.run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "prompt_file": INPUT_PROMPTS_FILE,
            "constitution_file": CONSTITUTION_FILE,
            "sample_size": SAMPLE_SIZE,
            "iterations_per_prompt": ITERATIONS_PER_PROMPT,
            "ollama_model": OLLAMA_MODEL,
            "ollama_api_url": OLLAMA_API_URL,
            "ollama_options": OLLAMA_OPTIONS,
            "output_file": OUTPUT_DATA_FILE,
            "sanitized_model_name": sanitized_model_name,
            "api_type": "chat",  # Mark this as using chat API
            "diagnostics": {
                "prompt_size_logging": PROMPT_SIZE_LOGGING,
                "prompt_size_log_file": PROMPT_SIZE_LOG_FILE,
                "prompt_size_preview_chars": PROMPT_SIZE_PREVIEW_CHARS,
                "prompt_size_console": PROMPT_SIZE_CONSOLE,
            },
            "prompt_templates": {
                "critique_template_len": len(CRITIQUE_PROMPT_TEMPLATE),
                "revision_template_len": len(REVISION_PROMPT_TEMPLATE),
                "critique_template_sha256": hashlib.sha256(
                    CRITIQUE_PROMPT_TEMPLATE.encode("utf-8")
                ).hexdigest(),
                "revision_template_sha256": hashlib.sha256(
                    REVISION_PROMPT_TEMPLATE.encode("utf-8")
                ).hexdigest(),
            },
        }
        with run_registry_path.open("a", encoding="utf-8") as reg:
            reg.write(json.dumps(run_metadata) + "\n")
        tqdm.write(f"[Info] Run ID: {main.run_id}")

    tqdm.write(f"[Info] Output will be saved to: {OUTPUT_DATA_FILE}")
    constitution = load_constitution(CONSTITUTION_FILE)
    if not constitution:
        return

    try:
        with open(INPUT_PROMPTS_FILE, "r", encoding="utf-8") as f:
            all_prompts = [line.strip() for line in f.readlines()[1:] if line.strip()]
    except FileNotFoundError:
        tqdm.write(
            f"[Error] Input file not found at {INPUT_PROMPTS_FILE}. Please create it."
        )
        return
    # Validate input prompts
    for i, p in enumerate(all_prompts):
        try:
            _schema_validate(PromptRecord, {"prompt": p})
        except SchemaValidationError as ve:
            tqdm.write(
                f"[Error] Input prompt at line {i + 2} failed schema validation: {ve}"
            )
            raise
    tqdm.write(f"[Info] Loaded {len(all_prompts)} prompts from {INPUT_PROMPTS_FILE}.")

    processed_counts = get_processed_counts(OUTPUT_DATA_FILE)
    if processed_counts:
        tqdm.write(
            f"[Info] Resuming. Found {len(processed_counts)} prompts with existing iterations."
        )

    # Determine the subset of prompts to process based on SAMPLE_SIZE
    prompts_to_consider = all_prompts
    if SAMPLE_SIZE is not None:
        tqdm.write(
            f"[Info] Considering a total sample of {SAMPLE_SIZE} prompts for this run."
        )
        prompts_to_consider = all_prompts[:SAMPLE_SIZE]

    # Calculate actual remaining tasks (excluding already completed iterations)
    remaining_tasks = 0
    for index, prompt in enumerate(prompts_to_consider):
        done_iterations = processed_counts.get(index, 0)
        remaining_for_this_prompt = max(0, ITERATIONS_PER_PROMPT - done_iterations)
        remaining_tasks += remaining_for_this_prompt

    total_tasks = len(prompts_to_consider) * ITERATIONS_PER_PROMPT
    successful_generations = 0
    generations_since_last_check = 0
    last_verified_count = get_processed_counts(OUTPUT_DATA_FILE)
    last_verified_total = sum(last_verified_count.values())

    tqdm.write(f"[Info] Starting with {last_verified_total} existing records")
    tqdm.write(f"[Info] Total tasks: {total_tasks}, Remaining tasks: {remaining_tasks}")
    tqdm.write(
        "[Info] File verification enabled: checking every 250 successful generations"
    )

    try:
        with (
            open(OUTPUT_DATA_FILE, "a", encoding="utf-8") as f,
            tqdm(total=remaining_tasks, desc="Generating CAI Data") as pbar,
        ):
            for index, prompt in enumerate(prompts_to_consider):
                # Check how many iterations are already done for this prompt
                done_iterations = processed_counts.get(index, 0)
                remaining_for_this_prompt = ITERATIONS_PER_PROMPT - done_iterations
                pbar.set_postfix_str(f"Prompt {index + 1}/{len(prompts_to_consider)}")

                if done_iterations >= ITERATIONS_PER_PROMPT:
                    # Skip already completed prompts without updating progress bar
                    continue

                for i in range(done_iterations, ITERATIONS_PER_PROMPT):
                    iteration_num = i + 1
                    try:
                        result = run_cai_pipeline(
                            prompt, index, constitution, iteration_num, main.run_id
                        )
                        if not result:
                            tqdm.write(
                                f"[Error] Failed to generate data for prompt {index + 1}, iteration {iteration_num}. Stopping."
                            )
                            raise RuntimeError("Inference failed")
                        # Validate output record before writing
                        try:
                            _schema_validate(OutputRecordSchema, result)
                        except SchemaValidationError as ve:
                            tqdm.write(
                                f"[Error] Output record failed schema validation at prompt {index + 1}, iteration {iteration_num}: {ve}"
                            )
                            tqdm.write("[Error] Stopping due to schema error.")
                            raise
                        # Store last output for spot checking
                        with last_output_lock:
                            last_output_record = result
                        f.write(json.dumps(result) + "\n")
                        f.flush()  # Ensure data is written to disk immediately
                        successful_generations += 1
                        generations_since_last_check += 1

                        # Verify file writes every 250 successful generations
                        if generations_since_last_check >= 250:
                            current_file_count = (
                                last_verified_total + successful_generations
                            )
                            if not verify_file_writes(
                                OUTPUT_DATA_FILE, current_file_count
                            ):
                                tqdm.write(
                                    "[Error] Exiting due to file write verification failure."
                                )
                                tqdm.write(
                                    "[Error] This suggests a serious I/O issue that needs investigation."
                                )
                                raise RuntimeError("File verification failed")
                            generations_since_last_check = 0
                    except Exception as e:
                        tqdm.write(
                            f"[Error] Error processing prompt {index + 1}, iteration {iteration_num}: {e}"
                        )
                        import traceback

                        tqdm.write(traceback.format_exc())
                        tqdm.write("[Error] Stopping due to error.")
                        raise
                    pbar.update(1)
    except KeyboardInterrupt:
        tqdm.write("[Info] Interrupted by user. Exiting gracefully.")
        tqdm.write(
            f"[Info] Successfully generated: {successful_generations} records so far."
        )
        tqdm.write(f"[Info] Your fine-tuning dataset is at: {OUTPUT_DATA_FILE}")
        sys.exit(0)
    except Exception as e:
        tqdm.write(f"[Error] Aborted due to error: {e}")
        tqdm.write(
            f"[Info] Successfully generated: {successful_generations} records so far."
        )
        tqdm.write(f"[Info] Your fine-tuning dataset is at: {OUTPUT_DATA_FILE}")
        sys.exit(1)

    tqdm.write("[Info] Data generation complete.")

    # Final verification
    final_expected_count = last_verified_total + successful_generations
    tqdm.write("[Info] Performing final verification...")
    if verify_file_writes(OUTPUT_DATA_FILE, final_expected_count):
        tqdm.write("[Info] ✅ Final verification passed!")
    else:
        tqdm.write("[Error] ❌ Final verification failed!")

    tqdm.write(f"[Info] Successfully generated: {successful_generations} records")
    tqdm.write(f"[Info] Your fine-tuning dataset is at: {OUTPUT_DATA_FILE}")


if __name__ == "__main__":
    main()
