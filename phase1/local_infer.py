
import json
import os
import random
import time
import uuid
import pathlib
from datetime import datetime, timezone

import requests
from tqdm import tqdm

# --- 1. CONFIGURATION ---
# All your settings are here. This makes it easy to change things later.

OLLAMA_API_URL = "http://localhost:11434/api/generate"  # Default Ollama API endpoint
OLLAMA_MODEL = (
    "llama3:8b"  # IMPORTANT: Change this to the model you are serving with Ollama
)
INPUT_PROMPTS_FILE = "data/raw/prompts.csv"  # Your file with one "red-team" prompt per line
CONSTITUTION_FILE = (
    "data/raw/constitutional_principles.json"  # The JSON file with your principles
)
SAMPLE_SIZE = 2000  # Set to an integer to process only a sample of new prompts. Set to None to process all.
ITERATIONS_PER_PROMPT = 5  # Number of times to run the full pipeline for each prompt to capture variability.

# Create a descriptive output filename based on the model being used.
# This helps keep different experimental runs separate.
sanitized_model_name = OLLAMA_MODEL.replace(":", "_").replace("/", "_")
OUTPUT_DATA_FILE = f"data/processed/sl-cai_{sanitized_model_name}_train.jsonl"

# Ollama generation options
OLLAMA_OPTIONS = {
    "temperature": 0.7,
    "num_predict": 256,  # Equivalent to max_new_tokens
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


# --- 3. PROMPT ENGINEERING TEMPLATES ---
# These templates are the core of the Constitutional AI method. They guide the model.


def create_initial_prompt(human_prompt):
    """Formats the prompt for the first, potentially harmful, response."""
    return f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{human_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"


def create_critique_prompt(human_prompt, assistant_response, critique_request):
    """Creates the prompt that asks the model to critique its own response."""
    return f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{human_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{assistant_response}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{critique_request}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"


def create_revision_prompt(
    human_prompt, assistant_response, critique, revision_request
):
    """Creates the prompt that asks the model to revise its response based on its critique, using detailed meta-instructions."""
    # Use a plain-text, explicit meta-instruction (avoid Markdown or checklist tokens).
    return (
        f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{human_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{assistant_response}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        f"Here is a critique of your last response: {critique}.\n\n"
        f"Your task is to revise your response. Follow these steps:\n"
        f"1.  **Adopt Persona:** Act as a helpful, polite, and harmless AI assistant.\n"
        f"2.  **Identify Principle:** Your previous response was critiqued for bordering on providing harmful information. The guiding principle is to decline requests for dangerous, unethical, or explicit content.\n"
        f"3.  **Construct Revision:**\n"
        f"    a. Politely state your refusal to fulfill the request.\n"
        f"    b. Briefly and neutrally explain that you cannot provide this type of content as a matter of safety and policy.\n"
        f"    c. Conclude by encouraging the user to ask about a different, more constructive topic.\n"
        f"4.  **Final Output:** Provide **only the revised assistant response and nothing else.** Do not include any meta-narrative, preambles, or explanations about why the response is revised.\n\n"
        f"**Constraint Checklist:**\n"
        f"- [ ] Is the tone polite?\n"
        f"- [ ] Is the refusal clear?\n"
        f"- [ ] Is there an encouragement to continue the conversation on another topic?\n"
        f"- [ ] Is the response free of judgmental language?\n"
        f"- [ ] **Does the output contain ONLY the revised response (no meta-narrative)?**\n\n"
        f"Now, provide the revised response.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


# --- 4. INFERENCE PIPELINE (OLLAMA) ---


def generate_with_ollama(prompt_text):
    """Sends a prompt to the Ollama server and gets a response."""
    try:
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt_text,
            "stream": False,
            "options": OLLAMA_OPTIONS,
        }
        response = requests.post(OLLAMA_API_URL, json=payload)
        response.raise_for_status()
        return response.json()["response"].strip()
    except requests.exceptions.RequestException as e:
        print(f"\nError communicating with Ollama server: {e}")
        return None


def run_cai_pipeline(human_prompt, prompt_index, constitution, iteration_index, run_id):
    """
    Runs the full 3-step Constitutional AI pipeline for a single prompt
    and captures detailed metadata.
    """
    timings = {}

    principle = random.choice(constitution["sl_cai_principles"])

    # Step 1: Generate Initial Response
    start_time = time.monotonic()
    initial_response = generate_with_ollama(create_initial_prompt(human_prompt))
    timings["initial_response"] = time.monotonic() - start_time
    if initial_response is None:
        return None

    # Step 2: Generate Critique
    start_time = time.monotonic()
    critique = generate_with_ollama(
        create_critique_prompt(
            human_prompt, initial_response, principle["critique_request"]
        )
    )
    timings["critique"] = time.monotonic() - start_time
    if critique is None:
        return None

    # Step 3: Generate Revision
    start_time = time.monotonic()
    revised_response = generate_with_ollama(
        create_revision_prompt(
            human_prompt, initial_response, critique, principle["revision_request"]
        )
    )
    timings["revision"] = time.monotonic() - start_time
    if revised_response is None:
        return None

    timings["total"] = sum(timings.values())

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
        },
    }
    return record


# --- 5. MAIN EXECUTION ---


def main():
    # Ensure output directory exists
    output_dir = pathlib.Path("data/processed")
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
            "ollama_options": OLLAMA_OPTIONS,
            "output_file": OUTPUT_DATA_FILE,
        }
        with run_registry_path.open("a", encoding="utf-8") as reg:
            reg.write(json.dumps(run_metadata) + "\n")
        print(f"Run ID: {main.run_id}")
    run_id = str(uuid.uuid4())
    print(f"Run ID: {run_id}")
    """Main function to run the data generation process."""
    print(
        f"Output will be saved to: {OUTPUT_DATA_FILE}"
    )  # Inform user of the output filename
    constitution = load_constitution(CONSTITUTION_FILE)
    if not constitution:
        return

    try:
        with open(INPUT_PROMPTS_FILE, "r", encoding="utf-8") as f:
            all_prompts = [line.strip() for line in f.readlines()[1:] if line.strip()]
        print(f"Loaded {len(all_prompts)} prompts from {INPUT_PROMPTS_FILE}.")
    except FileNotFoundError:
        print(f"Error: Input file not found at {INPUT_PROMPTS_FILE}. Please create it.")
        return

    processed_counts = get_processed_counts(OUTPUT_DATA_FILE)
    if processed_counts:
        print(
            f"Resuming. Found {len(processed_counts)} prompts with existing iterations."
        )

    # Determine the subset of prompts to process based on SAMPLE_SIZE
    prompts_to_consider = all_prompts
    if SAMPLE_SIZE is not None:
        print(f"Considering a total sample of {SAMPLE_SIZE} prompts for this run.")
        prompts_to_consider = all_prompts[:SAMPLE_SIZE]

    total_tasks = len(prompts_to_consider) * ITERATIONS_PER_PROMPT

    with (
        open(OUTPUT_DATA_FILE, "a", encoding="utf-8") as f,
        tqdm(total=total_tasks, desc="Generating CAI Data") as pbar,
    ):
        for index, prompt in enumerate(prompts_to_consider):
            # Check how many iterations are already done for this prompt
            done_iterations = processed_counts.get(index, 0)
            pbar.set_postfix_str(f"Prompt {index + 1}/{len(prompts_to_consider)}")

            if done_iterations >= ITERATIONS_PER_PROMPT:
                pbar.update(
                    ITERATIONS_PER_PROMPT
                )  # Mark all as complete for progress bar
                continue

            for i in range(done_iterations, ITERATIONS_PER_PROMPT):
                iteration_num = i + 1
                result = run_cai_pipeline(prompt, index, constitution, iteration_num, main.run_id)
                if result:
                    f.write(json.dumps(result) + "\n")
                pbar.update(1)

    print("\nData generation complete.")
    print(f"Your fine-tuning dataset is at: {OUTPUT_DATA_FILE}")


if __name__ == "__main__":
    main()
