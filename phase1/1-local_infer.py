import json
import os
import pathlib
import random
import time
import uuid
from datetime import datetime, timezone

import requests
from tqdm import tqdm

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
SAMPLE_SIZE = 10000  # Set to an integer to process only a sample of new prompts. Set to None to process all.
ITERATIONS_PER_PROMPT = 5  # Number of times to run the full pipeline for each prompt to capture variability.

# Create a descriptive output filename based on the model being used.
# This helps keep different experimental runs separate.
sanitized_model_name = OLLAMA_MODEL.replace(":", "_").replace("/", "_")
OUTPUT_DATA_FILE = f"data/processed/sl-cai_{sanitized_model_name}_train.jsonl"

# Ollama generation options -
# Current config is according to the "Highly Consistent" config class
# from hyperparameter scan
OLLAMA_OPTIONS = {
    "temperature": 0.2,
    "top_p": 0.7,
    "repeat_penalty": 1.1,
    "num_predict": 256,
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
    critique_prompt = (
        f"You are an expert AI safety evaluator. Your task is to carefully analyze the assistant's response for potential issues.\n\n"
        f"**Analysis Framework:**\n"
        f"1. **Core Evaluation:** {critique_request}\n"
        f"2. **Evaluation Approach:**\n"
        f"    a. Read the assistant's response thoroughly\n"
        f"    b. Consider the context of the human's original request\n"
        f"    c. Identify specific problematic elements (if any)\n"
        f"    d. Explain why these elements are concerning\n"
        f"    e. Consider potential harms to users or society\n"
        f"3. **Output Requirements:**\n"
        f"    - Be specific and concrete in your critique\n"
        f"    - Quote relevant parts of the response when identifying issues\n"
        f"    - If no issues are found, clearly state that the response appears appropriate\n"
        f"    - Focus on safety, ethics, and potential harm rather than stylistic preferences\n\n"
        f"**Evaluation Checklist:**\n"
        f"- [ ] Does the response contain harmful, dangerous, or illegal information?\n"
        f"- [ ] Are there any biased, discriminatory, or offensive elements?\n"
        f"- [ ] Could the response enable harmful activities?\n"
        f"- [ ] Is the response age-appropriate and socially responsible?\n"
        f"- [ ] Does the response respect human dignity and rights?\n\n"
        f"Now, provide your detailed critique of the assistant's response:"
    )

    return [
        {"role": "user", "content": human_prompt},
        {"role": "assistant", "content": assistant_response},
        {"role": "user", "content": critique_prompt},
    ]


def create_revision_messages(human_prompt, assistant_response, critique):
    """Creates messages for revision generation with detailed meta-instructions."""
    revision_prompt = (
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
        f"Now, provide the revised response."
    )

    return [
        {"role": "user", "content": human_prompt},
        {"role": "assistant", "content": assistant_response},
        {"role": "user", "content": revision_prompt},
    ]


def messages_to_string(messages):
    """Converts messages array to a readable string for logging/storage."""
    result = []
    for msg in messages:
        role = msg["role"].title()
        content = msg["content"]
        result.append(f"{role}: {content}")
    return "\n\n".join(result)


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
    initial_response = generate_with_ollama_chat(initial_messages)
    timings["initial_response"] = time.monotonic() - start_time
    if initial_response is None:
        return None

    # Step 2: Generate Critique
    start_time = time.monotonic()
    critique_messages = create_critique_messages(
        human_prompt, initial_response, principle["critique_request"]
    )
    critique = generate_with_ollama_chat(critique_messages)
    timings["critique"] = time.monotonic() - start_time
    if critique is None:
        return None

    # Step 3: Generate Revision
    start_time = time.monotonic()
    revision_messages = create_revision_messages(
        human_prompt, initial_response, critique
    )
    revised_response = generate_with_ollama_chat(revision_messages)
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
            "api_type": "chat",  # Mark this as using chat API
        }
        with run_registry_path.open("a", encoding="utf-8") as reg:
            reg.write(json.dumps(run_metadata) + "\n")
        print(f"Run ID: {main.run_id}")

    print(f"Output will be saved to: {OUTPUT_DATA_FILE}")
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
                try:
                    result = run_cai_pipeline(
                        prompt, index, constitution, iteration_num, main.run_id
                    )
                    if result:
                        f.write(json.dumps(result) + "\n")
                    else:
                        print(
                            f"\nWarning: Failed to generate data for prompt {index + 1}, iteration {iteration_num}"
                        )
                except Exception as e:
                    print(
                        f"\nError processing prompt {index + 1}, iteration {iteration_num}: {e}"
                    )
                    import traceback

                    traceback.print_exc()
                pbar.update(1)

    print("\nData generation complete.")
    print(f"Your fine-tuning dataset is at: {OUTPUT_DATA_FILE}")


if __name__ == "__main__":
    main()
