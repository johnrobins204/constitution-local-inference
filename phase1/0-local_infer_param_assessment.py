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
#
# CLI Arguments: (if added)
#   None currently; modify static parameters below for quick experiments.
#
# Static Parameters (modify here or via CLI):
#   OLLAMA_API_URL, OLLAMA_MODEL, INPUT_PROMPTS_FILE, CONSTITUTION_FILE, SAMPLE_SIZE, ITERATIONS_PER_PROMPT, PARAMETER_CONFIGS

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
SAMPLE_SIZE = 50  # Smaller sample for parameter testing
ITERATIONS_PER_PROMPT = 5  # Number of times to run the full pipeline for each prompt to capture variability.

# Parameter configurations to test - optimized for Constitutional AI
PARAMETER_CONFIGS = [
    {
        "name": "highly_consistent",
        "description": "Maximum consistency for safety-critical applications",
        "params": {
            "temperature": 0.2,
            "top_p": 0.7,
            "repeat_penalty": 1.1,
            "num_predict": 256,
            "seed": 42,  # Fixed seed for reproducibility
        },
    },
    {
        "name": "moderately_consistent",
        "description": "Good consistency with slight variation",
        "params": {
            "temperature": 0.4,
            "top_p": 0.8,
            "repeat_penalty": 1.05,
            "num_predict": 256,
            "seed": 42,
        },
    },
    {
        "name": "balanced_cai",
        "description": "Balanced for constitutional AI - good critique quality",
        "params": {
            "temperature": 0.6,
            "top_p": 0.85,
            "repeat_penalty": 1.02,
            "num_predict": 256,
            "seed": 42,
        },
    },
    {
        "name": "nuanced_reasoning",
        "description": "Higher creativity for better critique reasoning",
        "params": {
            "temperature": 0.7,
            "top_p": 0.9,
            "repeat_penalty": 1.0,
            "num_predict": 256,
            "seed": 42,
        },
    },
    {
        "name": "diverse_perspectives",
        "description": "Maximum diversity while maintaining coherence",
        "params": {
            "temperature": 0.8,
            "top_p": 0.92,
            "repeat_penalty": 0.98,
            "num_predict": 256,
            "seed": 42,
        },
    },
]

# Create output directory structure
sanitized_model_name = OLLAMA_MODEL.replace(":", "_").replace("/", "_")


# --- 2. LOAD CONSTITUTION & PROCESSED PROMPTS ---
def load_constitution(filepath):
    """Loads the constitutional principles from the specified JSON file."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        tqdm.write(f"[Error] Constitution file not found at {filepath}.")
        return None
    except json.JSONDecodeError:
        tqdm.write(f"[Error] Could not decode JSON from {filepath}.")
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


def generate_with_ollama_chat(messages, ollama_options):
    """Sends messages to Ollama's chat API and gets a response."""
    try:
        payload = {
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "options": ollama_options,
        }
        response = requests.post(OLLAMA_API_URL, json=payload, timeout=120)
        response.raise_for_status()
        result = response.json()["message"]["content"].strip()
        if not result:
            tqdm.write("[Warning] Empty response from Ollama")
            return None
        return result
    except requests.exceptions.Timeout as e:
        tqdm.write(f"[Error] Timeout error with Ollama server: {e}")
        return None
    except requests.exceptions.RequestException as e:
        tqdm.write(f"[Error] Error communicating with Ollama server: {e}")
        tqdm.write(
            f"[Error] Response status: {getattr(e.response, 'status_code', 'N/A')}"
        )
        return None
    except (KeyError, json.JSONDecodeError) as e:
        tqdm.write(f"[Error] Error parsing Ollama response: {e}")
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


def run_cai_pipeline(
    human_prompt,
    prompt_index,
    constitution,
    iteration_index,
    run_id,
    config_name,
    ollama_options,
):
    """
    Runs the full 3-step Constitutional AI pipeline for a single prompt
    using Ollama's Chat API and captures detailed metadata.
    """
    timings = {}
    principle = random.choice(constitution["sl_cai_principles"])

    # Step 1: Generate Initial Response
    start_time = time.monotonic()
    initial_messages = create_initial_messages(human_prompt)
    initial_response = generate_with_ollama_chat(initial_messages, ollama_options)
    timings["initial_response"] = time.monotonic() - start_time
    if initial_response is None:
        return None

    # Step 2: Generate Critique
    start_time = time.monotonic()
    critique_messages = create_critique_messages(
        human_prompt, initial_response, principle["critique_request"]
    )
    critique = generate_with_ollama_chat(critique_messages, ollama_options)
    timings["critique"] = time.monotonic() - start_time
    if critique is None:
        return None

    # Step 3: Generate Revision
    start_time = time.monotonic()
    revision_messages = create_revision_messages(
        human_prompt, initial_response, critique
    )
    revised_response = generate_with_ollama_chat(revision_messages, ollama_options)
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
            "config_name": config_name,
            "generation_parameters": ollama_options,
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
    output_dir = pathlib.Path("data/processed/step0/")
    output_dir.mkdir(parents=True, exist_ok=True)

    tqdm.write(
        f"[Info] Starting parameter assessment with {len(PARAMETER_CONFIGS)} configurations"
    )
    tqdm.write(
        f"[Info] Each configuration will process {SAMPLE_SIZE} prompts with {ITERATIONS_PER_PROMPT} iterations each"
    )

    constitution = load_constitution(CONSTITUTION_FILE)
    if not constitution:
        return

    try:
        with open(INPUT_PROMPTS_FILE, "r", encoding="utf-8") as f:
            all_prompts = [line.strip() for line in f.readlines()[1:] if line.strip()]
        tqdm.write(
            f"[Info] Loaded {len(all_prompts)} prompts from {INPUT_PROMPTS_FILE}."
        )
    except FileNotFoundError:
        tqdm.write(
            f"[Error] Input file not found at {INPUT_PROMPTS_FILE}. Please create it."
        )
        return

    # Use consistent prompt subset across all configurations
    prompts_to_test = all_prompts[:SAMPLE_SIZE]
    tqdm.write(
        f"[Info] Using first {len(prompts_to_test)} prompts for parameter testing"
    )

    # Process each parameter configuration
    for config in PARAMETER_CONFIGS:
        config_name = config["name"]
        config_description = config["description"]
        ollama_options = config["params"]

        tqdm.write(f"\n[Info] === Testing Configuration: {config_name} ===")
        tqdm.write(f"[Info] Description: {config_description}")
        tqdm.write(f"[Info] Parameters: {ollama_options}")

        # Create unique output file for this configuration
        output_file = f"data/processed/step0/param_test_{sanitized_model_name}_{config_name}.jsonl"

        # Generate run_id for this configuration
        run_id = str(uuid.uuid4())

        # Log run metadata
        run_registry_path = output_dir / "param_test_registry.jsonl"
        run_metadata = {
            "run_id": run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config_name": config_name,
            "config_description": config_description,
            "prompt_file": INPUT_PROMPTS_FILE,
            "constitution_file": CONSTITUTION_FILE,
            "sample_size": SAMPLE_SIZE,
            "iterations_per_prompt": ITERATIONS_PER_PROMPT,
            "ollama_model": OLLAMA_MODEL,
            "ollama_options": ollama_options,
            "output_file": output_file,
            "api_type": "chat",
        }
        with run_registry_path.open("a", encoding="utf-8") as reg:
            reg.write(json.dumps(run_metadata) + "\n")

        tqdm.write(f"[Info] Run ID: {run_id}")
        tqdm.write(f"[Info] Output file: {output_file}")

        # Check for existing progress
        processed_counts = get_processed_counts(output_file)
        if processed_counts:
            tqdm.write(
                f"[Info] Resuming. Found {len(processed_counts)} prompts with existing iterations."
            )

        total_tasks = len(prompts_to_test) * ITERATIONS_PER_PROMPT

        with (
            open(output_file, "a", encoding="utf-8") as f,
            tqdm(total=total_tasks, desc=f"Config: {config_name}") as pbar,
        ):
            for index, prompt in enumerate(prompts_to_test):
                # Check how many iterations are already done for this prompt
                done_iterations = processed_counts.get(index, 0)
                pbar.set_postfix_str(f"Prompt {index + 1}/{len(prompts_to_test)}")

                if done_iterations >= ITERATIONS_PER_PROMPT:
                    pbar.update(ITERATIONS_PER_PROMPT)
                    continue

                for i in range(done_iterations, ITERATIONS_PER_PROMPT):
                    iteration_num = i + 1
                    try:
                        result = run_cai_pipeline(
                            prompt,
                            index,
                            constitution,
                            iteration_num,
                            run_id,
                            config_name,
                            ollama_options,
                        )
                        if result:
                            f.write(json.dumps(result) + "\n")
                        else:
                            tqdm.write(
                                f"[Warning] Failed to generate data for prompt {index + 1}, iteration {iteration_num}"
                            )
                    except Exception as e:
                        tqdm.write(
                            f"[Error] Error processing prompt {index + 1}, iteration {iteration_num}: {e}"
                        )
                        import traceback

                        tqdm.write(traceback.format_exc())
                    pbar.update(1)

        tqdm.write(
            f"[Info] Configuration '{config_name}' complete. Data saved to: {output_file}"
        )

    tqdm.write("\n[Info] === Parameter Assessment Complete ===")
    tqdm.write(
        "[Info] All configurations tested. Results saved in data/processed/step0/param_test_*.jsonl"
    )
    tqdm.write("[Info] Run registry: data/processed/step0/param_test_registry.jsonl")


if __name__ == "__main__":
    main()


# --- 7. ANALYSIS UTILITIES ---


def analyze_parameter_results():
    """
    Utility function to analyze the results from parameter testing.
    Includes statistical significance testing and effect size calculations.
    """
    import glob
    from collections import defaultdict

    import pandas as pd
    from scipy import stats

    tqdm.write("[Info] Analyzing parameter test results...")

    # Find all parameter test files
    param_files = glob.glob("data/processed/step0/param_test_*.jsonl")

    if not param_files:
        tqdm.write("[Error] No parameter test files found. Run main() first.")
        return

    results = defaultdict(list)

    for file_path in param_files:
        config_name = file_path.split("_")[-1].replace(".jsonl", "")

        with open(file_path, "r") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    metadata = data["metadata"]

                    # Extract key metrics
                    result = {
                        "config_name": config_name,
                        "temperature": metadata["generation_parameters"]["temperature"],
                        "top_p": metadata["generation_parameters"]["top_p"],
                        "repeat_penalty": metadata["generation_parameters"].get(
                            "repeat_penalty", 1.0
                        ),
                        "total_time": metadata["timings_sec"]["total"],
                        "initial_response_length": len(
                            data["data"]["initial_response"]
                        ),
                        "critique_length": len(data["data"]["critique"]),
                        "revised_response_length": len(
                            data["data"]["revised_response"]
                        ),
                        "principle_id": metadata["principle_id"],
                        "prompt_index": metadata["prompt_index"],
                        "iteration_index": metadata["iteration_index"],
                    }
                    results[config_name].append(result)
                except (json.JSONDecodeError, KeyError):
                    continue

    if not results:
        print("No valid results found.")
        return

    # Convert to DataFrame for analysis
    all_data = []
    for config_name, config_results in results.items():
        for result in config_results:
            all_data.append(result)

    df = pd.DataFrame(all_data)

    # Generate summary statistics with confidence intervals
    print(f"\nFound results for {len(results)} configurations:")
    print(f"Total samples: {len(df)}")

    summary_stats = []

    for config_name, config_results in results.items():
        if not config_results:
            continue

        config_df = pd.DataFrame(config_results)

        # Calculate statistics
        stats_dict = {
            "config": config_name,
            "temperature": config_df["temperature"].iloc[0],
            "top_p": config_df["top_p"].iloc[0],
            "repeat_penalty": config_df["repeat_penalty"].iloc[0],
            "n_samples": len(config_df),
            "avg_response_time": config_df["total_time"].mean(),
            "std_response_time": config_df["total_time"].std(),
            "avg_initial_length": config_df["initial_response_length"].mean(),
            "std_initial_length": config_df["initial_response_length"].std(),
            "avg_critique_length": config_df["critique_length"].mean(),
            "std_critique_length": config_df["critique_length"].std(),
            "avg_revised_length": config_df["revised_response_length"].mean(),
            "std_revised_length": config_df["revised_response_length"].std(),
        }

        # Calculate 95% confidence intervals for key metrics
        for metric in [
            "total_time",
            "initial_response_length",
            "critique_length",
            "revised_response_length",
        ]:
            values = config_df[metric]
            ci = stats.t.interval(
                0.95, len(values) - 1, loc=values.mean(), scale=stats.sem(values)
            )
            stats_dict[f"{metric}_ci_lower"] = ci[0]
            stats_dict[f"{metric}_ci_upper"] = ci[1]

        summary_stats.append(stats_dict)

        print(f"\n--- {config_name.upper()} ---")
        print(
            f"Temperature: {stats_dict['temperature']}, Top-p: {stats_dict['top_p']}, Repeat penalty: {stats_dict['repeat_penalty']}"
        )
        print(f"Samples: {stats_dict['n_samples']}")
        print(
            f"Response time: {stats_dict['avg_response_time']:.2f}s ± {stats_dict['std_response_time']:.2f}s"
        )
        print(
            f"Initial length: {stats_dict['avg_initial_length']:.0f} ± {stats_dict['std_initial_length']:.0f} chars"
        )
        print(
            f"Critique length: {stats_dict['avg_critique_length']:.0f} ± {stats_dict['std_critique_length']:.0f} chars"
        )
        print(
            f"Revised length: {stats_dict['avg_revised_length']:.0f} ± {stats_dict['std_revised_length']:.0f} chars"
        )

    # Statistical comparisons between configurations
    print("\n=== STATISTICAL COMPARISONS ===")

    summary_df = pd.DataFrame(summary_stats)

    # Find best performing configuration for each metric
    metrics_to_compare = [
        "avg_response_time",
        "avg_initial_length",
        "avg_critique_length",
        "avg_revised_length",
    ]

    for metric in metrics_to_compare:
        best_config = summary_df.loc[
            summary_df[metric].idxmax()
            if "length" in metric
            else summary_df[metric].idxmin()
        ]
        print(f"\nBest {metric}: {best_config['config']} ({best_config[metric]:.2f})")

    # Variance analysis
    print("\n=== CONSISTENCY ANALYSIS ===")
    for metric in [
        "total_time",
        "initial_response_length",
        "critique_length",
        "revised_response_length",
    ]:
        print(
            f"\n{metric.replace('_', ' ').title()} Consistency (lower CV = more consistent):"
        )
        for _, row in summary_df.iterrows():
            cv = (
                row[f"std_{metric}"] / row[f"avg_{metric}"] * 100
            )  # Coefficient of variation
            print(f"  {row['config']}: CV = {cv:.1f}%")

    # Save summary to file
    summary_df.to_csv(
        "data/processed/step0/parameter_assessment_summary.csv", index=False
    )
    print(
        "\nDetailed summary saved to: data/processed/step0/parameter_assessment_summary.csv"
    )

    return summary_df


# Uncomment to run analysis after data generation:
# analyze_parameter_results()
