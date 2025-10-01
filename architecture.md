
# Constitution-Local-Inference: Architecture & Pattern Handbook

This document merges macro architecture and granular pattern standards. Use anchor links to jump between high-level concepts and detailed implementation rules.

---

## Overview
This project implements the data generation phase of Anthropic's Constitutional AI using local LLM inference (Llama3:8b). The architecture is designed for reproducibility, modularity, and scalability on consumer hardware.



## Macro Patterns & Major Components

Jump to granular standards:
- [Script & Function Naming](#script--function-naming)
- [Error Handling](#error-handling)
- [Logging Format](#logging-format)
- [CLI & Parameters](#cli--parameters)
- [Data Organization & Versioning](#data-organization--versioning)
- [Schema Validation](#schema-validation)
- [Testing Patterns](#testing-patterns)
- [Threading & Concurrency](#threading--concurrency)
- [Analysis & Visualization](#analysis--visualization)
- [External Integration](#external-integration)
- [Documentation](#documentation)


### 1. Entry Point: `main.py`
- Centralized script runner for all phase and utility scripts.
- CLI parameters handled via `argparse`.
- Supports `--list` (lists scripts), `--script <path>` (runs script), and `-- <extra_args>` (passes additional CLI args).
- Error handling: Prints user-friendly errors for missing scripts, invalid paths, and displays help if no valid args.
- All subprocesses are run with `subprocess.run`, inheriting errors from child scripts.


### 2. Phase Scripts (`phase1/`)
- Each script encapsulates a distinct pipeline step (e.g., data generation, active learning, embedding, merging labels).
- Naming: `<step>-<description>.py` (e.g., `1-local_infer.py`).
- See [Script & Function Naming](#script--function-naming), [Error Handling](#error-handling), and [CLI & Parameters](#cli--parameters) for granular standards.


### 3. Data Organization (`data/`)
- All generated and processed data is versioned by step in `data/processed/step*/`.
- Naming: `sl-cai_llama3_8b_train.jsonl` for main output, with logs and registries for traceability.
- Never overwrite raw data; always create new versioned outputs.
- See [Data Organization & Versioning](#data-organization--versioning) for details.


### 4. Analysis (`analysis/`)
- Jupyter notebooks for EDA, hyperparameter analysis, and visualization.
- Custom color palette for branding and consistency.
- Notebooks read from processed data and outputs.
- See [Analysis & Visualization](#analysis--visualization).


### 5. Utility Scripts (`scripts/`)
- Standalone scripts for validation, dataset download, relabeling, and prompt restoration.
- Example: `quick_check.py` for schema and type validation of principle records.



---

# Granular Pattern Standards

## Script & Function Naming
- **Scripts:** `<step>-<description>.py` (e.g., `1-local_infer.py`)
- **Functions:**
	- Use `snake_case` for all functions (e.g., `run_script`, `spot_check_listener`).
	- Prefix with action verbs (e.g., `find_`, `run_`, `list_`, `validate_`).
	- Private/internal: prefix with underscore (e.g., `_validate_record`).
- **Classes:** Use `PascalCase` (e.g., `PromptRecord`, `BaseSchema`).

## Error Handling
- Always use try/except for file I/O, network, schema validation, and threading.
- Log errors to stdout/stderr using `tqdm.write` (for progress-safe output) or `print`.
- Never silently fail; always log and continue or exit gracefully.
- For batch operations, skip invalid records and continue processing.
- For CLI errors, print usage/help and exit with nonzero status.
- For schema validation, catch and log `ValidationError` or custom exceptions, skip invalid records.

## Logging Format
- Use structured, human-readable logs:
	- Prefix log lines with context (e.g., `[Spot Check]`, `[Error]`, `[Info]`).
	- For JSON output, use `json.dumps(obj, indent=2, ensure_ascii=False)`.
	- For progress bars, use `tqdm.write` to avoid breaking UI.
- Log all critical events: start/end of major steps, errors, and summary statistics.

## CLI & Parameters
- **CLI Parameters:**
	- Use `argparse` for parsing in main entry points.
	- Pass extra args via `--` in `main.py`.
	- Scripts should document all accepted CLI args at the top.
- **Static Parameters:**
	- Define constants (e.g., `SAMPLE_SIZE`) at the top of scripts.
	- Modify via CLI (`sed`) for quick experiments.
- **Config Files:**
	- Not currently used; if added, use `.env` or YAML/JSON with clear documentation.

## Data Organization & Versioning
- Store outputs in `data/processed/stepN/` directories.
- Use descriptive filenames (e.g., `sl-cai_llama3_8b_train.jsonl`).
- Never overwrite raw data; always create new versioned outputs.
- Maintain logs/registries for traceability (e.g., `run_registry.jsonl`).

## Schema Validation
- Prefer Pydantic for data validation; fallback to custom `BaseSchema` if unavailable.
- Define schemas at the top of each script.
- Validate all input/output records before writing to disk.
- On validation failure, log error and skip record.

## Testing Patterns
- Use standalone scripts for validation (e.g., `scripts/quick_check.py`).
- For new validation logic, add test cases at the bottom of the script under `if __name__ == "__main__":`.
- Print test results to stdout; do not use external test frameworks unless standardizing project-wide.

## Threading & Concurrency
- For background listeners (e.g., spot check), use threading with exception handling.
- Always catch and log exceptions in threads to avoid silent failures.
- Use locks (e.g., `threading.Lock`) for shared state.

## Analysis & Visualization
- Use Jupyter notebooks in `analysis/` for EDA and visualization.
- Apply custom color palettes for branding.
- Document notebook structure and expected outputs.

## External Integration
- LLM inference via Ollama (`llama3:8b` model required).
- Python dependencies managed via `requirements.txt`.
- Dataset download via shell script (`scripts/download_dataset.sh`).

## Documentation
- All scripts and notebooks should begin with a docstring or markdown cell describing purpose, inputs, outputs, and usage.
- Update this document when adding new patterns or conventions.

---
