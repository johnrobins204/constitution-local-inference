# Copilot Instructions for Constitution-Local-Inference

## Project Overview

This repository implements the data generation phase of Anthropic's Constitutional AI methodology using local LLM inference (Llama3:8b). The pipeline is designed for reproducible, scalable research on consumer hardware.

## Architecture & Workflow

- **Main Entry Point:**  
  Use `main.py` to orchestrate phase scripts.  
  Example:  
  ```
  python main.py --script phase1/1-local_infer.py
  ```
  - `--list` shows available phase scripts.
  - Scripts are organized in `phase1/` (data generation) and `scripts/` (utilities, checks).

- **Data Flow:**  
  1. **Raw prompts** →  
  2. **LLM inference & self-critique** (`phase1/1-local_infer.py`) →  
  3. **Processed outputs** in `data/processed/step1/sl-cai_llama3_8b_train.jsonl`  
  4. **Analysis** via notebooks in `analysis/` and scripts in `scripts/`

- **Hyperparameter Optimization:**  
  - Grid search and statistical analysis are performed before data generation.
  - Results and recommended configs are logged in `analysis/` and `outputs/`.

## Key Patterns & Conventions

- **Schema Validation:**  
  - Uses Pydantic if available, otherwise falls back to custom classes.
  - See `phase1/1-local_infer.py` for schema definitions and validation logic.

- **Spot Checking:**  
  - During long runs, press `s` + Enter in the terminal to print the last generated output (see `spot_check_listener` in `phase1/1-local_infer.py`).

- **Data Organization:**  
  - All generated and processed data is stored in `data/processed/step*/`.
  - Intermediate and final results are versioned by step.

- **Analysis:**  
  - Use Jupyter notebooks in `analysis/` for EDA and visualization.
  - Notebooks use a custom color palette for branding.

- **Quick Validation:**  
  - Use `scripts/quick_check.py` to validate principle records for required keys and types.

## External Dependencies

- **LLM Model:**  
  - Requires Ollama and the `llama3:8b` model (`ollama pull llama3:8b`).
- **Python Packages:**  
  - See `requirements.txt` for dependencies (pandas, scikit-learn, matplotlib, ruff, etc.).

## Examples

- **Run a smoke test:**  
  ```
  sed -i 's/SAMPLE_SIZE = .*/SAMPLE_SIZE = 10/' phase1/1-local_infer.py
  python main.py --script phase1/1-local_infer.py
  ```
- **Analyze results:**  
  ```
  python main.py --script scripts/quick_check.py
  ```


## Tips for AI Agents

- **Always consult [`architecture.md`](../architecture.md) before writing or editing any code.** This document contains macro and granular patterns, naming standards, error handling, logging, and all conventions to enforce across the codebase.
- Always use `main.py` for running phase scripts to ensure consistent environment and logging.
- Validate data schemas using the provided schema classes or `quick_check.py`.
- For debugging, use spot check functionality during long runs.
- Reference `README.md` for up-to-date workflow and parameter recommendations.

---
