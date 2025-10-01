# Constitution-Local-Inference: Pattern Handbook

This handbook documents all granular patterns and standards to enforce consistency and maintainability across the codebase. Use this as a reference when implementing new code or refactoring existing modules.

---

## 1. Script & Function Naming
- **Scripts:** `<step>-<description>.py` (e.g., `1-local_infer.py`)
- **Functions:**
  - Use `snake_case` for all functions (e.g., `run_script`, `spot_check_listener`).
  - Prefix with action verbs (e.g., `find_`, `run_`, `list_`, `validate_`).
  - Private/internal: prefix with underscore (e.g., `_validate_record`).
- **Classes:** Use `PascalCase` (e.g., `PromptRecord`, `BaseSchema`).

## 2. Error Handling
- Always use try/except for file I/O, network, schema validation, and threading.
- Log errors to stdout/stderr using `tqdm.write` (for progress-safe output) or `print`.
- Never silently fail; always log and continue or exit gracefully.
- For batch operations, skip invalid records and continue processing.
- For CLI errors, print usage/help and exit with nonzero status.
- For schema validation, catch and log `ValidationError` or custom exceptions, skip invalid records.

## 3. Logging Format
- Use structured, human-readable logs:
  - Prefix log lines with context (e.g., `[Spot Check]`, `[Error]`, `[Info]`).
  - For JSON output, use `json.dumps(obj, indent=2, ensure_ascii=False)`.
  - For progress bars, use `tqdm.write` to avoid breaking UI.
- Log all critical events: start/end of major steps, errors, and summary statistics.

## 4. CLI & Parameters
- **CLI Parameters:**
  - Use `argparse` for parsing in main entry points.
  - Pass extra args via `--` in `main.py`.
  - Scripts should document all accepted CLI args at the top.
- **Static Parameters:**
  - Define constants (e.g., `SAMPLE_SIZE`) at the top of scripts.
  - Modify via CLI (`sed`) for quick experiments.
- **Config Files:**
  - Not currently used; if added, use `.env` or YAML/JSON with clear documentation.

## 5. Data Organization & Versioning
- Store outputs in `data/processed/stepN/` directories.
- Use descriptive filenames (e.g., `sl-cai_llama3_8b_train.jsonl`).
- Never overwrite raw data; always create new versioned outputs.
- Maintain logs/registries for traceability (e.g., `run_registry.jsonl`).

## 6. Schema Validation
- Prefer Pydantic for data validation; fallback to custom `BaseSchema` if unavailable.
- Define schemas at the top of each script.
- Validate all input/output records before writing to disk.
- On validation failure, log error and skip record.

## 7. Testing Patterns
- Use standalone scripts for validation (e.g., `scripts/quick_check.py`).
- For new validation logic, add test cases at the bottom of the script under `if __name__ == "__main__":`.
- Print test results to stdout; do not use external test frameworks unless standardizing project-wide.

## 8. Threading & Concurrency
- For background listeners (e.g., spot check), use threading with exception handling.
- Always catch and log exceptions in threads to avoid silent failures.
- Use locks (e.g., `threading.Lock`) for shared state.

## 9. Analysis & Visualization
- Use Jupyter notebooks in `analysis/` for EDA and visualization.
- Apply custom color palettes for branding.
- Document notebook structure and expected outputs.

## 10. External Integration
- LLM inference via Ollama (`llama3:8b` model required).
- Python dependencies managed via `requirements.txt`.
- Dataset download via shell script (`scripts/download_dataset.sh`).

## 11. Documentation
- All scripts and notebooks should begin with a docstring or markdown cell describing purpose, inputs, outputs, and usage.
- Update `architecture.md` and this handbook when adding new patterns or conventions.

---

**Always consult this handbook before implementing or refactoring code.**
