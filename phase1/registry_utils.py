import json
import os
from typing import Any, Dict, Optional

DATA_DIR = "data/processed"
REGISTRY_FILE = os.path.join(DATA_DIR, "run_registry.json")


def _ensure_dir() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)


def load_registry() -> Dict[str, Any]:
    _ensure_dir()
    if not os.path.exists(REGISTRY_FILE):
        return {"events": []}
    try:
        with open(REGISTRY_FILE, "r") as f:
            return json.load(f)
    except Exception:
        # Fallback for legacy or malformed files
        return {"events": []}


def save_registry(reg: Dict[str, Any]) -> None:
    _ensure_dir()
    tmp_path = REGISTRY_FILE + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(reg, f, indent=2)
    os.replace(tmp_path, REGISTRY_FILE)


def set_latest_model(model_path: str, meta_path: Optional[str] = None) -> None:
    reg = load_registry()
    reg["latest_model_path"] = model_path
    if meta_path:
        reg["latest_model_meta"] = meta_path
    reg.setdefault("events", []).append(
        {"type": "train", "model": model_path, "meta": meta_path}
    )
    save_registry(reg)


def set_holdout_keys_file(path: str) -> None:
    reg = load_registry()
    reg["holdout_keys_file"] = path
    save_registry(reg)


def set_latest_labeled_dataset(path: str) -> None:
    reg = load_registry()
    reg["latest_labeled_dataset"] = path
    reg.setdefault("events", []).append({"type": "labeled_dataset", "path": path})
    save_registry(reg)


def set_latest_selection_file(path: str) -> None:
    reg = load_registry()
    reg["latest_selection_file"] = path
    reg.setdefault("events", []).append({"type": "selection", "path": path})
    save_registry(reg)


def get_latest_model() -> Optional[str]:
    return load_registry().get("latest_model_path")


def get_latest_labeled_dataset(default_path: Optional[str] = None) -> Optional[str]:
    return load_registry().get("latest_labeled_dataset", default_path)


def get_latest_selection_file() -> Optional[str]:
    return load_registry().get("latest_selection_file")


def get_holdout_keys_file(default_path: Optional[str] = None) -> Optional[str]:
    return load_registry().get("holdout_keys_file", default_path)
