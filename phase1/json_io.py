import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def read_records(path: str | Path) -> List[Dict[str, Any]]:
    """Read JSON array, JSON object with 'data'/common keys, or JSONL file into a list of dicts."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return []
    # Try JSON
    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            return [r if isinstance(r, dict) else {"value": r} for r in obj]
        if isinstance(obj, dict):
            for k in ("data", "examples", "records", "items", "results"):
                if k in obj and isinstance(obj[k], list):
                    return [r if isinstance(r, dict) else {"value": r} for r in obj[k]]
            return [obj]
    except Exception:
        pass
    # Fallback to JSONL
    out: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                r = json.loads(s)
                out.append(r if isinstance(r, dict) else {"value": r})
            except Exception:
                continue
    return out


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def compute_row_key(text: Optional[str]) -> str:
    s = (text or "").strip()
    return hashlib.sha1(s.encode("utf-8")).hexdigest()
