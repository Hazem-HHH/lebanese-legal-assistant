"""Persistent store for benchmark / ablation test datasets.

A dataset is a set of generated questions plus their reference (ground-truth) answers.
Saving one lets the same evaluation set be reused across the Benchmarking and Ablation
features instead of regenerating it each time. Datasets are plain JSON files under
data_processed/datasets/, addressed by their file basename.

Schema (one file per dataset):
    {"name": str, "created_at": ISO8601, "model": str, "cases": [
        {"id": str, "query": str, "language": str, "lang": str, "reference_answer": str}, ...]}
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional

DATASETS_DIR = Path("data_processed/datasets")

_KEEP_FIELDS = ("id", "query", "language", "lang", "reference_answer",
                "gold_articles", "relevant_articles", "user_type", "type", "topic", "source")


def _slug(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z._-]+", "-", (name or "").strip()).strip("-").lower()
    return s or "dataset"


def _norm_case(c: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: c[k] for k in _KEEP_FIELDS if k in c}
    out["id"] = str(c.get("id", ""))
    out["query"] = c.get("query", "")
    out["reference_answer"] = c.get("reference_answer", "") or ""
    return out


def save_dataset(name: str, cases: List[Dict[str, Any]], model: str = "") -> str:
    """Save (or overwrite by name) a dataset. Returns the file basename."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model or "",
        "cases": [_norm_case(c) for c in cases],
    }
    fname = f"{_slug(name)}.json"
    (DATASETS_DIR / fname).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return fname


def list_datasets() -> List[Dict[str, Any]]:
    """Return metadata for every saved dataset, newest first."""
    if not DATASETS_DIR.exists():
        return []
    out = []
    for p in DATASETS_DIR.glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        cases = d.get("cases", []) or []
        out.append({
            "file": p.name,
            "name": d.get("name", p.stem),
            "created_at": d.get("created_at", ""),
            "model": d.get("model", ""),
            "n": len(cases),
            "n_with_ref": sum(1 for c in cases if (c.get("reference_answer") or "").strip()),
        })
    return sorted(out, key=lambda x: x.get("created_at", ""), reverse=True)


def load_dataset(file: str) -> Optional[Dict[str, Any]]:
    """Load one dataset by its file basename. Returns the full payload or None."""
    p = DATASETS_DIR / Path(file).name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def delete_dataset(file: str) -> bool:
    """Delete one dataset by its file basename."""
    p = DATASETS_DIR / Path(file).name
    if p.exists():
        p.unlink()
        return True
    return False
