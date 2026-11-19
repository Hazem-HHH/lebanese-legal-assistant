"""History of the evaluation runs, for the Run History page of the research app (app.py).

Every run started on the Benchmarking or Ablation page is saved as one JSON file in
experiments/app_runs/ (relative to the working directory, like the saved datasets). The file
keeps the kind of run, its date, its settings, the questions with their reference answers, the
summary and every result (answers and judge explanations included), so a past run can be
reopened, compared and downloaded. scripts/import_final_runs_to_history.py adds the final
20-question tests, run from the command line, to the same history.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

RUNS_DIR = Path("experiments/app_runs")


def _slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", text or "").strip("-")
    return slug[:40] or "run"


def save_run(kind: str, title: str, settings: Dict[str, Any], questions: List[Dict[str, Any]],
             summary: Dict[str, Any], results: Any, created_at: Optional[datetime] = None,
             name: Optional[str] = None) -> str:
    """Save one run ("benchmark" or "ablation") and return its file name.

    `created_at` dates the run (default: now). With `name`, the run is written to that exact
    file, replacing an earlier version (used to import a command-line run more than once)."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    now = created_at or datetime.now()
    if name:
        name = Path(name).name if name.endswith(".json") else f"{Path(name).name}.json"
    else:
        base = f"{now:%Y%m%d_%H%M%S}_{kind}_{_slug(title)}"
        name, k = f"{base}.json", 1
        while (RUNS_DIR / name).exists():          # two runs saved in the same second
            k += 1
            name = f"{base}_{k}.json"
    data = {"kind": kind, "title": title, "created_at": now.isoformat(timespec="seconds"),
            "settings": settings, "questions": questions, "summary": summary, "results": results}
    (RUNS_DIR / name).write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return name


def headline(run: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Average judge score per system (benchmark) or per configuration (ablation)."""
    summary = run.get("summary") or {}
    if run.get("kind") == "ablation":
        return {row.get("label", name): row.get("score") for name, row in summary.items()}
    return {name: row.get("avg_score") for name, row in summary.items()}


def list_runs(kind: Optional[str] = None) -> List[Dict[str, Any]]:
    """The saved runs, newest first. A file that cannot be read is skipped."""
    out: List[Dict[str, Any]] = []
    if not RUNS_DIR.exists():
        return out
    for p in RUNS_DIR.glob("*.json"):
        try:
            run = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(run, dict) or (kind and run.get("kind") != kind):
            continue
        summary = run.get("summary") or {}
        answered = ({name: [row.get("ok"), row.get("n")] for name, row in summary.items()}
                    if run.get("kind") == "benchmark" else {})
        out.append({"file": p.name, "kind": run.get("kind", "?"), "title": run.get("title") or p.stem,
                    "created_at": run.get("created_at", ""), "settings": run.get("settings") or {},
                    "n_questions": len(run.get("questions") or []), "scores": headline(run),
                    "answered": answered})
    return sorted(out, key=lambda r: (r["created_at"], r["file"]), reverse=True)


def load_run(file: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads((RUNS_DIR / Path(file).name).read_text(encoding="utf-8"))
    except Exception:
        return None


def delete_run(file: str) -> bool:
    p = RUNS_DIR / Path(file).name
    if p.is_file():
        p.unlink()
        return True
    return False
