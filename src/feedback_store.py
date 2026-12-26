"""Feedback persistence for the public webapp.

Every submission is written to a SQLite database under $DATA_DIR (default ./data_local), with
an Excel mirror (feedback.xlsx) next to it. That folder is enough on a host with a persistent
disk, but Streamlit Community Cloud erases it whenever the app sleeps or restarts, and the
ratings are lost with it.

Durable Excel file: when FEEDBACK_GITHUB_REPO ("owner/name" of a PRIVATE GitHub repository)
and FEEDBACK_GITHUB_TOKEN (a token allowed to write that repository's contents) are set, every
rating is also added as a row to feedback.xlsx in that repository. The file is downloaded,
the new rows are appended, and it is uploaded against the version that was downloaded (GitHub
checks its sha), so an upload can add rows but never drops rows saved before. The repository
history also keeps every earlier version of the file. A rating that cannot be uploaded stays
marked as pending in the local database and is sent again with the next rating. Nothing is
uploaded to a public repository, since the rows contain the testers' names and emails.
"""

import base64
import io
import os
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

DATA_DIR = Path(os.getenv("DATA_DIR", "./data_local"))
DB_PATH = DATA_DIR / "feedback.db"
XLSX_PATH = DATA_DIR / "feedback.xlsx"

# Durable copy in a private GitHub repository (off unless both are set).
GH_REPO = os.getenv("FEEDBACK_GITHUB_REPO", "").strip()     # e.g. "hazem/legal-feedback"
GH_TOKEN = os.getenv("FEEDBACK_GITHUB_TOKEN", "").strip()
GH_FILE = "feedback.xlsx"
GH_API = "https://api.github.com"
_TRANSPORT = None              # tests replace it with an httpx.MockTransport
_RETRY_DELAYS = (1.0, 3.0)     # waits before the second and third upload attempt

# Columns of the Excel file in the repository, in this order.
COLUMNS = ["ts", "name", "email", "question", "answer", "rating", "feedback_text",
           "session_id", "uid"]

_LOCK = threading.Lock()
_gh_private: Optional[bool] = None   # checked once per process
last_remote_error = ""               # last problem with the repository, shown on the admin page

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL,
    session_id    TEXT,
    name          TEXT,
    email         TEXT,
    question      TEXT,
    answer        TEXT,
    rating        INTEGER,
    feedback_text TEXT,
    uid           TEXT,
    synced        INTEGER NOT NULL DEFAULT 0
);
"""


def remote_enabled() -> bool:
    return bool(GH_REPO and GH_TOKEN)


def _connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(_SCHEMA)
    # A database written by the earlier version has no uid / synced columns.
    cols = {r[1] for r in conn.execute("PRAGMA table_info(feedback)")}
    if "uid" not in cols:
        conn.execute("ALTER TABLE feedback ADD COLUMN uid TEXT")
    if "synced" not in cols:
        conn.execute("ALTER TABLE feedback ADD COLUMN synced INTEGER NOT NULL DEFAULT 0")
    conn.execute("UPDATE feedback SET uid = lower(hex(randomblob(16))) WHERE uid IS NULL")
    conn.commit()
    return conn


def save_feedback(session_id: str, name: str, email: str, question: str,
                  answer: str, rating: int, feedback_text: str) -> int:
    """Insert one feedback row, refresh the local Excel mirror and upload the row to the
    repository's Excel file when it is configured. Returns the local row id."""
    with _LOCK:
        conn = _connect()
        try:
            cur = conn.execute(
                "INSERT INTO feedback (ts, session_id, name, email, question, answer, "
                "rating, feedback_text, uid, synced) VALUES (?,?,?,?,?,?,?,?,?,0)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 session_id, name, email, question, answer,
                 int(rating) if rating is not None else None, feedback_text,
                 uuid.uuid4().hex),
            )
            conn.commit()
            row_id = cur.lastrowid
            try:
                _refresh_excel(conn)
            except Exception as e:  # the local mirror is best effort, the DB row is what matters
                logger.warning(f"feedback Excel refresh failed: {e}")
            if remote_enabled():
                _push_pending(conn)
        finally:
            conn.close()
        logger.info(f"feedback saved (id={row_id}, rating={rating})")
        return row_id


def _local_rows(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM feedback ORDER BY id DESC")]
    finally:
        conn.row_factory = None


def get_all() -> List[Dict[str, Any]]:
    """Return every feedback row, newest first.

    With the repository configured, these are the rows of its feedback.xlsx plus the local
    rows not uploaded yet. Without it, the local rows only."""
    global last_remote_error
    conn = _connect()
    try:
        local = _local_rows(conn)
    finally:
        conn.close()
    if not remote_enabled():
        return local
    try:
        with _client() as c:
            if not _check_private(c):
                return local
            data, _ = _get_remote_file(c)
        remote = _rows_from_xlsx(data) if data else []
    except Exception as e:
        last_remote_error = f"Could not read {GH_FILE} from {GH_REPO}: {e}"
        logger.warning(last_remote_error)
        return local
    uploaded = {r.get("uid") for r in remote}
    # The file lists rows oldest first, the local query newest first. The sort is stable, so
    # rows saved in the same second keep the newest first.
    merged = [{k: r.get(k) for k in COLUMNS} for r in local if r["uid"] not in uploaded]
    merged += list(reversed(remote))
    merged.sort(key=lambda r: str(r.get("ts") or ""), reverse=True)
    return merged


def pending_count() -> int:
    """Number of local ratings not uploaded to the repository yet."""
    conn = _connect()
    try:
        return conn.execute("SELECT COUNT(*) FROM feedback WHERE synced = 0").fetchone()[0]
    finally:
        conn.close()


def _refresh_excel(conn: sqlite3.Connection) -> None:
    """Regenerate the local .xlsx mirror from the full table (small data, full rewrite)."""
    import pandas as pd
    df = pd.read_sql_query("SELECT * FROM feedback ORDER BY id", conn)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_excel(XLSX_PATH, index=False, engine="openpyxl")


def export_excel() -> Path:
    """Write every row (repository + local, see get_all) to the local .xlsx and return its
    path, for the admin download."""
    import pandas as pd
    rows = get_all()
    if remote_enabled():
        df = pd.DataFrame(list(reversed(rows)), columns=COLUMNS)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_excel(XLSX_PATH, index=False, engine="openpyxl")
    else:
        conn = _connect()
        try:
            _refresh_excel(conn)
        finally:
            conn.close()
    return XLSX_PATH


# ── The Excel file in the GitHub repository ─────────────────────────────────

def _client():
    import httpx
    return httpx.Client(
        base_url=GH_API, timeout=30, follow_redirects=True, transport=_TRANSPORT,
        headers={"Authorization": f"Bearer {GH_TOKEN}",
                 "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28",
                 "User-Agent": "lebanese-legal-assistant-feedback"})


def _check_private(c) -> bool:
    """True if the repository is private. Rows hold emails, so a public repository gets nothing."""
    global _gh_private, last_remote_error
    if _gh_private is None:
        r = c.get(f"/repos/{GH_REPO}")
        if r.status_code != 200:
            raise RuntimeError(f"cannot open the repository {GH_REPO} (HTTP {r.status_code}); "
                               "check the repository name and the token")
        _gh_private = bool(r.json().get("private"))
    if not _gh_private:
        last_remote_error = (f"The repository {GH_REPO} is public, so ratings are NOT uploaded "
                             "(they contain names and emails). Make it private.")
        logger.error(last_remote_error)
    return _gh_private


def _get_remote_file(c) -> Tuple[Optional[bytes], Optional[str]]:
    """(content, sha) of feedback.xlsx in the repository, or (None, None) if it does not exist yet."""
    path = f"/repos/{GH_REPO}/contents/{GH_FILE}"
    meta = c.get(path)
    if meta.status_code == 404:
        return None, None
    meta.raise_for_status()
    sha = meta.json()["sha"]
    raw = c.get(path, headers={"Accept": "application/vnd.github.raw+json"})
    raw.raise_for_status()
    return raw.content, sha


def _rows_from_xlsx(data: bytes) -> List[Dict[str, Any]]:
    from openpyxl import load_workbook
    ws = load_workbook(io.BytesIO(data), read_only=True).active
    rows = ws.iter_rows(values_only=True)
    header = [str(h) if h is not None else "" for h in next(rows, ())]
    out = []
    for values in rows:
        if values is None or all(v is None for v in values):
            continue
        out.append({h: v for h, v in zip(header, values) if h})
    return out


def _cell(value: Any) -> Any:
    """A value Excel accepts: no control characters, at most 32,767 characters of text."""
    if isinstance(value, str):
        from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
        return ILLEGAL_CHARACTERS_RE.sub("", value)[:32767]
    return value


def _append_rows(data: Optional[bytes], rows: List[Dict[str, Any]]) -> Optional[bytes]:
    """The Excel file with the rows added (rows whose uid is already in it are skipped).
    Returns None when there is nothing to add."""
    from openpyxl import Workbook, load_workbook
    if data is None:
        wb = Workbook()
        ws = wb.active
        ws.title = "feedback"
        ws.append(COLUMNS)
        ws.freeze_panes = "A2"
        header, present = list(COLUMNS), set()
    else:
        wb = load_workbook(io.BytesIO(data))
        ws = wb.active
        header = [c.value for c in ws[1]]
        if "uid" not in header:
            raise ValueError(f"{GH_FILE} in the repository has no uid column, it is left unchanged")
        i = header.index("uid")
        present = {r[i] for r in ws.iter_rows(min_row=2, values_only=True) if r and len(r) > i}
    new = [r for r in rows if r["uid"] not in present]
    if not new:
        return None
    for r in new:
        ws.append([_cell(r.get(h)) if h in COLUMNS else None for h in header])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _push_pending(conn: sqlite3.Connection) -> int:
    """Append the local rows not uploaded yet to feedback.xlsx in the repository.
    Returns how many rows are now marked as uploaded."""
    global last_remote_error
    conn.row_factory = sqlite3.Row
    try:
        pending = [dict(r) for r in conn.execute("SELECT * FROM feedback WHERE synced = 0 ORDER BY id")]
    finally:
        conn.row_factory = None
    if not pending:
        return 0
    delays = list(_RETRY_DELAYS)
    while True:
        try:
            with _client() as c:
                if not _check_private(c):
                    return 0
                data, sha = _get_remote_file(c)
                new_file = _append_rows(data, pending)
                if new_file is not None:
                    body = {"message": f"Add {len(pending)} rating(s)",
                            "content": base64.b64encode(new_file).decode()}
                    if sha:
                        body["sha"] = sha  # GitHub refuses the upload if the file changed since
                    r = c.put(f"/repos/{GH_REPO}/contents/{GH_FILE}", json=body)
                    r.raise_for_status()
            conn.executemany("UPDATE feedback SET synced = 1 WHERE uid = ?",
                             [(p["uid"],) for p in pending])
            conn.commit()
            last_remote_error = ""
            return len(pending)
        except Exception as e:
            if not delays:
                last_remote_error = (f"Upload to {GH_REPO} failed, {len(pending)} rating(s) wait "
                                     f"for the next try: {e}")
                logger.warning(last_remote_error)
                return 0
            time.sleep(delays.pop(0))  # e.g. another session wrote the file first (HTTP 409)
