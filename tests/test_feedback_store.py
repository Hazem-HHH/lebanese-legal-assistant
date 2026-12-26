"""Ratings of the public app are kept in feedback.xlsx of a private GitHub repository, so they
survive restarts of the host. GitHub is replaced by a small fake that keeps one file and checks
the sha of every update like the real API (no network)."""

import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import httpx
import pytest
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).parent.parent))

from src import feedback_store  # noqa: E402

REPO = "owner/feedback"
FILE_PATH = f"/repos/{REPO}/contents/feedback.xlsx"


class FakeGitHub:
    def __init__(self, private=True):
        self.private = private
        self.content = None          # bytes of feedback.xlsx, None = not created yet
        self.puts = 0
        self.down = False            # every request fails with HTTP 500
        self.before_put = None       # hook run before a PUT is checked (another session writing)

    @property
    def sha(self):
        return hashlib.sha1(self.content).hexdigest() if self.content is not None else None

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tok"
        if self.down:
            return httpx.Response(500, json={"message": "Server Error"})
        path = request.url.path
        if request.method == "GET" and path == f"/repos/{REPO}":
            return httpx.Response(200, json={"private": self.private})
        if path == FILE_PATH and request.method == "GET":
            if self.content is None:
                return httpx.Response(404, json={"message": "Not Found"})
            if request.headers["Accept"] == "application/vnd.github.raw+json":
                return httpx.Response(200, content=self.content)
            return httpx.Response(200, json={"sha": self.sha, "size": len(self.content)})
        if path == FILE_PATH and request.method == "PUT":
            if self.before_put:
                hook, self.before_put = self.before_put, None
                hook()
            body = json.loads(request.content)
            if self.content is not None and "sha" not in body:
                return httpx.Response(422, json={"message": "\"sha\" wasn't supplied."})
            if self.content is not None and body["sha"] != self.sha:
                return httpx.Response(409, json={"message": "does not match"})
            self.content = base64.b64decode(body["content"])
            self.puts += 1
            return httpx.Response(201, json={"content": {"sha": self.sha}})
        return httpx.Response(404, json={"message": "Not Found"})

    def rows(self):
        if self.content is None:
            return []
        ws = load_workbook(io.BytesIO(self.content)).active
        values = list(ws.iter_rows(values_only=True))
        assert list(values[0]) == feedback_store.COLUMNS
        return [dict(zip(values[0], v)) for v in values[1:]]


@pytest.fixture
def gh(monkeypatch, tmp_path):
    fake = FakeGitHub()
    monkeypatch.setattr(feedback_store, "DATA_DIR", tmp_path)
    monkeypatch.setattr(feedback_store, "DB_PATH", tmp_path / "feedback.db")
    monkeypatch.setattr(feedback_store, "XLSX_PATH", tmp_path / "feedback.xlsx")
    monkeypatch.setattr(feedback_store, "GH_REPO", REPO)
    monkeypatch.setattr(feedback_store, "GH_TOKEN", "tok")
    monkeypatch.setattr(feedback_store, "_TRANSPORT", httpx.MockTransport(fake.handler))
    monkeypatch.setattr(feedback_store, "_RETRY_DELAYS", (0, 0))
    monkeypatch.setattr(feedback_store, "_gh_private", None)
    monkeypatch.setattr(feedback_store, "last_remote_error", "")
    return fake


def save(n, rating=5, note=""):
    return feedback_store.save_feedback(session_id="s1", name="Rania", email="rania@example.com",
                                        question=f"سؤال {n}", answer=f"جواب {n}",
                                        rating=rating, feedback_text=note)


def test_each_rating_is_added_to_the_excel_file_in_the_repository(gh):
    save(1, rating=4, note="clear and cited")
    save(2, rating=5)
    rows = gh.rows()
    assert [r["question"] for r in rows] == ["سؤال 1", "سؤال 2"]
    assert rows[0]["rating"] == 4 and rows[0]["feedback_text"] == "clear and cited"
    assert rows[0]["email"] == "rania@example.com" and len(rows[0]["uid"]) == 32
    assert gh.puts == 2 and feedback_store.pending_count() == 0


def test_ratings_survive_a_restart_that_erases_the_disk(gh):
    save(1)
    save(2)
    feedback_store.DB_PATH.unlink()          # what Streamlit Cloud does when the app sleeps
    feedback_store.XLSX_PATH.unlink()
    rows = feedback_store.get_all()
    assert [r["question"] for r in rows] == ["سؤال 2", "سؤال 1"]   # newest first
    save(3)                                   # a new rating after the restart keeps the old ones
    assert [r["question"] for r in gh.rows()] == ["سؤال 1", "سؤال 2", "سؤال 3"]
    with open(feedback_store.export_excel(), "rb") as f:   # admin download has all three
        ws = load_workbook(f).active
    assert ws.max_row == 4


def test_a_failed_upload_is_sent_with_the_next_rating(gh):
    gh.down = True
    save(1)
    assert gh.rows() == [] and feedback_store.pending_count() == 1
    assert "Upload to owner/feedback failed" in feedback_store.last_remote_error
    gh.down = False
    save(2)
    assert [r["question"] for r in gh.rows()] == ["سؤال 1", "سؤال 2"]
    assert feedback_store.pending_count() == 0 and feedback_store.last_remote_error == ""


def test_no_row_is_lost_when_another_session_writes_first(gh):
    save(1)
    other = feedback_store._append_rows(gh.content, [{**gh.rows()[0], "uid": "x" * 32,
                                                      "question": "من جلسة أخرى"}])
    gh.before_put = lambda: setattr(gh, "content", other)   # lands between our read and write
    save(2)
    assert [r["question"] for r in gh.rows()] == ["سؤال 1", "من جلسة أخرى", "سؤال 2"]


def test_a_row_already_in_the_file_is_not_added_twice(gh):
    save(1)
    conn = feedback_store._connect()
    conn.execute("UPDATE feedback SET synced = 0")   # as if the answer to the upload was lost
    conn.commit()
    conn.close()
    save(2)
    assert [r["question"] for r in gh.rows()] == ["سؤال 1", "سؤال 2"]


def test_nothing_goes_to_a_public_repository(gh):
    gh.private = False
    save(1)
    assert gh.puts == 0 and gh.content is None and feedback_store.pending_count() == 1
    assert "is public" in feedback_store.last_remote_error


def test_a_database_of_the_earlier_version_is_migrated_and_uploaded(gh):
    import sqlite3
    feedback_store.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(feedback_store.DB_PATH)
    conn.execute("CREATE TABLE feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, "
                 "session_id TEXT, name TEXT, email TEXT, question TEXT, answer TEXT, "
                 "rating INTEGER, feedback_text TEXT)")
    conn.execute("INSERT INTO feedback (ts, name, question, rating) VALUES "
                 "('2026-12-01T10:00:00+00:00', 'Old', 'سؤال قديم', 5)")
    conn.commit()
    conn.close()
    save(1)
    assert [r["question"] for r in gh.rows()] == ["سؤال قديم", "سؤال 1"]


def test_without_settings_everything_stays_local(gh, monkeypatch):
    monkeypatch.setattr(feedback_store, "GH_REPO", "")
    monkeypatch.setattr(feedback_store, "_TRANSPORT", httpx.MockTransport(
        lambda r: pytest.fail("no request may be sent")))
    save(1, rating=3)
    rows = feedback_store.get_all()
    assert len(rows) == 1 and rows[0]["rating"] == 3
    assert feedback_store.export_excel().exists()


def test_excel_refuses_control_characters_so_they_are_removed(gh):
    save(1, note="ok\x07 fine")
    assert gh.rows()[0]["feedback_text"] == "ok fine"
