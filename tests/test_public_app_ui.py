"""The public app keeps its whole flow: access code, welcome form, questions, sources,
rating, question cap and admin export. The engine is replaced by a fake (no API call) and
feedback is written to a temporary folder."""

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parent.parent / "public_app.py")
sys.path.insert(0, str(Path(__file__).parent.parent))

ANSWER = "### التحليل القانوني\nتنص **المادة 666 من قانون العقوبات** على العقوبة.\n\n- بند أول\n- بند ثان"
SOURCES = [
    {"kind": "article", "code": "Code of Criminal Procedure", "number": "66", "lang": "ar", "text": "نص\n\nالمادة"},
    {"kind": "article", "code": "Penal Code", "number": "666", "lang": "ar", "text": "كل من سحب شيكاً <دون> مؤونة"},
    {"kind": "ruling", "id": "25496", "court": "Beirut Criminal Felony Court", "outcome": "Conviction",
     "text": "Receiving stolen cheques"},
]
EVENTS = [{"type": "thinking"}, {"type": "tool_call", "tool": "research_agent", "query": "سحب [شيك] *"},
          {"type": "tool_result", "tool": "research_agent", "hits": 3}, {"type": "answering"}]


class FakeAssistant:
    calls = []
    models = []

    def __init__(self, model=None, vectorstore=None, **kwargs):
        self.model = model
        FakeAssistant.models.append(model)

    def chat(self, history, user_message, on_event=None):
        FakeAssistant.calls.append((list(history), user_message))
        for ev in EVENTS:
            if on_event:
                on_event(ev)
        return {"answer": ANSWER, "sources": SOURCES, "trace": [], "tools_used": 1, "usage": {}, "latency_s": 1.0,
                "citations": {"cited": ["66", "666", "999"], "verified": ["66", "666"], "unverified": ["999"]}}


class FakeVectorStore:
    def __init__(self, *args, **kwargs):
        pass

    def load_vectorstore(self):
        return self


@pytest.fixture
def store(monkeypatch, tmp_path):
    import streamlit as st
    agentic = types.ModuleType("src.orchestrator.agentic")
    agentic.AgenticLegalAssistant = FakeAssistant
    vectorstore = types.ModuleType("src.rag.vectorstore")
    vectorstore.LegalVectorStore = FakeVectorStore
    monkeypatch.setitem(sys.modules, "src.orchestrator.agentic", agentic)
    monkeypatch.setitem(sys.modules, "src.rag.vectorstore", vectorstore)
    from src import feedback_store
    monkeypatch.setattr(feedback_store, "DATA_DIR", tmp_path)
    monkeypatch.setattr(feedback_store, "DB_PATH", tmp_path / "feedback.db")
    monkeypatch.setattr(feedback_store, "XLSX_PATH", tmp_path / "feedback.xlsx")
    monkeypatch.setattr(feedback_store, "GH_REPO", "")
    monkeypatch.setattr(feedback_store, "GH_TOKEN", "")
    for k, v in {"APP_PASSCODE": "test", "ADMIN_PASSCODE": "adm", "PUBLIC_MAX_QUESTIONS": "2",
                 "DATA_DIR": str(tmp_path)}.items():
        monkeypatch.setenv(k, v)
    FakeAssistant.calls = []
    FakeAssistant.models = []
    st.cache_resource.clear()
    yield feedback_store
    st.cache_resource.clear()


def htmls(at):
    return " ".join(e.proto.body for e in at.get("html"))


def button(at, label):
    return next(b for b in at.button if b.label == label)


def settle(at):
    """One more run: AppTest keeps elements of runs cut short by st.rerun() in its tree."""
    return at.run()


def start_chat(name="Rania"):
    """A session that has passed the access code and the welcome form.

    (AppTest keeps the elements of a run interrupted by st.rerun() in its tree, so a test that
    clicks through the welcome form cannot interact further. The entry flow has its own test.)"""
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["gate_ok"] = True
    at.session_state["user"] = {"name": name, "email": "rania@example.com"}
    return at.run()


def test_entry_flow_reaches_the_chat(store):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].set_value("test")
    button(at, "Enter").click().run()
    by_label = {t.label: t for t in at.text_input}
    by_label["Your name"].set_value("Rania")
    by_label["Your email"].set_value("rania@example.com")
    button(at, "Start").click().run()
    assert at.session_state["user"] == {"name": "Rania", "email": "rania@example.com"}
    assert len(at.chat_input) == 1
    assert len([b for b in at.button if (b.key or "").startswith("ex_")]) == 4


def test_gate_rejects_a_wrong_code(store):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert [t.label for t in at.text_input] == ["Access code"]
    at.text_input[0].set_value("nope")
    button(at, "Enter").click().run()
    assert any("Incorrect access code." in e.value for e in at.error)
    assert [t.label for t in at.text_input] == ["Access code"]


def test_welcome_form_validates_name_and_email(store):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].set_value("test")
    button(at, "Enter").click().run()
    assert [t.label for t in at.text_input] == ["Your name", "Your email"]
    button(at, "Start").click().run()
    assert any("Please enter your name." in e.value for e in at.error)
    at.text_input[0].set_value("Rania")
    at.text_input[1].set_value("not-an-email")
    button(at, "Start").click().run()
    assert any("Please enter a valid email address." in e.value for e in at.error)


def test_chat_shows_examples_then_answers_one(store):
    at = start_chat()
    assert len(at.chat_input) == 1 and "(2 left)" in at.chat_input[0].placeholder
    examples = [b for b in at.button if (b.key or "").startswith("ex_")]
    assert len(examples) == 4
    page = htmls(at)
    assert "Welcome, Rania" in page and "2 questions left" in page
    settle(examples[0].click().run())
    assert FakeAssistant.calls == [([], "ما هي عقوبة السرقة في القانون اللبناني؟")]
    assert not [b for b in at.button if (b.key or "").startswith("ex_")]  # examples are gone
    page = htmls(at)
    assert 'class="lx-answer" dir="rtl"' in page and "<h3>" in page
    assert "Cites Art. 66 · 666" in page and "Not found in the codes: 999" in page
    assert "&lt;دون&gt;" in page  # source text is escaped
    assert page.index("Art. 66<") < page.index("Art. 666<") < page.index("Ruling 25496")
    # (AppTest lists an expander that has an icon under at.status)
    assert [e.label for e in [*at.expander, *at.status] if e.label.startswith("Sources")] == ["Sources · 3"]
    assert len(at.feedback) == 1 and at.feedback[0].value is None  # no preselected rating
    assert "(1 left)" in at.chat_input[0].placeholder and "1 question left" in htmls(at)


def test_rating_is_required_then_saved(store):
    at = start_chat()
    settle(at.chat_input[0].set_value("سحب رصيد الشيك بعد إصداره").run())
    button(at, "Submit feedback").click().run()
    assert any("Please choose a star rating first." in w.value for w in at.warning)
    assert store.get_all() == []
    at.feedback[0].set_value(3)
    at.text_area(key="note_0").set_value("  clear and cited  ")
    settle(button(at, "Submit feedback").click().run())
    rows = store.get_all()
    assert len(rows) == 1
    assert rows[0]["rating"] == 4 and rows[0]["feedback_text"] == "clear and cited"
    assert rows[0]["name"] == "Rania" and rows[0]["question"] == "سحب رصيد الشيك بعد إصداره"
    assert "Thanks for your feedback!" in htmls(at) and len(at.feedback) == 0


def test_history_and_question_cap(store):
    at = start_chat()
    settle(at.chat_input[0].set_value("سؤال أول").run())
    settle(at.chat_input[0].set_value("سؤال ثان").run())
    assert FakeAssistant.calls[1] == ([{"role": "user", "content": "سؤال أول"},
                                       {"role": "assistant", "content": ANSWER}], "سؤال ثان")
    assert len(at.chat_input) == 0
    assert "You've reached the 2-question limit for this session." in htmls(at).replace("&#x27;", "'")


def test_name_is_escaped(store):
    at = start_chat(name="<b>x</b>")
    page = htmls(at)
    assert "<b>x</b>" not in page and "&lt;b&gt;x&lt;/b&gt;" in page


def test_admin_export_needs_its_passcode(store):
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["admin"] = "1"
    at.run()
    assert [t.label for t in at.text_input] == ["Admin passcode"]
    assert len(at.metric) == 0
    at.text_input[0].set_value("adm").run()
    assert at.metric[0].label == "Feedback entries" and at.metric[0].value == "0"
    assert any("FEEDBACK_GITHUB_REPO" in w.value for w in at.warning)  # disk-only storage is flagged


def test_no_passcode_opens_the_welcome_form(store, monkeypatch):
    monkeypatch.setenv("APP_PASSCODE", "")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert [t.label for t in at.text_input] == ["Your name", "Your email"]


def test_the_public_app_always_uses_sonnet_5_5(store, monkeypatch):
    monkeypatch.setenv("PUBLIC_MODEL", "claude-sonnet-5")      # an old host setting is ignored
    at = start_chat()
    settle(at.chat_input[0].set_value("سؤال").run())
    assert FakeAssistant.models == ["claude-sonnet-5-5"]
    assert "Powered by Claude Sonnet 5.5" in htmls(at)
