"""The orchestrator must not return an answer that the output limit cut off."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("langchain_anthropic")
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.messages import AIMessage  # noqa: E402


class FakeLLM:
    """Returns the queued replies in order and records the calls."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def invoke(self, msgs):
        self.calls += 1
        return self.replies.pop(0)

    def bind_tools(self, tools):
        return self


class DummyStore:
    vectorstore = None

    def search(self, **kwargs):
        return []


def make_bot(monkeypatch, tool_llm, plain_llm, model="claude-sonnet-5-5"):
    from src.orchestrator import agentic
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    bot = agentic.AgenticLegalAssistant(model=model, vectorstore=DummyStore())
    bot.llm, bot._llm_plain = tool_llm, plain_llm
    return bot


def test_cut_answer_is_completed(monkeypatch):
    cut = AIMessage(content="### الوقائع المنتجة\nموكلكم في حالة سكر وال", response_metadata={"stop_reason": "max_tokens"})
    full = AIMessage(content="### الوقائع المنتجة\nالجواب الكامل.", response_metadata={"stop_reason": "end_turn"})
    tool_llm, plain_llm = FakeLLM([cut]), FakeLLM([full])
    bot = make_bot(monkeypatch, tool_llm, plain_llm)
    out = bot.chat([], "سؤال")
    assert out["answer"].endswith("الجواب الكامل.")
    assert out["truncated"]["final_cut"] and out["truncated"]["completed_after_cut"]
    assert plain_llm.calls == 1


def test_complete_answer_is_untouched(monkeypatch):
    full = AIMessage(content="جواب كامل.", response_metadata={"stop_reason": "end_turn"})
    tool_llm, plain_llm = FakeLLM([full]), FakeLLM([])
    bot = make_bot(monkeypatch, tool_llm, plain_llm)
    out = bot.chat([], "سؤال")
    assert out["answer"] == "جواب كامل."
    assert out["truncated"] == {"final_cut": False, "completed_after_cut": False, "rewrite_cut": False}
    assert plain_llm.calls == 0
