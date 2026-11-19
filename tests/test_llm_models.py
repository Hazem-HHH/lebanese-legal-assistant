"""The Claude 5.5 models (Claude Sonnet 5.5 is the model of the system since 16 Nov 2026): no
temperature, structured output without forced tool use where the model rejects it, the right
prices, and the tools kept for the final answer. No API call."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("langchain_anthropic")
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import llm  # noqa: E402
from src.utils.cost_tracker import CostTracker  # noqa: E402

NEW_MODELS = ("claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5")


def test_the_new_models_get_no_temperature():
    for model in NEW_MODELS:
        assert not llm.supports_temperature(model)
        assert llm.make_chat(model=model, api_key="test-key", temperature=0.2).temperature is None
    assert llm.make_chat(model="claude-haiku-4-5-20251001", api_key="test-key", temperature=0.2).temperature == 0.2


def test_structured_output_avoids_forced_tool_use_where_it_is_rejected():
    assert llm.structured_output_method("claude-sonnet-5-5") == "json_schema"
    assert llm.structured_output_method("claude-opus-5-5") == "json_schema"
    assert llm.structured_output_method("claude-haiku-5-5") == "function_calling"
    assert llm.structured_output_method("claude-sonnet-5") == "function_calling"   # earlier runs, unchanged


def test_the_system_runs_on_claude_sonnet_5_5(monkeypatch):
    from src.config import DEFAULT_MODEL
    from src.orchestrator import agentic

    class Store:
        vectorstore = None

        def search(self, **kwargs):
            return []

    assert DEFAULT_MODEL == "claude-sonnet-5-5"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert agentic.AgenticLegalAssistant(vectorstore=Store()).model == "claude-sonnet-5-5"


def test_prices_of_the_new_models():
    assert CostTracker.PRICING["claude-sonnet-5-5"] == {"input": 2.0, "output": 10.0}
    assert CostTracker.PRICING["claude-opus-5-5"] == {"input": 4.0, "output": 20.0}
    assert CostTracker.PRICING["claude-haiku-5-5"] == {"input": 0.10, "output": 0.50}
    response = type("R", (), {"usage_metadata": {"input_tokens": 1_000_000, "output_tokens": 100_000}})()
    assert llm.usage_of(response, "claude-opus-5-5")["cost_usd"] == 6.0


def test_agents_ask_for_structured_outputs_only_on_models_that_need_them(monkeypatch):
    from pydantic import BaseModel
    from src.agents.query_understanding_agent import QueryUnderstandingAgent

    class Out(BaseModel):
        x: int

    seen = {}

    class FakeStructured:
        def invoke(self, messages):
            return {"raw": None, "parsed": Out(x=1), "parsing_error": None}

    class FakeLLM:
        def with_structured_output(self, schema, **kwargs):
            seen.clear()
            seen.update(kwargs)
            return FakeStructured()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    for model, method in (("claude-sonnet-5-5", "json_schema"), ("claude-opus-5-5", "json_schema"),
                          ("claude-haiku-5-5", None), ("claude-sonnet-5", None)):
        agent = QueryUnderstandingAgent(model=model)
        agent.llm = FakeLLM()
        assert agent.invoke_structured("question", Out, system_prompt="system").x == 1
        assert seen.get("method") == method and seen.get("include_raw") is True


def test_the_agent_keeps_its_tools_for_the_final_answer_on_5_5_models(monkeypatch):
    from src.orchestrator import agentic

    class DummyStore:
        vectorstore = None

        def search(self, **kwargs):
            return []

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    for model in NEW_MODELS:
        bot = agentic.AgenticLegalAssistant(model=model, vectorstore=DummyStore())
        tool_names = [t["name"] for t in bot.llm.kwargs["tools"]]
        assert bot._llm_plain.kwargs["tool_choice"] == {"type": "none"}
        assert [t["name"] for t in bot._llm_plain.kwargs["tools"]] == tool_names     # same tools, same order
        assert "tool_choice" not in bot.llm.kwargs                                   # the loop still chooses freely
    bot = agentic.AgenticLegalAssistant(model="claude-sonnet-5", vectorstore=DummyStore())
    assert not hasattr(bot._llm_plain, "kwargs")      # Sonnet 5 (earlier runs): plain client, as before
