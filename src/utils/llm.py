"""
Central helper for constructing the Claude chat client.

Newer reasoning-style models (e.g. claude-sonnet-5, claude-opus-4-8) DEPRECATE the
`temperature` parameter and return a 400 error if it is supplied. This helper
omits `temperature` for those models so the same code works across every model.
"""

from langchain_anthropic import ChatAnthropic

# Models that reject the `temperature` parameter.
NO_TEMPERATURE_MODELS = {
    "claude-sonnet-5",
    "claude-opus-4-8",
    "claude-fable-5",
    # Claude 5.5 models (Anthropic model docs, 15 Nov 2026): non-default sampling values are a 400.
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-haiku-5-5",
}

# Models that reject forced tool use (tool_choice "any" / "tool" is a 400). LangChain's default
# structured output forces a tool call, so on these models it uses Claude's structured outputs
# (output_config.format) instead. Other models keep the forced tool call.
NO_FORCED_TOOL_MODELS = {
    "claude-sonnet-5-5",
    "claude-opus-5-5",
}


# Models whose thinking blocks are bound to the conversation ("preserved thinking"): a request
# that changes the earlier part of the conversation, the tool list included, can be rejected.
# On these models the agent keeps its tools when it asks for a final answer (tool_choice "none").
PRESERVED_THINKING_MODELS = {
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-haiku-5-5",
}


def supports_temperature(model: str) -> bool:
    return model not in NO_TEMPERATURE_MODELS


def keeps_tools_when_answering(model: str) -> bool:
    return model in PRESERVED_THINKING_MODELS


def structured_output_method(model: str) -> str:
    """The `method` for ChatAnthropic.with_structured_output on this model."""
    return "json_schema" if model in NO_FORCED_TOOL_MODELS else "function_calling"


def content_to_text(content) -> str:
    """Plain text of a model response. Reasoning models (e.g. claude-sonnet-5) return a list
    of blocks (thinking + text) instead of a string; only the text blocks are kept."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b if isinstance(b, str) else b.get("text", "")
                       for b in content
                       if isinstance(b, str) or (isinstance(b, dict)
                                                 and b.get("type") in (None, "text")))
    return str(content or "")


def usage_of(response, model: str) -> dict:
    """Token counts and estimated cost (per-token prices of CostTracker) of one response."""
    um = getattr(response, "usage_metadata", None) or {}
    tin, tout = int(um.get("input_tokens", 0) or 0), int(um.get("output_tokens", 0) or 0)
    try:
        from src.utils.cost_tracker import CostTracker
        price = CostTracker.PRICING.get(model, {"input": 3.0, "output": 15.0})
    except Exception:  # pragma: no cover
        price = {"input": 3.0, "output": 15.0}
    return {"input_tokens": tin, "output_tokens": tout, "total_tokens": tin + tout,
            "cost_usd": round(tin / 1e6 * price["input"] + tout / 1e6 * price["output"], 6)}


def make_chat(model: str, api_key: str, temperature=None, max_tokens: int = 4096,
              timeout=None, max_retries=None, **kwargs) -> ChatAnthropic:
    """Build a ChatAnthropic client, omitting `temperature` when unsupported."""
    params = {"model": model, "max_tokens": max_tokens, "anthropic_api_key": api_key}
    if timeout is not None:
        params["default_request_timeout"] = timeout
    if max_retries is not None:
        params["max_retries"] = max_retries
    if temperature is not None and supports_temperature(model):
        params["temperature"] = temperature
    params.update(kwargs)
    return ChatAnthropic(**params)


# ── OpenAI (used only for the LLM-as-judge, to allow cross-family evaluation) ──────
# Naming: standard chat models (gpt-4o, gpt-4.1, chatgpt-*) accept temperature and
# max_tokens; the "o" reasoning series (o1, o3, o4-*) reject temperature and use a
# different token parameter, so we omit both for them.
_OPENAI_REASONING_PREFIXES = ("o1", "o3", "o4")


def is_openai_model(model: str) -> bool:
    m = (model or "").lower()
    return m.startswith(("gpt-", "chatgpt", "o1", "o3", "o4"))


def make_openai_chat(model: str, api_key: str, temperature=None, max_tokens: int = 1500,
                     timeout=None, max_retries=None, **kwargs):
    """Build a ChatOpenAI client (lazy import so OpenAI is optional). Omits temperature
    and max_tokens for the reasoning series, which reject them."""
    from langchain_openai import ChatOpenAI
    is_reasoning = (model or "").lower().startswith(_OPENAI_REASONING_PREFIXES)
    params = {"model": model, "api_key": api_key}
    if not is_reasoning:
        params["max_tokens"] = max_tokens
        if temperature is not None:
            params["temperature"] = temperature
    if timeout is not None:
        params["timeout"] = timeout
    if max_retries is not None:
        params["max_retries"] = max_retries
    params.update(kwargs)
    return ChatOpenAI(**params)
