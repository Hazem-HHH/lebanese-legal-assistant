"""
System comparison + LLM-as-judge scoring.

Shared evaluation logic used by both the headless runner
(scripts/run_evaluation.py) and the in-app Benchmark tab. Keeping it here means
the script and the UI score identically.

Systems:
  multi_agent  — the full 7-agent LegalAIPipeline
  agentic      — the chat assistant (orchestrator that calls sub-agents as needed)
  single_agent — SingleAgentBaseline (one LLM call + RAG)
  no_rag       — NoRAGBaseline (one LLM call, model knowledge only)
"""

import re
import json
import time
from typing import List, Dict, Callable, Optional, Any

from loguru import logger

from src.config import get_config, DEFAULT_MODEL


JUDGE_DIMENSIONS = ["legal_correctness", "citation_quality", "completeness", "clarity"]
# Longest answer and reference the judge reads. The longest answers of the 14 November 2026
# smoke test were close to 6,000 characters, the earlier limit, so the limit was raised and every
# truncation is recorded (answer_truncated).
JUDGE_MAX_ANSWER_CHARS = 12000
JUDGE_MAX_REFERENCE_CHARS = 4000

JUDGE_PROMPT = """# CONTEXT
You are evaluating one answer produced by a Lebanese criminal-law AI system (Penal Code + Code
of Criminal Procedure). No human reference answer is available for this item, so judge on legal
soundness and quality alone.

# ROLE
You are an impartial Lebanese legal evaluation expert acting as an LLM-as-judge.

# ACTION
Read the user query and the AI's legal memorandum, then score four dimensions from 1 (poor) to
5 (excellent):
- legal_correctness: is the law stated correctly for Lebanese law?
- citation_quality: are article citations specific, relevant, and plausibly correct?
- completeness: does it fully address the question?
- clarity: is it well-structured and clear?

User Query: "{query}"

Legal Memorandum:
{memorandum}

# FORMAT
Return ONLY valid JSON (no prose, no code fences):
{{"legal_correctness":N,"citation_quality":N,"completeness":N,"clarity":N,"explanation":"one sentence"}}"""


# Used when the user supplied a ground-truth ("source of truth") answer: the judge
# scores the AI answer RELATIVE to that reference.
JUDGE_PROMPT_REF = """# CONTEXT
You are evaluating one answer produced by a Lebanese criminal-law AI system, and a human expert
has supplied a REFERENCE (ground-truth) answer. The reference is the standard of correctness —
judge the AI answer RELATIVE to it, not against your own opinion.

# ROLE
You are an impartial Lebanese legal evaluation expert acting as an LLM-as-judge.

# ACTION
Compare the AI answer against the reference and score four dimensions from 1 (poor) to 5
(excellent), judged AGAINST the reference:
- legal_correctness: does the AI answer agree with the reference on the law and the conclusion?
- citation_quality: are the cited articles consistent with the reference?
- completeness: does it cover what the reference covers?
- clarity: is it well-structured and clear?

User Query: "{query}"

REFERENCE (ground-truth) answer:
{reference}

AI Answer to evaluate:
{memorandum}

# FORMAT
Return ONLY valid JSON (no prose, no code fences):
{{"legal_correctness":N,"citation_quality":N,"completeness":N,"clarity":N,"explanation":"one sentence"}}"""


def _content_to_text(content) -> str:
    """Normalize an LLM response to plain text. Reasoning models (e.g. claude-sonnet-5)
    return `content` as a LIST of blocks (thinking + text) rather than a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "") for b in content
            if isinstance(b, dict) and b.get("type") in (None, "text") and "text" in b)
    return str(content or "")


def extract_json(text) -> dict:
    """Best-effort JSON extraction from an LLM response (string or block list)."""
    text = _content_to_text(text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {}


# ── Objective citation metrics (vs verified gold article numbers) ────────────────

# Arabic-Indic digits -> ASCII, so "المادة ٥٤٧" matches gold "547".
_AR_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# The word for article: Arabic singular, dual or plural, with the prefixes that can attach
# to it (و ف ب ك ل, then ال, which is written لل after ل as in للمادة), or English
# article / art.
_CITE_KEYWORD = re.compile(
    r"(?<![ء-ي])[وفبكل]{0,3}(?:ال)?(?:ماد(?:ة|ّة|تين|تان|تا|تي)|موادّ?)"
    r"|\barticles?\b|\bart\b\.?",
    re.IGNORECASE,
)
# What may follow the keyword: an optional رقم (number) or من (from), then one or more
# numbers, each optionally in parentheses and optionally followed by a paragraph reference
# (638/1 cites Article 638), joined by commas, و, and, or a range word.
_CONNECTOR = r"\s*(?:,|،|&|-|–|\band\b|\bto\b|إلى|الى|حتى|و)\s*"
_NUMBER = r"\(?\s*\d{1,4}\s*\)?(?:\s*/\s*\d{1,3})?"
_NUM_LIST = re.compile(r"\s*(?:(?:رقم|من)\s*)?(" + _NUMBER + r"(?:" + _CONNECTOR + _NUMBER + r")*)",
                       re.IGNORECASE)
_NUM_ITEM = re.compile(r"(?:(?P<conn>,|،|&|-|–|\band\b|\bto\b|إلى|الى|حتى|و)\s*)?"
                       r"\(?\s*(?P<num>\d{1,4})\s*\)?(?:\s*/\s*\d{1,3})?", re.IGNORECASE)
_RANGE_WORDS = {"-", "–", "to", "إلى", "الى", "حتى"}
_MAX_RANGE = 15        # "554 to 557" is expanded, a gap wider than this is not a range
_MAX_ARTICLE_NO = 999  # four-digit numbers after the keyword are years, not articles


def extract_cited_articles(text: str) -> set:
    """Extract the set of article numbers a memorandum cites (AR + EN forms).

    Normalizes Arabic-Indic digits, reads the prefixed forms of the Arabic word for
    article (للمادة, بالمادة, والمادة), numbers in parentheses or after رقم, lists joined by
    commas, و or and, and short ranges (554 to 557). A paragraph reference such as 638/1
    counts as Article 638 only.
    """
    text = (text or "").translate(_AR_INDIC)
    out = set()
    for kw in _CITE_KEYWORD.finditer(text):
        m = _NUM_LIST.match(text, kw.end())
        if not m:
            continue
        prev = None
        for item in _NUM_ITEM.finditer(m.group(1)):
            n = int(item.group("num"))
            if n > _MAX_ARTICLE_NO:
                prev = None
                continue
            conn = (item.group("conn") or "").lower()
            if prev is not None and conn in _RANGE_WORDS and 0 < n - prev <= _MAX_RANGE:
                out.update(str(x) for x in range(prev, n + 1))
            else:
                out.add(str(n))
            prev = n
    return out


def citation_metrics(cited: set, gold: set) -> dict:
    """Precision / recall / F1 of cited articles against the gold article set."""
    if not gold:
        return {}
    tp = len(cited & gold)
    precision = tp / len(cited) if cited else 0.0
    recall = tp / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "citation_precision": round(precision, 3),
        "citation_recall": round(recall, 3),
        "citation_f1": round(f1, 3),
        "cited_articles": sorted(cited),
        "gold_articles": sorted(gold),
    }


def _attach_citation_metrics(rec: dict, tc: dict) -> dict:
    """Add objective citation metrics to a record when the case carries gold."""
    gold = set(tc.get("relevant_articles") or tc.get("gold_articles") or [])
    if gold:
        rec.update(citation_metrics(extract_cited_articles(rec.get("memorandum", "")), gold))
    return rec


def build_judge(model: str = DEFAULT_MODEL) -> Callable[[str, str], dict]:
    """Return a function that scores a memorandum for a query.

    The judge may be a Claude model (default) or an OpenAI model. Using an OpenAI
    judge against a Claude-based system is a cross-family evaluation that reduces
    self-preference bias. The provider is chosen from the model id, and the matching
    API key must be set (ANTHROPIC_API_KEY or OPENAI_API_KEY).
    """
    from langchain_core.messages import HumanMessage
    from src.utils.llm import make_chat, make_openai_chat, is_openai_model, usage_of

    cfg = get_config()
    # Headroom for reasoning models (e.g. claude-sonnet-5) whose thinking blocks
    # would otherwise starve the JSON output at a small token cap.
    if is_openai_model(model):
        if not cfg.openai_api_key:
            raise ValueError(
                f"OPENAI_API_KEY is not set, but an OpenAI judge ('{model}') was requested. "
                "Add OPENAI_API_KEY to your .env to use an OpenAI judge.")
        judge = make_openai_chat(model=model, api_key=cfg.openai_api_key,
                                 temperature=0.0, max_tokens=1500)
        logger.info(f"Judge: OpenAI model '{model}' (cross-family evaluation)")
    else:
        judge = make_chat(model=model, api_key=cfg.anthropic_api_key,
                          temperature=0.0, max_tokens=1500)

    def score(query: str, memorandum: str, reference: str = None) -> dict:
        if not memorandum:
            return {}
        answer = memorandum[:JUDGE_MAX_ANSWER_CHARS]
        if reference and reference.strip():
            prompt = JUDGE_PROMPT_REF.format(
                query=query, reference=reference[:JUDGE_MAX_REFERENCE_CHARS], memorandum=answer)
        else:
            prompt = JUDGE_PROMPT.format(query=query, memorandum=answer)

        # Retry once if the model returns an unparseable / empty response (transient
        # on reasoning models), so a single hiccup does not zero-out a real answer.
        s = {}
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0}
        for _ in range(2):
            try:
                resp = judge.invoke([HumanMessage(content=prompt)])
                for k, v in usage_of(resp, model).items():
                    usage[k] += v
                s = extract_json(resp.content)
            except Exception as e:  # pragma: no cover
                logger.warning(f"judge call failed: {e}")
                s = {}
            if any(isinstance(s.get(d), (int, float)) for d in JUDGE_DIMENSIONS):
                break

        vals = [s.get(d) for d in JUDGE_DIMENSIONS if isinstance(s.get(d), (int, float))]
        s["avg_score"] = round(sum(vals) / len(vals), 2) if vals else None
        s["reference_based"] = bool(reference and reference.strip())
        s["judge_usage"] = {**usage, "cost_usd": round(usage["cost_usd"], 6)}
        s["answer_truncated"] = len(memorandum) > JUDGE_MAX_ANSWER_CHARS
        return s

    return score


# ── System runners ───────────────────────────────────────────────────────────────

def _run_multi_agent(cases, score_fn, vectorstore, model, progress) -> List[Dict[str, Any]]:
    from src.orchestrator.coordinator import LegalAIPipeline
    pipeline = LegalAIPipeline(model=model, vectorstore=vectorstore,
                               load_vectorstore=(vectorstore is None))
    records = []
    for i, tc in enumerate(cases):
        if progress:
            progress("multi_agent", i, len(cases), tc)
        r = pipeline.process_query(tc["query"])
        rec = {
            "id": tc.get("id", f"TC{i+1}"), "query": tc["query"], "system": "multi_agent",
            "success": r.get("success", False),
            "memorandum": r.get("memorandum", ""),
            "latency_s": r.get("total_latency_s"),
            "documents_retrieved": r.get("documents_retrieved"),
            "num_citations": r.get("validation", {}).get("num_citations"),
            "num_verified_citations": r.get("validation", {}).get("num_verified_citations"),
            "grounding": r.get("grounding"),
            "cost_usd": r.get("usage", {}).get("totals", {}).get("cost_usd"),
            "total_tokens": r.get("usage", {}).get("totals", {}).get("total_tokens"),
        }
        _attach_citation_metrics(rec, tc)
        if score_fn:
            rec["judge"] = score_fn(tc["query"], rec["memorandum"], tc.get("reference_answer"))
        records.append(rec)
    return records


def _run_agentic(cases, score_fn, vectorstore, model, progress) -> List[Dict[str, Any]]:
    """The agentic chat assistant (orchestrator that calls sub-agents as needed)."""
    from src.orchestrator.agentic import AgenticLegalAssistant
    assistant = AgenticLegalAssistant(model=model, vectorstore=vectorstore)
    records = []
    for i, tc in enumerate(cases):
        if progress:
            progress("agentic", i, len(cases), tc)
        r = assistant.chat([], tc["query"])
        cits = r.get("citations", {}) or {}
        usage = r.get("usage", {}) or {}
        rec = {
            "id": tc.get("id", f"TC{i+1}"), "query": tc["query"], "system": "agentic",
            "success": True,
            "memorandum": r.get("answer", ""),
            "latency_s": r.get("latency_s"),
            "num_citations": len(cits.get("cited", [])),
            "num_verified_citations": len(cits.get("verified", [])),
            "cost_usd": usage.get("cost_usd"),
            "total_tokens": usage.get("total_tokens"),
        }
        _attach_citation_metrics(rec, tc)
        if score_fn:
            rec["judge"] = score_fn(tc["query"], rec["memorandum"], tc.get("reference_answer"))
        records.append(rec)
    return records


def _run_baseline(cases, score_fn, system, vectorstore, model, progress) -> List[Dict[str, Any]]:
    if system == "single_agent":
        from src.baselines.single_agent_baseline import SingleAgentBaseline
        bl = SingleAgentBaseline(model=model, vectorstore=vectorstore)
    else:
        from src.baselines.no_rag_baseline import NoRAGBaseline
        bl = NoRAGBaseline(model=model)

    records = []
    for i, tc in enumerate(cases):
        if progress:
            progress(system, i, len(cases), tc)
        t0 = time.time()
        r = bl.process_query(tc["query"])
        lat = round(time.time() - t0, 2)
        rec = {
            "id": tc.get("id", f"TC{i+1}"), "query": tc["query"], "system": system,
            "success": r.get("success", False),
            "memorandum": r.get("memorandum", ""),
            "latency_s": lat,
            "documents_retrieved": r.get("documents_retrieved"),
            "cost_usd": (r.get("usage") or {}).get("cost_usd"),
            "total_tokens": (r.get("usage") or {}).get("total_tokens"),
        }
        _attach_citation_metrics(rec, tc)
        if score_fn:
            rec["judge"] = score_fn(tc["query"], rec["memorandum"], tc.get("reference_answer"))
        records.append(rec)
    return records


def run_system(
    system: str,
    cases: List[Dict],
    score_fn: Optional[Callable] = None,
    vectorstore: Optional[Any] = None,
    model: str = DEFAULT_MODEL,
    progress: Optional[Callable] = None,
) -> List[Dict[str, Any]]:
    """Run one system over the cases and return normalized per-query records.

    `progress(system, index, total, case)` is called before each query (for UI).
    """
    logger.info(f"Running system '{system}' over {len(cases)} cases")
    if system == "multi_agent":
        return _run_multi_agent(cases, score_fn, vectorstore, model, progress)
    if system == "agentic":
        return _run_agentic(cases, score_fn, vectorstore, model, progress)
    if system in ("single_agent", "no_rag"):
        return _run_baseline(cases, score_fn, system, vectorstore, model, progress)
    raise ValueError(f"Unknown system: {system}")


def summarize(records: List[Dict]) -> Dict[str, Dict]:
    """Aggregate records into per-system summary stats."""
    by_system: Dict[str, list] = {}
    for r in records:
        by_system.setdefault(r["system"], []).append(r)

    summary = {}
    for system, recs in by_system.items():
        ok = [r for r in recs if r.get("success")]
        scores = [r["judge"]["avg_score"] for r in recs if r.get("judge", {}).get("avg_score")]
        lats = [r["latency_s"] for r in recs if r.get("latency_s") is not None]
        costs = [r["cost_usd"] for r in recs if r.get("cost_usd") is not None]
        dim_avgs = {}
        for d in JUDGE_DIMENSIONS:
            vals = [r["judge"].get(d, 0) for r in recs if r.get("judge")]
            vals = [v for v in vals if v]
            dim_avgs[d] = round(sum(vals) / len(vals), 2) if vals else None

        def _avg(key):
            vals = [r[key] for r in recs if r.get(key) is not None]
            return round(sum(vals) / len(vals), 3) if vals else None

        summary[system] = {
            "n": len(recs), "ok": len(ok),
            "avg_score": round(sum(scores) / len(scores), 2) if scores else None,
            "avg_latency_s": round(sum(lats) / len(lats), 2) if lats else None,
            "avg_cost_usd": round(sum(costs) / len(costs), 5) if costs else None,
            # Objective citation metrics vs gold (when cases carry relevant_articles).
            "citation_precision": _avg("citation_precision"),
            "citation_recall": _avg("citation_recall"),
            "citation_f1": _avg("citation_f1"),
            "dimension_averages": dim_avgs,
        }
    return summary
