"""
Public end-user webapp: Lebanese Legal Assistant.

A deliberately simple, single-purpose Streamlit app for friends/testers:
  passcode gate -> name+email -> chat with the legal assistant -> after each answer,
  leave a star rating + written feedback (saved to SQLite + Excel, and to feedback.xlsx
  in a private GitHub repository when FEEDBACK_GITHUB_REPO / FEEDBACK_GITHUB_TOKEN are set).

It reuses the exact engine of the internal app (AgenticLegalAssistant + the shared
vectorstore), so the complete corpus, grounded citations and query-expansion
retrieval all apply. No tabs, no sidebar, no model/option pickers. Users always get
Claude Sonnet 5.5 (since 16 Nov 2026; the model is fixed in the code, PUBLIC_MODEL is not read).

Look and feel (15 Nov 2026): warm ivory, legal navy and gold accents, shared with the research
app through .streamlit/config.toml. While an answer is written, the research steps of the
assistant are shown live. Sources list the cited articles first. The star rating starts
empty, so every saved rating is one the tester chose.

Run locally:
  DATA_DIR=./data_local APP_PASSCODE=test \
    ./venv/bin/python -m streamlit run public_app.py

Env:
  ANTHROPIC_API_KEY   (required: the LLM key; a server-side secret in prod)
  APP_PASSCODE        (optional: shared access code; empty = no gate)
  PUBLIC_MAX_QUESTIONS(default 5: per-visitor question cap)
  DATA_DIR            (default ./data_local: where feedback.db / feedback.xlsx live)
  ADMIN_PASSCODE      (optional: unlocks a feedback Excel download at ?admin=1)
  FEEDBACK_GITHUB_REPO / FEEDBACK_GITHUB_TOKEN (optional: private repo "owner/name" + a token
                      that can write its contents; every rating is added to feedback.xlsx there,
                      so ratings survive restarts of Streamlit Cloud)
"""
import html
import os
import re
import sys
import uuid

import streamlit as st

# Make `from src...` work no matter the launch cwd (Docker WORKDIR, etc.).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.ui_theme import icon as _svg, style_block as _style_block  # noqa: E402

# On Streamlit Community Cloud, configuration is provided via st.secrets rather than
# real env vars. Mirror it into os.environ so both this app AND the underlying engine
# (which reads ANTHROPIC_API_KEY etc. from the environment) pick it up. No-op locally
# / in Docker where secrets come from real env vars.
try:
    for _k, _v in st.secrets.items():
        os.environ.setdefault(_k, str(_v))
except Exception:
    pass

# ── Config from environment ──────────────────────────────────────────────────
PASSCODE = os.getenv("APP_PASSCODE", "").strip()
ADMIN_PASSCODE = os.getenv("ADMIN_PASSCODE", "").strip()
try:
    MAX_Q = max(1, int(os.getenv("PUBLIC_MAX_QUESTIONS", "5")))
except ValueError:
    MAX_Q = 5

# The one model of the public app: Claude Sonnet 5.5. It is fixed here on purpose (16 Nov 2026):
# an old PUBLIC_MODEL setting left on a host cannot switch testers to another model.
MODEL, MODEL_LABEL = "claude-sonnet-5-5", "Claude Sonnet 5.5"

# Example questions shown to help users get started (simple, representative).
EXAMPLES = [
    (":material/gavel:", "ما هي عقوبة السرقة في القانون اللبناني؟"),
    (":material/compare_arrows:", "ما الفرق بين القتل العمد والقتل عن إهمال؟"),
    (":material/balance:", "متى يُطبَّق العذر المخفف في جرائم القتل؟"),
    (":material/personal_injury:", "قام شخص بضرب آخر وأحدث أذى، ما العقوبة المتوقعة؟"),
]
_USER_AVATAR, _AI_AVATAR = ":material/person:", ":material/balance:"

st.set_page_config(page_title="Lebanese Legal Assistant", page_icon="⚖️",
                   layout="centered", initial_sidebar_state="collapsed")

# ── Styling: warm ivory, ink and gold; Streamlit chrome hidden ───────────────
# Widget colors and the body font (IBM Plex Sans Arabic, Arabic + Latin) come from
# .streamlit/config.toml; color tokens, title fonts and icons from src/ui_theme.py.
_CSS = """
/* Streamlit chrome */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], header[data-testid="stHeader"] {display:none !important;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none !important;}
.stApp{background:radial-gradient(900px 420px at 50% -140px,#FFFDF8 0%,rgba(255,253,248,0) 72%),var(--lx-bg);}
[data-testid="stMainBlockContainer"], .block-container{max-width:860px;padding-top:1.3rem;padding-bottom:7.5rem;}
textarea, input[type="text"]{unicode-bidi:plaintext;}

/* top bar */
.lx-top{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:.75rem;
  padding:.2rem 0 1rem;border-bottom:1px solid var(--lx-line);}
.lx-brand{display:flex;align-items:center;gap:.75rem;}
.lx-mark{width:44px;height:44px;border-radius:13px;background:linear-gradient(150deg,var(--lx-navy-3),var(--lx-navy-2));color:var(--lx-gold-light);
  display:grid;place-items:center;flex:none;
  box-shadow:0 8px 18px -10px rgba(24,63,99,.7), inset 0 0 0 1px rgba(214,184,111,.5);}
.lx-name{font-family:var(--lx-serif);font-size:1.22rem;font-weight:600;letter-spacing:-.01em;
  color:var(--lx-ink);line-height:1.15;}
.lx-name-ar{font-family:var(--lx-ar-serif);font-size:1rem;color:var(--lx-gold-ink);line-height:1.25;}
.lx-top-right{display:flex;align-items:center;gap:.5rem;flex-wrap:wrap;justify-content:flex-end;}
.lx-chip{display:inline-flex;align-items:center;gap:.45rem;padding:.34rem .75rem;border-radius:999px;
  background:var(--lx-card);border:1px solid var(--lx-line);font-size:.8rem;color:var(--lx-ink2);
  white-space:nowrap;}
.lx-chip .lx-ic{color:var(--lx-gold);}
.lx-dots{display:inline-flex;gap:3px;}
.lx-dots i{width:7px;height:7px;border-radius:50%;background:var(--lx-line2);display:block;}
.lx-dots i.on{background:var(--lx-gold);}

/* hero and titles */
.lx-hero{text-align:center;padding:1.5rem .4rem .6rem;}
.lx-eyebrow{display:inline-flex;align-items:center;gap:.5rem;padding:.32rem .85rem;border-radius:999px;
  background:var(--lx-gold-soft);color:var(--lx-gold-ink);font-size:.78rem;font-weight:600;letter-spacing:.02em;}
.lx-h1{font-family:var(--lx-serif);font-weight:600;font-size:clamp(1.75rem,4.4vw,2.55rem);line-height:1.12;
  letter-spacing:-.02em;color:var(--lx-ink);margin:.85rem 0 .35rem;}
.lx-h1-ar{font-family:var(--lx-ar-serif);font-size:clamp(1.12rem,2.6vw,1.38rem);color:var(--lx-gold-ink);
  margin:0 0 .75rem;line-height:1.5;}
.lx-h2{font-family:var(--lx-serif);font-weight:600;font-size:1.7rem;color:var(--lx-ink);letter-spacing:-.01em;
  margin:.2rem 0 .3rem;}
.lx-lead{color:var(--lx-ink2);font-size:1rem;line-height:1.65;max-width:600px;margin:0 auto;}
.lx-feats{display:flex;justify-content:center;flex-wrap:wrap;gap:.5rem;margin-top:1.05rem;}
.lx-feat{display:inline-flex;align-items:center;gap:.4rem;background:var(--lx-card);border:1px solid var(--lx-line);
  border-radius:999px;padding:.38rem .8rem;font-size:.82rem;color:var(--lx-ink2);}
.lx-feat .lx-ic{color:var(--lx-gold);}
.lx-lock{width:54px;height:54px;margin:0 auto .8rem;border-radius:16px;display:grid;place-items:center;
  background:linear-gradient(150deg,var(--lx-navy-3),var(--lx-navy-2));color:var(--lx-gold-light);box-shadow:0 10px 24px -12px rgba(24,63,99,.7);}
.lx-greet{padding:1.3rem .2rem .2rem;}
.lx-greet .lx-h2{font-size:1.85rem;}
.lx-sub{color:var(--lx-ink2);font-size:.98rem;}
.lx-label{font-size:.76rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--lx-muted);
  margin:.3rem 0 -.35rem;}

/* cards and forms */
.lx-card{background:var(--lx-card);border:1px solid var(--lx-line);border-radius:16px;padding:1.05rem 1.25rem;
  box-shadow:var(--lx-shadow);}
.lx-card-title{display:flex;align-items:center;gap:.5rem;font-weight:600;color:var(--lx-ink);font-size:.95rem;
  margin-bottom:.4rem;}
.lx-card-title .lx-ic{color:var(--lx-gold);}
.lx-scope-ar{direction:rtl;text-align:right;color:var(--lx-ink);line-height:1.9;font-size:.97rem;}
.lx-scope-en{color:var(--lx-muted);font-size:.87rem;line-height:1.6;margin-top:.6rem;padding-top:.6rem;
  border-top:1px dashed var(--lx-line);}
[data-testid="stForm"]{background:var(--lx-card);border:1px solid var(--lx-line) !important;border-radius:18px !important;
  padding:1.25rem 1.35rem 1.1rem !important;box-shadow:var(--lx-shadow);}
.lx-form-title{font-weight:600;font-size:1rem;color:var(--lx-ink);}
.lx-form-sub{font-size:.84rem;color:var(--lx-muted);margin-top:.1rem;}
[data-testid^="stBaseButton-primary"]{box-shadow:0 8px 18px -10px rgba(31,78,121,.6);
  transition:transform .15s ease, box-shadow .2s ease;}
[data-testid^="stBaseButton-primary"]:hover{transform:translateY(-1px);box-shadow:0 12px 24px -12px rgba(31,78,121,.65);}

/* example questions */
[class*="st-key-ex_"] button{background:var(--lx-card) !important;border:1px solid var(--lx-line) !important;
  border-radius:14px !important;min-height:64px;padding:.75rem 1rem !important;justify-content:flex-start !important;
  direction:rtl;box-shadow:0 1px 2px rgba(26,24,20,.04);
  transition:transform .15s ease, box-shadow .2s ease, border-color .2s ease;}
[class*="st-key-ex_"] button:hover{border-color:var(--lx-gold) !important;transform:translateY(-2px);
  box-shadow:var(--lx-shadow);}
[class*="st-key-ex_"] button p{font-size:.95rem;line-height:1.6;text-align:right;color:var(--lx-ink);}
[class*="st-key-ex_"] button [data-testid="stIconMaterial"]{color:var(--lx-gold);}

/* chat messages */
[data-testid="stChatMessage"]{background:transparent !important;padding:.3rem 0 !important;gap:.8rem;}
[data-testid="stChatMessageAvatarCustom"]{width:2.15rem;height:2.15rem;border-radius:11px;background:var(--lx-navy);}
[data-testid="stChatMessageAvatarCustom"] [data-testid="stIconMaterial"]{color:var(--lx-gold-light);}
[data-testid="stChatMessage"]:has(.lx-q){flex-direction:row-reverse;}
[data-testid="stChatMessage"]:has(.lx-q) [data-testid="stChatMessageAvatarCustom"]{background:var(--lx-gold-soft);}
[data-testid="stChatMessage"]:has(.lx-q) [data-testid="stChatMessageAvatarCustom"] [data-testid="stIconMaterial"]{color:var(--lx-gold-ink);}
.lx-q-row{display:flex;justify-content:flex-end;}
.lx-q{background:var(--lx-navy);color:var(--lx-on-navy);padding:.7rem 1.05rem;border-radius:16px 4px 16px 16px;max-width:88%;
  line-height:1.75;font-size:.98rem;box-shadow:0 10px 22px -16px rgba(24,63,99,.7);overflow-wrap:anywhere;}

/* answer */
.lx-answer{background:var(--lx-card);border:1px solid var(--lx-line);border-radius:4px 16px 16px 16px;
  padding:1.15rem 1.35rem;box-shadow:var(--lx-shadow);font-size:.99rem;line-height:1.9;color:var(--lx-ink);
  overflow-wrap:anywhere;}
.lx-answer[dir="rtl"]{text-align:right;}
.lx-answer h1, .lx-answer h2, .lx-answer h3, .lx-answer h4{font-size:1.04rem !important;font-weight:700 !important;
  line-height:1.5 !important;color:var(--lx-ink);margin:1.1rem 0 .45rem !important;padding:0 !important;
  padding-inline-start:.65rem !important;border-inline-start:3px solid var(--lx-gold);}
.lx-answer > :first-child{margin-top:0 !important;}
.lx-answer p{margin:.45rem 0;}
.lx-answer ul, .lx-answer ol{margin:.35rem 0;padding-inline-start:1.4rem;}
.lx-answer li{margin:.25rem 0;}
.lx-answer li::marker{color:var(--lx-gold);}
.lx-answer strong{color:#0F0D0A;font-weight:700;}
.lx-answer a{color:var(--lx-gold-ink);}
.lx-answer blockquote{margin:.6rem 0;padding:.55rem .9rem;background:var(--lx-soft);color:var(--lx-ink2);
  border-inline-start:3px solid var(--lx-line2);border-radius:8px;}
.lx-answer table{border-collapse:collapse;width:100%;margin:.6rem 0;font-size:.92rem;}
.lx-answer th, .lx-answer td{border:1px solid var(--lx-line);padding:.45rem .6rem;text-align:start;}
.lx-answer th{background:var(--lx-soft);}
.lx-answer hr{border:none;border-top:1px solid var(--lx-line);margin:1rem 0;}
.lx-answer code{background:var(--lx-soft);color:var(--lx-gold-ink);padding:.1rem .35rem;border-radius:5px;font-size:.88em;}

/* citations check */
.lx-meta{display:flex;flex-wrap:wrap;gap:.45rem;}
.lx-pill{display:inline-flex;align-items:center;gap:.35rem;padding:.3rem .7rem;border-radius:999px;
  font-size:.8rem;font-weight:500;border:1px solid transparent;}
.lx-ok{background:var(--lx-green-soft);color:var(--lx-green);border-color:var(--lx-green-line);}
.lx-warn{background:var(--lx-amber-soft);color:var(--lx-amber);border-color:#F0DDB4;}

/* expanders (sources, research steps) */
[data-testid="stExpander"] details{background:var(--lx-card);border:1px solid var(--lx-line) !important;
  border-radius:14px !important;box-shadow:0 1px 2px rgba(26,24,20,.04);}
[data-testid="stExpander"] summary p{font-weight:600;color:var(--lx-ink2);font-size:.92rem;}
[data-testid="stExpander"] summary:hover p{color:var(--lx-ink);}
[data-testid="stExpander"] summary [data-testid="stIconMaterial"]{color:var(--lx-gold);}
[data-testid="stExpanderDetails"] [data-testid="stMarkdownContainer"] p{unicode-bidi:plaintext;text-align:start;
  margin-bottom:.1rem;}
[data-testid="stExpanderDetails"] [data-testid="stMarkdownContainer"] p [data-testid="stIconMaterial"]{color:var(--lx-gold);}
.lx-src-sum{font-size:.78rem;color:var(--lx-muted);margin:0 0 .25rem;}
.lx-src{border:1px solid var(--lx-line);border-radius:12px;padding:.65rem .85rem;margin:.5rem 0;background:var(--lx-soft);}
.lx-src.is-cited{background:var(--lx-card);border-color:var(--lx-green-line);box-shadow:inset 3px 0 0 var(--lx-green);}
.lx-src-head{display:flex;align-items:center;flex-wrap:wrap;gap:.45rem;margin-bottom:.35rem;}
.lx-badge{font-size:.74rem;font-weight:600;border-radius:999px;padding:.12rem .6rem;white-space:nowrap;}
.lx-b-pc{background:var(--lx-gold-soft);color:var(--lx-gold-ink);}
.lx-b-cpc{background:#E9EDF2;color:#3D4A5C;}
.lx-b-rul{background:#EEEAE2;color:#5B5346;}
.lx-cited{font-size:.74rem;font-weight:600;color:var(--lx-green);}
.lx-src-meta{font-size:.76rem;color:var(--lx-muted);}
.lx-src-text{font-size:.86rem;color:var(--lx-ink2);line-height:1.75;}
.lx-src-text[dir="rtl"]{text-align:right;}

/* feedback */
[data-testid="stChatMessage"] [data-testid="stForm"]{background:var(--lx-soft);border-radius:14px !important;
  padding:.9rem 1.05rem .85rem !important;box-shadow:none;}
.lx-fb-title{font-weight:600;color:var(--lx-ink);font-size:.95rem;}
.lx-fb-sub{font-size:.8rem;color:var(--lx-muted);margin-top:.05rem;}
.lx-fb-done{display:inline-flex;align-items:center;gap:.4rem;color:var(--lx-green);background:var(--lx-green-soft);
  border:1px solid var(--lx-green-line);border-radius:999px;padding:.38rem .85rem;font-size:.85rem;font-weight:600;}

/* composer */
[data-testid="stBottomBlockContainer"]{background:linear-gradient(180deg,rgba(244,241,234,0) 0%,var(--lx-bg) 40%);
  padding-top:1.1rem;}
[data-testid="stChatInput"]{border-radius:16px !important;border:1px solid var(--lx-line2) !important;background:#FFFFFF !important;
  box-shadow:0 14px 32px -18px rgba(26,24,20,.35);transition:border-color .15s ease, box-shadow .2s ease;}
[data-testid="stChatInput"]:focus-within{border-color:var(--lx-gold) !important;
  box-shadow:0 0 0 3px rgba(176,141,79,.16),0 14px 32px -18px rgba(26,24,20,.35);}
[data-testid="stChatInputTextArea"]{text-align:start;font-size:.98rem;}

/* end of session, footer */
.lx-end{text-align:center;background:var(--lx-card);border:1px solid var(--lx-line);border-radius:18px;
  padding:1.4rem 1.2rem;box-shadow:var(--lx-shadow);}
.lx-end-icon{width:44px;height:44px;margin:0 auto .6rem;border-radius:50%;display:grid;place-items:center;
  background:var(--lx-green-soft);color:var(--lx-green);}
.lx-end-title{font-weight:600;font-size:1.02rem;color:var(--lx-ink);}
.lx-end-sub{font-size:.88rem;color:var(--lx-muted);margin-top:.3rem;}
.lx-foot{text-align:center;color:var(--lx-muted);font-size:.78rem;margin-top:.6rem;}

@media (max-width:640px){
  [data-testid="stMainBlockContainer"], .block-container{padding-left:.9rem;padding-right:.9rem;padding-top:.9rem;}
  .lx-top-right{width:100%;justify-content:flex-start;}
  .lx-name{font-size:1.06rem;}
  .lx-answer{padding:.95rem 1rem;}
  .lx-q{max-width:100%;}
  .lx-greet .lx-h2{font-size:1.55rem;}
  [data-testid="stChatMessage"]{gap:.5rem;}
  [data-testid="stChatMessageAvatarCustom"]{width:1.8rem;height:1.8rem;border-radius:9px;}
}
"""
st.html(_style_block(_CSS))


def _esc(value) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


# ── Markdown → HTML (plain escaped text if the markdown package is missing) ─
try:
    import markdown as _md

    def _to_html(text: str) -> str:
        return _md.markdown(text or "", extensions=["extra", "sane_lists"])
except Exception:
    def _to_html(text: str) -> str:
        return "<p>" + _esc(text).replace("\n", "<br>") + "</p>"


def _is_arabic(text: str) -> bool:
    ar = sum(1 for c in text if "؀" <= c <= "ۿ")
    la = sum(1 for c in text if c.isascii() and c.isalpha())
    return ar > la


def _render_question(text: str) -> None:
    body = _esc(text).replace("\n", "<br>")
    st.html(f'<div class="lx-q-row"><div class="lx-q" dir="auto">{body}</div></div>')


def _render_answer(text: str) -> None:
    _dir = "rtl" if _is_arabic(text or "") else "ltr"
    st.html(f'<div class="lx-answer" dir="{_dir}">{_to_html(text)}</div>')


def _render_citation_check(turn) -> None:
    """The cited article numbers, and whether each exists in the two codes."""
    verified, unverified = turn.get("verified") or [], turn.get("unverified") or []
    pills = []
    if verified:
        nums = " · ".join(_esc(n) for n in verified)
        pills.append(f'<span class="lx-pill lx-ok" title="These article numbers exist in the Penal Code or the '
                     f'Code of Criminal Procedure.">{_svg("check", 15)} Cites Art. {nums}</span>')
    if unverified:
        nums = " · ".join(_esc(n) for n in unverified)
        pills.append(f'<span class="lx-pill lx-warn" title="Check these numbers before relying on them.">'
                     f'{_svg("alert", 15)} Not found in the codes: {nums}</span>')
    if pills:
        st.html('<div class="lx-meta">' + "".join(pills) + "</div>")


def _render_sources(sources, cited) -> None:
    if not sources:
        return
    cited = {str(c) for c in (cited or [])}

    def _is_cited(s) -> bool:
        return s.get("kind") == "article" and str(s.get("number")) in cited

    ordered = [s for s in sources if _is_cited(s)] + [s for s in sources if not _is_cited(s)]
    n_art = sum(1 for s in sources if s.get("kind") == "article")
    n_rul = len(sources) - n_art
    parts = [f'<div class="lx-src-sum">{n_art} article{"s" if n_art != 1 else ""} · {n_rul} court '
             f'ruling{"s" if n_rul != 1 else ""}{" · cited articles first" if cited else ""}</div>']
    for s in ordered:
        txt = (s.get("text") or "").replace("\n", " ")
        _dir = "rtl" if _is_arabic(txt) else "ltr"
        if s.get("kind") == "article":
            code = s.get("code", "")
            cls = "lx-b-cpc" if "Procedure" in code else "lx-b-pc"
            head = f'<span class="lx-badge {cls}">{_esc(code)} · Art. {_esc(s.get("number", "?"))}</span>'
            if _is_cited(s):
                head += '<span class="lx-cited">✓ cited</span>'
        else:
            meta = " · ".join(x for x in [s.get("court", ""), s.get("outcome", "")] if x)
            head = (f'<span class="lx-badge lx-b-rul">Ruling {_esc(s.get("id", "?"))}</span>'
                    f'<span class="lx-src-meta">{_esc(meta)}</span>')
        card_cls = "lx-src is-cited" if _is_cited(s) else "lx-src"
        parts.append(f'<div class="{card_cls}"><div class="lx-src-head">{head}</div>'
                     f'<div class="lx-src-text" dir="{_dir}">{_esc(txt)}</div></div>')
    with st.expander(f"Sources · {len(sources)}", icon=":material/menu_book:"):
        st.html("".join(parts))


@st.cache_resource(show_spinner="Loading the legal assistant… (first load takes a moment)")
def _get_assistant():
    from src.rag.vectorstore import LegalVectorStore
    from src.orchestrator.agentic import AgenticLegalAssistant
    # Reranking is disabled in retrieval (it is net-negative for this Arabic corpus),
    # so skip loading the cross-encoder entirely: saves ~1 GB RAM on the host.
    vs = LegalVectorStore(use_reranking=False)
    vs.load_vectorstore()
    return AgenticLegalAssistant(model=MODEL, vectorstore=vs)


def _valid_email(e: str) -> bool:
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", e or ""))


# ── Session state ────────────────────────────────────────────────────────────
ss = st.session_state
ss.setdefault("gate_ok", not PASSCODE)      # no passcode configured → open
ss.setdefault("user", None)                 # {"name":..., "email":...}
ss.setdefault("session_id", uuid.uuid4().hex)
ss.setdefault("turns", [])                  # [{q, a, sources, cited, verified, unverified, fb_done}]
ss.setdefault("n_questions", 0)
ss.setdefault("pending", None)              # a question awaiting an answer


def _topbar(right_html: str = "") -> None:
    right = f'<div class="lx-top-right">{right_html}</div>' if right_html else ""
    st.html(f'<div class="lx-top"><div class="lx-brand"><div class="lx-mark">{_svg("scale", 23)}</div>'
            '<div><div class="lx-name">Lebanese Legal Assistant</div>'
            '<div class="lx-name-ar" dir="rtl" lang="ar">المساعد القانوني اللبناني</div></div></div>'
            f'{right}</div>')


def _quota_html(remaining: int) -> str:
    dots = ""
    if MAX_Q <= 10:
        dots = '<span class="lx-dots">' + "".join(
            '<i class="on"></i>' if k < remaining else "<i></i>" for k in range(MAX_Q)) + "</span>"
    word = "question" if remaining == 1 else "questions"
    return f'<span class="lx-chip" title="Questions left in this session">{dots}{remaining} {word} left</span>'


_SCOPE_HTML = (
    '<div class="lx-card">'
    f'<div class="lx-card-title">{_svg("bulb", 17)}<span dir="rtl" lang="ar">ما الذي يمكنك سؤاله؟</span></div>'
    '<div class="lx-scope-ar" lang="ar">مساعد قانوني حول القانون الجنائي اللبناني '
    '(قانون العقوبات وأصول المحاكمات الجزائية). يمكنك أن تسأل عن: العقوبات، '
    'أركان الجريمة، الظروف المشددة والمخففة، أو كيفية تطبيق القانون على حالة معيّنة.</div>'
    '<div class="lx-scope-en">Ask about Lebanese criminal law: penalties, elements of a crime, aggravating '
    'or mitigating circumstances, or how the law applies to a specific situation.</div>'
    '</div>'
)

_HERO_HTML = (
    '<div class="lx-hero">'
    '<span class="lx-eyebrow">Lebanese criminal law · <span lang="ar">القانون الجزائي اللبناني</span></span>'
    '<div class="lx-h1">Answers grounded in the articles of the law</div>'
    '<div class="lx-h1-ar" dir="rtl" lang="ar">إجابات مستندة إلى نصوص القانون الجزائي اللبناني</div>'
    '<p class="lx-lead">Ask in Arabic, French or English. The assistant searches the Penal Code, the Code of '
    'Criminal Procedure and a set of Lebanese court rulings, then answers with the articles it relied on.</p>'
    '<div class="lx-feats">'
    f'<span class="lx-feat">{_svg("book", 16)} Penal Code and Criminal Procedure</span>'
    f'<span class="lx-feat">{_svg("shield", 16)} Cited articles checked against the codes</span>'
    f'<span class="lx-feat">{_svg("langs", 16)} Arabic · French · English</span>'
    '</div></div>'
)


# ── Optional admin: download the collected feedback as Excel (?admin=1) ──────
def _maybe_admin():
    try:
        is_admin = st.query_params.get("admin") in ("1", "true", "yes")
    except Exception:
        is_admin = False
    if not is_admin:
        return
    _topbar('<span class="lx-chip">Admin · feedback export</span>')
    st.html('<div class="lx-greet"><div class="lx-h2">Feedback export</div>'
            '<div class="lx-sub">Every rating and comment left in the public app.</div></div>')
    if ADMIN_PASSCODE:
        if st.text_input("Admin passcode", type="password") != ADMIN_PASSCODE:
            st.stop()
    from src import feedback_store
    rows = feedback_store.get_all()
    if feedback_store.remote_enabled():
        st.caption(f"Ratings are kept in {feedback_store.GH_FILE} of the private GitHub repository "
                   f"{feedback_store.GH_REPO}.")
        waiting = feedback_store.pending_count()
        if waiting:
            st.warning(f"{waiting} rating(s) are not uploaded yet. They are sent with the next rating.")
    else:
        st.warning("Ratings are kept only on this server's disk, which Streamlit Cloud erases when the "
                   "app sleeps. Set FEEDBACK_GITHUB_REPO and FEEDBACK_GITHUB_TOKEN to keep them.")
    if feedback_store.last_remote_error:
        st.error(feedback_store.last_remote_error)
    st.metric("Feedback entries", len(rows))
    if rows:
        with open(feedback_store.export_excel(), "rb") as f:
            st.download_button("Download feedback.xlsx", f.read(), icon=":material/download:",
                               file_name="feedback.xlsx", type="primary",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.dataframe(rows, use_container_width=True, hide_index=True)
    st.stop()


_maybe_admin()

# ── 1) Passcode gate ─────────────────────────────────────────────────────────
if not ss.gate_ok:
    _topbar()
    st.html(f'<div class="lx-hero"><div class="lx-lock">{_svg("lock", 24)}</div>'
            '<div class="lx-h2">Welcome</div>'
            '<p class="lx-lead">Please enter the access code you were given.</p></div>')
    with st.form("gate"):
        code = st.text_input("Access code", type="password")
        if st.form_submit_button("Enter", type="primary", use_container_width=True):
            if code == PASSCODE:
                ss.gate_ok = True
                st.rerun()
            else:
                st.error("Incorrect access code.")
    st.stop()

# ── 2) Welcome: name + email + scope ─────────────────────────────────────────
if not ss.user:
    _topbar()
    st.html(_HERO_HTML)
    st.html(_SCOPE_HTML)
    with st.form("welcome"):
        st.html("<div class=\"lx-form-title\">Let's start with your details</div>"
                '<div class="lx-form-sub">A friendly assistant for Lebanese criminal law.</div>')
        name = st.text_input("Your name")
        email = st.text_input("Your email")
        st.caption("Your question, the assistant's answer, and your feedback are stored to help "
                   "evaluate and improve the system. This is legal information, not legal advice.")
        if st.form_submit_button("Start", type="primary", use_container_width=True):
            if not name.strip():
                st.error("Please enter your name.")
            elif not _valid_email(email):
                st.error("Please enter a valid email address.")
            else:
                ss.user = {"name": name.strip(), "email": email.strip()}
                st.rerun()
    st.stop()

# ── 3) Chat ──────────────────────────────────────────────────────────────────
from src import feedback_store  # noqa: E402

_remaining_now = MAX_Q - ss.n_questions - (1 if ss.pending else 0)
_topbar(f'<span class="lx-chip">{_svg("user", 15)}{_esc(ss.user["name"])}</span>'
        + _quota_html(max(0, _remaining_now)))


def _submit(question: str):
    """Queue a question (from the composer or an example) and rerun to answer it."""
    if question and question.strip() and (MAX_Q - ss.n_questions) > 0:
        ss.pending = question.strip()
        st.rerun()


# While a question is being answered, nothing may start a new run: a click would stop the
# answer half way, and the question would count without an answer.
_busy = bool(ss.pending)


def _render_feedback(i: int, t: dict) -> None:
    if t.get("fb_done"):
        st.html(f'<div class="lx-fb-done">{_svg("check", 16)} Thanks for your feedback!</div>')
        return
    saved = False
    with st.form(key=f"fb_{i}"):
        st.html('<div class="lx-fb-title">Was this answer helpful?</div>'
                '<div class="lx-fb-sub">Rate it from 1 to 5 stars. Your rating helps evaluate the assistant.</div>')
        rating = st.feedback("stars", key=f"rate_{i}")
        note = st.text_area("Your feedback (optional)", key=f"note_{i}",
                            placeholder="What was good, wrong, or missing?")
        if st.form_submit_button("Submit feedback", type="primary", disabled=_busy):
            if rating is None:
                st.warning("Please choose a star rating first.")
            else:
                try:
                    feedback_store.save_feedback(
                        session_id=ss.session_id, name=ss.user["name"],
                        email=ss.user["email"], question=t["q"], answer=t["a"],
                        rating=int(rating) + 1, feedback_text=note.strip())
                    t["fb_done"] = True
                    saved = True
                except Exception as e:
                    st.error(f"Could not save feedback: {e}")
    if saved:
        st.rerun()


# Render prior turns (question, answer, citation check, sources, feedback card).
for i, t in enumerate(ss.turns):
    with st.chat_message("user", avatar=_USER_AVATAR):
        _render_question(t["q"])
    with st.chat_message("assistant", avatar=_AI_AVATAR):
        _render_answer(t["a"])
        _render_citation_check(t)
        _render_sources(t.get("sources"), t.get("cited"))
        _render_feedback(i, t)

_remaining = MAX_Q - ss.n_questions

# Empty state: greeting, scope + clickable example questions to get users started.
# Held in an st.empty() slot so we can EXPLICITLY clear it the moment a question is
# queued: otherwise the chips linger (greyed) on screen while the answer computes,
# because Streamlit only drops un-re-emitted widgets when a run finishes, and the
# answering run blocks before it finishes.
intro_slot = st.empty()
if not ss.turns and not ss.pending and _remaining > 0:
    with intro_slot.container():
        st.html(f'<div class="lx-greet"><div class="lx-h2">Welcome, {_esc(ss.user["name"])}</div>'
                '<div class="lx-sub">Ask a question about Lebanese criminal law below.</div></div>')
        st.html(_SCOPE_HTML)
        st.html('<div class="lx-label">Try one of these</div>')
        _cols = st.columns(2)
        for j, (icon, ex) in enumerate(EXAMPLES):
            with _cols[j % 2]:
                if st.button(ex, key=f"ex_{j}", icon=icon, use_container_width=True):
                    _submit(ex)
else:
    intro_slot.empty()

# Composer / cap.
if _remaining <= 0:
    st.html(f'<div class="lx-end"><div class="lx-end-icon">{_svg("check", 22)}</div>'
            f'<div class="lx-end-title">You\'ve reached the {MAX_Q}-question limit for this session.</div>'
            '<div class="lx-end-sub">Thank you for testing the assistant! If an answer above has no rating '
            'yet, you can still rate it.</div></div>')
else:
    prompt = st.chat_input(f"Ask your legal question…  ({_remaining - (1 if _busy else 0)} left)",
                           disabled=_busy)
    if prompt:
        _submit(prompt)

# Live research steps, shown while an answer is being written.
_STEPS = {
    "research_agent": ("search", "Searching the codes and court rulings"),
    "analysis_agent": ("psychology", "Analysing the legal issues"),
    "reasoning_agent": ("account_tree", "Applying the law to the facts"),
    "citation_agent": ("fact_check", "Checking the articles to cite"),
    "citation_lookup": ("manage_search", "Looking up the cited articles"),
}


def _md_escape(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~:$])", r"\\\1", text)


def _progress(status):
    # expanded=True on every update: in Streamlit 1.56 an update without it folds the box.
    def on_event(ev):
        kind = ev.get("type")
        if kind == "thinking":
            status.update(label="Thinking…", expanded=True)
        elif kind == "tool_call":
            icon, label = _STEPS.get(ev.get("tool"), ("bolt", "Working"))
            query = " ".join(str(ev.get("query") or "").split())
            query = query if len(query) <= 140 else query[:139] + "…"
            status.markdown(f":material/{icon}: **{label}**" + (f"\n\n:gray[{_md_escape(query)}]" if query else ""))
            status.update(label=f"{label}…", expanded=True)
        elif kind == "answering":
            status.update(label="Writing the answer…", expanded=True)
    return on_event


# Answer a queued question LAST: this run has already re-rendered (and thus cleared)
# the example-chip positions above, so no stale, greyed chips linger during the wait.
if ss.pending:
    q = ss.pending
    ss.pending = None
    ss.n_questions += 1
    history = []
    for _t in ss.turns:
        history.append({"role": "user", "content": _t["q"]})
        history.append({"role": "assistant", "content": _t["a"]})
    with st.chat_message("user", avatar=_USER_AVATAR):
        _render_question(q)
    with st.chat_message("assistant", avatar=_AI_AVATAR):
        _status = st.status("Reading your question…", expanded=True)
        try:
            res = _get_assistant().chat(history, q, on_event=_progress(_status))
            _status.update(label=f"Answer ready · {res.get('latency_s', '?')} s", state="complete", expanded=False)
        except Exception as e:
            res = {"answer": f"Sorry, something went wrong: {e}", "sources": [], "citations": {}}
            _status.update(label="Something went wrong", state="error", expanded=False)
    _cits = res.get("citations", {}) or {}
    ss.turns.append({"q": q, "a": res.get("answer", ""),
                     "sources": res.get("sources", []),
                     "cited": _cits.get("cited", []),
                     "verified": _cits.get("verified", []),
                     "unverified": _cits.get("unverified", []),
                     "fb_done": False})
    st.rerun()

st.html(f'<div class="lx-foot">Powered by {_esc(MODEL_LABEL)} · session limited to {MAX_Q} questions · '
        'general legal information, not legal advice.</div>')
