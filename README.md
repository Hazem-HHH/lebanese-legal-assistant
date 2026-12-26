---
title: Lebanese Legal Assistant
emoji: ⚖️
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 8501
pinned: false
license: mit
short_description: A research assistant for Lebanese criminal law (Arabic).
---

# Lebanese Legal Assistant

A public, end-user assistant for **Lebanese criminal law** (Penal Code + Code of Criminal
Procedure), built for a Master's thesis. Ask a question in Arabic; the assistant retrieves the
relevant articles from the real corpus and answers with grounded citations, then collects a rating
and written feedback. Every user gets Claude Sonnet 5.5 (fixed in `public_app.py`).

**Runtime configuration** (set these in *Settings → Variables and secrets*):

| name | kind | purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | secret | LLM key (required) |
| `APP_PASSCODE` | secret | shared access code for testers |
| `ADMIN_PASSCODE` | secret | unlocks the feedback export at `?admin=1` |
| `FEEDBACK_GITHUB_REPO` | variable | private GitHub repository (`owner/name`) whose `feedback.xlsx` keeps every rating |
| `FEEDBACK_GITHUB_TOKEN` | secret | token with Contents read and write on that repository only |
| `PUBLIC_MAX_QUESTIONS` | variable | defaults to `5` |
| `DATA_DIR` | variable | defaults to `/data` |

Without `FEEDBACK_GITHUB_REPO` + `FEEDBACK_GITHUB_TOKEN`, feedback is stored locally and resets when the
app restarts. See `DEPLOY.md` for full details.
