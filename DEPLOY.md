# Public Legal Assistant — run & deploy

A simple, public-facing webapp: **passcode → name + email → chat → per-answer rating +
written feedback**, saved to **SQLite (`feedback.db`) and Excel (`feedback.xlsx`)**, and to
`feedback.xlsx` in a private GitHub repository when that is set up (see below). It reuses
the internal engine (complete corpus, grounded citations, query-expansion retrieval). To protect
the Anthropic budget on a public link it uses a **passcode** and a
**per-visitor question cap**.

The model is fixed in `public_app.py`: every user gets Claude Sonnet 5.5 (since 16 Nov 2026).
A `PUBLIC_MODEL` variable left on a host is ignored.

## Environment variables
| var | required | default | purpose |
|---|---|---|---|
| `ANTHROPIC_API_KEY` | ✅ | — | LLM key (a server-side secret in prod) |
| `APP_PASSCODE` | recommended | *(empty = open)* | shared access code for your friends |
| `ADMIN_PASSCODE` | optional | — | unlocks the feedback download at `<url>/?admin=1` |
| `PUBLIC_MAX_QUESTIONS` | optional | `5` | per-visitor question cap |
| `DATA_DIR` | optional | `./data_local` | where `feedback.db` / `feedback.xlsx` are written |
| `FEEDBACK_GITHUB_REPO` | optional | — | private GitHub repository (`owner/name`) whose `feedback.xlsx` keeps every rating |
| `FEEDBACK_GITHUB_TOKEN` | optional | — | token with Contents read and write on that repository only |

## 1) Run locally
```bash
python3.14 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
DATA_DIR=./data_local APP_PASSCODE=test ADMIN_PASSCODE=admin \
  ./venv/bin/python -m streamlit run public_app.py
```
The API key goes in a `.env` file next to `public_app.py` (copy `.env.example`), or in the
environment. The first start downloads the embedding model (about 1 GB, one time).
Open http://localhost:8501 → enter `test` → name/email → ask a question → submit a rating +
feedback. Check `data_local/feedback.db` and `data_local/feedback.xlsx`. Admin/export:
http://localhost:8501/?admin=1 (enter `admin`).

## 2) Run with Docker (matches production)
```bash
docker build -t legal-public .
docker run -p 8501:8501 \
  -e ANTHROPIC_API_KEY=sk-ant-... -e APP_PASSCODE=test -e ADMIN_PASSCODE=admin \
  -v "$PWD/data_local:/data" -e DATA_DIR=/data \
  legal-public
```
The build pre-downloads the embedding model (one-time). The `-v …:/data` mount keeps feedback on
the host.

## 3) Deploy on Streamlit Community Cloud (free)
1. On share.streamlit.io, choose **Create app**, pick this repository, branch `main` and the file
   `public_app.py`.
2. In **Advanced settings**, choose Python 3.14 if it is offered (the version the app was tested
   with), otherwise the newest version, and paste the
   secrets in TOML form, for example `ANTHROPIC_API_KEY = "..."`, `APP_PASSCODE = "..."`,
   `ADMIN_PASSCODE = "..."`. The app copies these secrets into its environment.
3. Deploy. Streamlit installs `requirements.txt`. The app's disk is reset when the app sleeps or
   restarts, so set up the Excel file on GitHub (section below) to keep the ratings.

## 4) Deploy on Render
Render gives a Docker web service + a **persistent disk** (so `feedback.db`/`.xlsx` survive
restarts) + dashboard **secrets**.

1. Push this repo to GitHub (the API key is **not** in the repo — `.env` is git-ignored).
2. In Render: **New → Blueprint**, connect the repo. It reads [`render.yaml`](render.yaml)
   (service `legal-assistant-public`, a 1 GB disk at `/data`).
   - Or create the service manually: **New → Web Service → Docker**, Health Check Path
     `/_stcore/health`, add a 1 GB disk at `/data`.
3. Set env vars in the dashboard: `ANTHROPIC_API_KEY` (secret), `APP_PASSCODE`, `ADMIN_PASSCODE`.
   `DATA_DIR` and `PUBLIC_MAX_QUESTIONS` come from `render.yaml`.
4. Deploy. Open the URL, run one end-to-end test, then share the link + passcode with your friends.

**Plan/RAM:** the embedding model + torch need ~1–1.5 GB RAM → use **Standard (2 GB)**. Starter
(512 MB) may work now that the reranker is disabled, but can OOM under load.

## Keeping the ratings in an Excel file (needed on Streamlit Cloud)
Streamlit Community Cloud erases the app's disk when the app sleeps (about a day without
visits) or restarts, and `feedback.db` goes with it. To keep every rating, the app can add each
one as a row to `feedback.xlsx` in a **private** GitHub repository:

1. On GitHub, create a new **private** repository, for example `legal-assistant-feedback`
   (tick "Add a README file"). The app refuses to write to a public repository, because the
   rows contain the testers' names and emails.
2. Create a token: GitHub → Settings → Developer settings → Personal access tokens →
   **Fine-grained tokens** → Generate new token. Repository access: **Only select repositories**,
   choose the new repository. Permissions → Repository permissions → **Contents: Read and write**.
   Choose a long expiration (for example one year), since uploads stop when the token expires.
3. Add two secrets to the app (Streamlit: app menu → Settings → Secrets):
   ```toml
   FEEDBACK_GITHUB_REPO = "your-user/legal-assistant-feedback"
   FEEDBACK_GITHUB_TOKEN = "github_pat_..."
   ```
4. Save, then choose **Reboot app** in the app menu (the settings are read when the app starts).
   Submit one test rating, then open the repository: `feedback.xlsx`
   appears with one row (columns ts, name, email, question, answer, rating, feedback_text,
   session_id, uid). Each new rating adds a row.

How it behaves: the app downloads the file, appends the new row and uploads it against the
version it downloaded, so an upload never drops earlier rows, and the repository history keeps
every earlier version. If GitHub cannot be reached, the rating stays on the app's disk and is
sent with the next rating. The admin page (`<url>/?admin=1`) says where ratings are kept and
warns about ratings not uploaded yet.

## Collecting the feedback
- Open `feedback.xlsx` in the private feedback repository on GitHub (Download raw file), or
- go to `<your-url>/?admin=1`, enter `ADMIN_PASSCODE`, and **Download feedback.xlsx** (or view the
  table). Without the GitHub settings, the data lives only in `feedback.db` on the app's disk.

## Notes
- Every question spends your Anthropic budget — keep the passcode private and the cap modest.
- The two apps share `src/`; the reasoning sub-agent added for the ablation is also available to
  this public chat (intended).
