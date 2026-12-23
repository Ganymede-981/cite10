# Deploying Cite10 (Hugging Face Gradio Space + Vercel + Turso + Qdrant Cloud)

This guide deploys the 25-company Cite10 backend on a **free Hugging Face Gradio Space (`16 GB RAM, 2 vCPU`, zero credit card)** backed by **Turso (libSQL)** and **Qdrant Cloud**, with the **Stitch React UI (`frontend/`)** deployed on **Vercel** and automated weekly sync via **GitHub Actions**.

---

## Architecture Overview

```text
Vercel (frontend/ Stitch UI)  ──HTTPS (VITE_API_URL)──▶  Hugging Face Gradio Space (app.py, 16 GB RAM)
                                                            ├── Gradio UI at / + FastAPI routes (/ask, /companies, /health, /passages)
                                                            ├── Query embeddings via FastEmbed ONNX (bge-small + bm25, 0 PyTorch)
                                                            ├── Reranks via API (Cohere / Jina) & LLM via Gemini 3.5 Flash Lite
                                                            ├── Vectors ──▶ Qdrant Cloud (55,439 points)
                                                            └── Facts & Chunks ──▶ Turso Cloud (217k facts, 63k chunks)

GitHub Actions (.github/workflows/sync.yml)
  └── Weekly cron + manual "Run workflow" button: runs `cite10 sync --stateless`
```

---

## Step 1: Cloud Databases (Already Populated)

Your **Qdrant Cloud** (`55,439` vectors) and **Turso Cloud** (`25` companies, `300` filings, `217,322` facts, `63,318` chunks) are already seeded and verified.

---

## Step 2: Deploy Backend on Hugging Face Spaces (`Gradio` SDK — Free 16 GB RAM)

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space):
   - **License:** `mit`
   - **Space SDK:** **`Gradio`** (Blank template — **no billing/card required**)
   - **Hardware:** **`ZeroGPU`** (free tier default for Gradio Spaces; `2 vCPU, 16 GB RAM` container) or **`CPU basic`** (HF PRO)
2. Push this repository to the Hugging Face Space remote (make sure you force-add or push without `data/` or `.env`, which `.gitignore` already excludes):
   - [README.md](README.md) already has the required YAML header (`sdk: gradio`, `app_file: app.py`, `python_version: "3.12"`).
   - [requirements.txt](requirements.txt) installs Cite10 (with ONNX `fastembed`, zero PyTorch) + `gradio`.
   - [app.py](app.py) mounts the Gradio UI at `/` and keeps `/health`, `/companies`, `/ask`, and `/passages/{chunk_id}` live for Vercel.
3. Under **Space Settings $\rightarrow$ Variables and secrets**, add:
   - **Secrets:**
     - `TURSO_DATABASE_URL` = `libsql://...`
     - `TURSO_AUTH_TOKEN` = `<your-turso-token>`
     - `QDRANT_URL` = `https://...cloud.qdrant.io`
     - `QDRANT_API_KEY` = `<your-qdrant-key>`
     - `GEMINI_API_KEY` = `<your-gemini-key>`
     - `RERANKER_API_KEY` = `<your-cohere-or-jina-key>`
   - **Variables:**
     - `RERANKER_BACKEND` = `api`
     - `LLM_MODEL` = `gemini/gemini-3.5-flash-lite`
     - `LLM_FALLBACK_MODEL` = `gemini/gemini-2.5-flash`
     - `LLM_MAX_TOKENS` = `2048`
     - `LLM_MAX_CONTEXT_TOKENS` = `8000`
4. Verify your Space once built:
   - `https://<your-hf-username>-<your-space>.hf.space/` (Gradio UI)
   - `https://<your-hf-username>-<your-space>.hf.space/health` (JSON health check)

---

## Step 3: Deploy Stitch Frontend on Vercel (Optional, Recommended for Custom UI)

1. Import this GitHub repository at [vercel.com/new](https://vercel.com/new).
2. Set **Root Directory** to **`frontend`**.
3. Add Environment Variable:
   - **`VITE_API_URL`** = `https://<your-hf-username>-<your-space>.hf.space` *(no trailing slash)*
4. Click **Deploy** (Vercel uses [frontend/vercel.json](frontend/vercel.json) and runs `npm run build`).

---

## Step 4: Enable Automated Ingestion via GitHub Actions

Add these **Repository Secrets** in GitHub (**Settings $\rightarrow$ Secrets and variables $\rightarrow$ Actions**):
- `SEC_USER_AGENT` (e.g. `"Your Name your@email.com"`)
- `TURSO_DATABASE_URL`
- `TURSO_AUTH_TOKEN`
- `QDRANT_URL`
- `QDRANT_API_KEY`

Once set:
- **Automatic weekly sync:** Runs every Sunday (`0 6 * * 0` UTC) via [.github/workflows/sync.yml](.github/workflows/sync.yml), fetching new `10-K`/`10-Q` filings and keeping Qdrant Cloud active.
- **Manual company additions:** Go to **Actions $\rightarrow$ Sync SEC Filings $\rightarrow$ Run workflow**, enter new ticker(s) (and optional explicit CIKs), and click **Run workflow**.
