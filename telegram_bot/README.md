# MinerU + Gemini Telegram Bot

Processes uploaded PDF chapters sequentially (`PDF 1 → ZIP + HTML + Quota Report → PDF 2 → ...`) using:
1. **MinerU VLM** (`ocr=true`, `--optimize-dpi 0`, `--prefer-chunks`)
2. **Gemini Flaws + Tail Boundary** pass (`_audit/` crops + last 2 pages & `ANSWER KEY`)
3. **Gemini Page-by-Page Deep Verification** (4 PDF pages per batch; OCR fixes, `<br>` statement formatting, HTML `<table>` for tables/columnar options with `["A","B","C","D"]`, exact option order, answer key check, topic consistency)

## Model Chain & Quota Tracking
- Default top-model chain: `gemini-4-hydrogen → gemini-helium → gemini-3.8-flash` (`20 RPD` each, `5 RPM`, `250K TPM`).
- `14s` pacing between calls, exponential backoff retry on RPM/`429`/`503`, and automatic rotation on daily RPD exhaustion.
- Every finished PDF reports calls, tokens, peak RPM/TPM, and per-model RPD remaining (plus `/quota` anytime).

## Deploy on Render (Free Web Service)
1. Push this repo to GitHub.
2. Create a new **Web Service** on Render from the repo (Render detects `render.yaml` automatically).
3. Add secret env vars: `TELEGRAM_BOT_TOKEN`, `MINERU_API_KEY`, `GEMINI_API_KEY`, and optionally `ALLOWED_USER_IDS`.
4. Render automatically sets `RENDER_EXTERNAL_URL`, so the bot runs in **Webhook mode** (auto-wakes on Telegram messages) with `/health` on `$PORT` and `SKIP_RAPIDOCR=1` to stay safely under 512 MB RAM.

## Local Run
```bash
pip install -r telegram_bot/requirements.txt
cp telegram_bot/.env.example .env  # fill in keys
python telegram_bot/bot.py
```
Without `RENDER_EXTERNAL_URL`, the bot runs in **Polling mode**.

## Commands
- `/start` — Intro & current mode
- `/mode deep` — Full 3-step verification (default)
- `/mode fast` — MinerU + flaws & tail boundary only
- `/quota` — Per-model daily/minute Gemini usage
- `/queue` — Active & waiting PDFs
