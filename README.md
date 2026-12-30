# MinerU-Net Quizzy Bot

Convert NEET/JEE MCQ PDFs into standalone **Quizzy** or **Custom Test** HTML + ZIP bundles using **MinerU** OCR and optional **Gemini** or **OpenRouter (`:free` models only)** AI pipelines via Telegram or Antigravity.

## Pipelines

| ID | Mode | How it works | AI Quota |
| --- | --- | --- | --- |
| **P1 · Hybrid** | `v4` | Layout parser/detector skeleton overlaid with MinerU LaTeX, tables, and images | None |
| **P2 · Check** | `v3` | MinerU → Python draft JSON → 6-page chunk patch-check (Chat boxes or API) | Very low |
| **P3 · Allen** | `allen` | Allen module cropper (1 Q/page) → MinerU + dual AK check + Fixer grid | None (optional fixer) |
| **P4 · MinerU** | `mineru_only` | Raw MinerU bundle + chunked PDF/JSON for manual Gemini chat | None |
| **P5 · Direct** | `p5` | Raw MinerU output + PDF page PNGs sent in 6-page chunks straight to AI | Low (~2–3 calls/PDF) |
| **P6 · Full AI** | `ai` | Legacy full multi-stage AI pipeline (extract, rebox, SVG, verify) | High |
| **P7 · Antigravity** | `p7` | MinerU bundle + original PDF in **1 ZIP** (falls back to MinerU-only ZIP if > 2 GB / upload cap) | None |

> **OpenRouter safety:** Only models ending in `:free` (and `openrouter/free`) are allowed in `OpenRouterRouter`.

## Telegram Commands

The bot keeps a clean 5-command menu:
- `/start` — Open the Control Panel (pick provider, pipeline, output mode)
- `/keys` — Configure your Gemini / OpenRouter / MinerU API keys
- `/models` — Switch AI provider (`Gemini`, `OpenRouter :free`, `Hybrid`) and model
- `/queue` — View active/queued PDF jobs
- `/help` — Full pipeline guide and tips

## Environment Variables

Copy `.env.example` (if present) or set these in Render / your shell:
- `TELEGRAM_BOT_TOKEN` — Telegram bot token
- `MINERU_API_KEY` — MinerU API key (for OCR)
- `GEMINI_API_KEY` — Optional, for Gemini API pipelines (`P2`, `P5`, `P6`)
- `OPENROUTER_API_KEY` — Optional, for OpenRouter `:free` pipelines (`P2`, `P5`, `P6`)

> **Public repo safety:** `.env`, `*.env`, `*.pdf`, `*.zip`, `output*/`, and `telegram_bot/tmp_jobs/` are ignored in `.gitignore`. Never commit API keys or paste them into chat.

## Using Directly in Antigravity

This repo includes an Antigravity skill at [`skills/mineru-quizzy/SKILL.md`](skills/mineru-quizzy/SKILL.md):
1. **No key needed:** Upload your PDF + MinerU bundle (`*_mineru_bundle.zip` or `*_mineru.json`) and ask Antigravity to build your Quizzy/Test HTML + ZIP with a summary table.
2. **With your own MinerU key:** Save `MINERU_API_KEY` via Antigravity's secure credential prompt (do **not** paste it in chat), upload the PDF, and ask Antigravity to run OCR and build the verified bundle.
