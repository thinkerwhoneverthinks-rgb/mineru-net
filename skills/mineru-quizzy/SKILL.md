---
name: mineru-quizzy
description: Extract NEET/JEE MCQ PDFs into verified standalone Quizzy or Custom Test HTML + ZIP bundles using MinerU OCR results and this repository's build pipeline. Use when a user uploads a PDF (with or without a MinerU bundle zip/json) and asks to extract questions, build a quiz/test HTML, or audit OCR output.
---

# MinerU -> Quizzy / Custom Test Skill

Use this workflow whenever a user wants to extract a NEET/JEE MCQ PDF into a standalone HTML + ZIP quiz bundle using this repository.

## 1. Choose Input Mode

### Option A — No API Key Needed (Recommended for Public Users)
Accept either:
1. **1 file — P7 Antigravity ZIP** (`*_antigravity.zip`), which already contains `<slug>_content_list.json`, `<slug>_mineru.md`, `images/*`, **and `<slug>.pdf`** — unzip and use everything inside directly!
2. **2 files — P4 fallback**: the original question PDF (e.g., `chapter.pdf`) **plus** `*_mineru_bundle.zip` (or `*_mineru.json` with images).

### Option B — Live MinerU OCR (Requires `MINERU_API_KEY`)
If the user only uploaded the PDF and wants you to run MinerU OCR:
- **Never** ask the user to paste their API key into chat.
- Check if `MINERU_API_KEY` is already available in the environment.
- If missing, emit a secure HTTP secret credential card for host `mineru.net` with env var `MINERU_API_KEY`, then wait for the user to save it.
- Once configured, run `parse_mineru.py` on the PDF to produce `content_list.json`, `*.md`, and `images/`.

## 2. Extract, Write & Visually Check Against the PDF Together

**Always open and visually inspect the original PDF pages** (e.g., via `view_file` on the PDF) alongside MinerU's `content_list.json`, `.md`, and cropped `images/` **while writing the JSON** — never trust raw OCR blindly or guess missing words/options:
- **Fix OCR omissions, blanks & line breaks from the PDF verbatim**:
  - Whenever MinerU drops an option, clips a line, duplicates a phrase, or misreads a formula/symbol, read the exact printed text directly from the PDF page and fix it before building.
  - **Unescape Markdown blanks**: convert MinerU's `\_\_\_\_` / `\_` to clean solid blanks (`________`) — never leave backslashes (`\_`) in HTML or JSON.
  - **Format multi-statement questions with `<br>`**: put `<br>` before every statement marker (`(i)`, `(ii)`, `(iii)`, `(iv)`, `(v)`, `I.`, `II.`, `A.`, `B.`, `C.`, `D.`, `E.`, and `Choose the correct option.`) so statements read cleanly like the printed book (e.g., Q130, Q132, Q134).
- **Normalize question numbering & recover missed Qs**: Catch merged headings/dots without spaces (e.g., `103.Maximum` -> `103. Maximum`) so zero questions are skipped.
- **Preserve exact text & LaTeX**: Use MinerU LaTeX (`$...$`) for math/chemistry/physics formulas, fixing only clear OCR errors visible on the PDF pages. Strip running headers/footers and stray `(Page ...)` / `(NCERT, Page ...)` notes.
- **Keep exact topic/section headings** and question numbering (`n`).
- **Handle all 3 HTML table patterns (strictly matching `ai_v2/extractor.py` & `ai_v2/prompt_templates.py`)**:
  - **(A) Stem table** (Match-the-Column, data table, single truth table): put `<table class="data-table"><thead><tr>...</tr></thead><tbody><tr>...</tr></tbody></table>` inside `question` and KEEP the exact printed option text in `options`.
  - **(B) Option-matrix table** (rows `(a)-(d)` / `(1)-(4)` comparing columns like A/B/C/D, True/False `T/F`, or fill-in-the-blanks): put the 4-row table with `<th>Option</th>` first (`<tr><td><b>(a)</b></td>...</tr>` ... `<tr><td><b>(d)</b></td>...</tr>`) at the **VERY END** of `question` (zero trailing text after `</table>`!), even when the question also has a stem table or an image/SVG (the renderer automatically keeps order: text → stem table → image/SVG → option-matrix table!). Set `options` to `["A", "B", "C", "D"]`.
  - **(C) Per-option table** (each option `(a)-(d)` has its own mini table, e.g., semiconductor truth tables): put clean HTML `<table>...</table>` directly inside each slot of `options` (no crop needed for pure-text tables).
- **Visually verify every image & convert graphs/diagrams to inline SVG**:
  - Open cropped files in `images/` before attaching them so stray banners (e.g., `PROGRESS CHECK`, watermarks) are removed and shifted images (attached to the wrong Q# or stacked under one option) are moved to the exact right question/option.
  - **Convert clean graphs, plots, flowcharts, stylized age pyramids, circuits, and simple line diagrams to crisp inline `data:image/svg+xml;base64,...` SVGs** (white background, crisp axes/arrows/labels, exact curves matching the PDF) instead of keeping grainy/yellow scanned JPEG crops.
  - Keep **complex photographs, biological specimens, or dense real-data charts** (e.g., multi-bar census age-sex pyramids) as clean cropped raster images so no fine data is lost.
- **Answer Key**:
  - Cross-check every question's answer key entry (`ak`) against the PDF's Answer Key page (and its cropped image if present).
  - When calling `draft_to_quizzy_json()`, pass `ak_map` values as **integers** (`0`=A, `1`=B, `2`=C, `3`=D) — never strings — so every question's `correct` field is populated.
- **Solutions / Explanations (when present in the PDF)**:
  - If the PDF contains printed **Hints / Explanations / Solutions** (after the Answer Key or in a separate Solutions PDF), extract each solution verbatim into that question's `explanation` field — keep clean LaTeX (`$...$`), `<br>` between steps, and HTML `<table>` / inline SVGs if the solution has one.
  - Never mix unrelated running headers/footers into `explanation`, and never fabricate solutions when the PDF doesn't include them (leave `explanation: ""` unless the user explicitly asks you to write solutions).

## 3. Build & Verify Standalone HTML + ZIP

Always emit **standard Quizzy JSON** as the single source of truth (compatible with both Quizzy and Custom Test via `quizzy_json_to_custom_test_data()` and the Telegram bot's `/build`).
- If the user asks for `"test"` / `"custom test"`, render Custom Test HTML (`write_custom_test_html()`); otherwise default to Quizzy HTML (`write_question_cafe_html()`).

Use `build_from_json_pipeline()` from `ai_v2/pipeline.py` (or `draft_to_quizzy_json()` + `write_question_cafe_html()` / `write_custom_test_html()` + `_build_zip()` when working from an existing MinerU bundle) to embed images and generate:
- `<slug>.json` (standard Quizzy JSON)
- `<slug>.html` (standalone single-file quiz/test with MathJax 3 CDN)
- `<slug>.zip` (bundle with JSON, HTML, and assets)

Before replying, run `_run_local_quality_checks()` (or equivalent) on the generated `.json` and `.html`:
- Confirm **total Q#s**, **0 missing/duplicate Q#s**, **AK populated (`correct in (0, 1, 2, 3)`)**, **4 valid options (or option images)** per question, **0 leftover `\_` blanks**, **solutions/explanations count**, **embedded SVG & raster counts**, **stem tables (Type A)**, **option-matrix tables (Type B)** with **`opt_table_last: OK`**, and **per-option tables (Type C)**.
- Remind the user to download and open the `.html` in a normal browser with internet access so MathJax 3 renders `$ ... $` LaTeX cleanly (offline/in-app previews block the CDN script and show raw `$ ... $`).

## 4. Present Compact Audit Summary Table

Finish by giving the user:
- Links/paths to the generated `.html`, `.json`, and `.zip`
- A compact summary table with:
  - Total questions extracted & missing Q#s
  - Topic count & topic names
  - Answer Key coverage & any missing/flagged Q#s
  - Solutions / Explanations coverage (`X / total` or `None in PDF`)
  - Blanks check (0 leftover `\_`) & multi-statement `<br>` formatting
  - **Stem tables (Type A)**, **Option-matrix tables (Type B)**, **Per-option tables (Type C)**, and **`Opt. Table Last`** status (`OK` / flagged Q#s)
  - Image questions (inline SVGs vs cropped raster images)
  - Key corrections made vs raw MinerU output
