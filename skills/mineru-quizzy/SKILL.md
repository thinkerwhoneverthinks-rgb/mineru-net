---
name: mineru-quizzy
description: Extract NEET/JEE MCQ PDFs into verified standalone Quizzy or Custom Test HTML + ZIP bundles using MinerU OCR results and this repository's build pipeline. Use when a user uploads a PDF (with or without a MinerU bundle zip/json) and asks to extract questions, build a quiz/test HTML, or audit OCR output.
---

# MinerU -> Quizzy / Custom Test Skill

Use this workflow whenever a user wants to extract a NEET/JEE MCQ PDF into a standalone HTML + ZIP quiz bundle using this repository.

## 1. Choose Input Mode

### Option A — No API Key Needed (Recommended for Public Users)
Ask the user to upload **two files**:
1. The original question PDF (e.g., `chapter.pdf`)
2. The MinerU output bundle (`*_mineru_bundle.zip` or `*_mineru.json` with images)

### Option B — Live MinerU OCR (Requires `MINERU_API_KEY`)
If the user only uploaded the PDF and wants you to run MinerU OCR:
- **Never** ask the user to paste their API key into chat.
- Check if `MINERU_API_KEY` is already available in the environment.
- If missing, emit a secure HTTP secret credential card for host `mineru.net` with env var `MINERU_API_KEY`, then wait for the user to save it.
- Once configured, run `parse_mineru.py` on the PDF to produce `content_list.json`, `*.md`, and `images/`.

## 2. Extract, Write & Visually Check Against the PDF Together

**Always open and visually inspect the original PDF pages** (e.g., via `view_file` on the PDF) alongside MinerU's `content_list.json`, `.md`, and cropped `images/` **while writing the JSON** — never trust raw OCR blindly or guess missing words/options:
- **Fix OCR omissions & mistakes from the PDF verbatim**: Whenever MinerU drops an option, clips a line, duplicates a phrase, or misreads a formula/symbol, read the exact printed text directly from the PDF page and fix it before building.
- **Normalize question numbering & recover missed Qs**: Catch merged headings/dots without spaces (e.g., `103.Maximum` -> `103. Maximum`) so zero questions are skipped.
- **Preserve exact text & LaTeX**: Use MinerU LaTeX for math/chemistry/physics formulas, fixing only clear OCR errors visible on the PDF pages. Strip running headers/footers and stray `(Page ...)` / `(NCERT, Page ...)` notes.
- **Keep exact topic/section headings** and question numbering (`n`).
- **Handle all 3 HTML table patterns**:
  1. **Stem table** (e.g., Match List-I / List-II) -> put valid HTML `<table>` inside the question stem/body.
  2. **Option table / matrix** -> keep a single clean HTML `<table>` placed **last** in the stem (or formatted options matching the exact column layout) so options stay aligned.
  3. **Assertion–Reason / Statement-I & Statement-II** -> preserve exact labels and bold formatting.
- **Visually verify every image & convert graphs/diagrams to inline SVG**:
  - Open cropped files in `images/` before attaching them so stray banners (e.g., `PROGRESS CHECK`, watermarks) are removed and shifted images (attached to the wrong Q# or stacked under one option) are moved to the exact right question/option.
  - **Convert clean graphs, plots, flowcharts, stylized age pyramids, circuits, and simple line diagrams to crisp inline `data:image/svg+xml;base64,...` SVGs** (white background, crisp axes/arrows/labels, exact curves matching the PDF) instead of keeping grainy/yellow scanned JPEG crops.
  - Keep **complex photographs, biological specimens, or dense real-data charts** (e.g., multi-bar census age-sex pyramids) as clean cropped raster images so no fine data is lost.
- **Answer Key**:
  - Cross-check every question's answer key entry (`ak`) against the PDF's Answer Key page (and its cropped image if present).
  - When calling `draft_to_quizzy_json()`, pass `ak_map` values as **integers** (`0`=A, `1`=B, `2`=C, `3`=D) — never strings — so every question's `correct` field is populated.

## 3. Build & Verify Standalone HTML + ZIP

Use `build_from_json_pipeline()` from `ai_v2/pipeline.py` (or `draft_to_quizzy_json()` + `write_question_cafe_html()` / `write_custom_test_html()` + `_build_zip()` when working from an existing MinerU bundle) to embed images and generate:
- `<slug>.json`
- `<slug>.html` (standalone single-file quiz/test with MathJax 3 CDN)
- `<slug>.zip` (bundle with JSON, HTML, and assets)

Before replying, run a quick verification check on the generated `.json` and `.html`:
- Confirm **total Q#s**, **0 missing/duplicate Q#s**, **AK populated (`correct in (0, 1, 2, 3)`)**, **4 valid options (or option images)** per question, **embedded `data:image/` count**, and **table Q#s**.
- Remind the user to download and open the `.html` in a normal browser with internet access so MathJax 3 renders `$ ... $` LaTeX cleanly (offline/in-app previews block the CDN script and show raw `$ ... $`).

## 4. Present Compact Audit Summary Table

Finish by giving the user:
- Links/paths to the generated `.html`, `.json`, and `.zip`
- A compact summary table with:
  - Total questions extracted & missing Q#s
  - Topic count & topic names
  - Answer Key coverage & any missing/flagged Q#s
  - Table questions (stem tables & option matrices)
  - Image questions (cropped images vs inline SVGs)
  - Key corrections made vs raw MinerU output
