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

## 2. Extract & Verify Questions Directly

Read **both** the MinerU `content_list` / Markdown **and** the PDF pages (visual check) to write clean, verified JSON:
- **Preserve exact text & LaTeX**: Use MinerU LaTeX for math/chemistry/physics formulas, fixing only clear OCR errors visible on the PDF pages.
- **Keep exact topic/section headings** and question numbering (`n`).
- **Handle all 3 HTML table patterns**:
  1. **Stem table** (e.g., Match List-I / List-II) -> put valid HTML `<table>` inside the question stem/body.
  2. **Option table / matrix** -> keep a single clean HTML `<table>` placed **last** in the stem (or formatted options matching the exact column layout) so options stay aligned.
  3. **Assertion–Reason / Statement-I & Statement-II** -> preserve exact labels and bold formatting.
- **Images & diagrams**:
  - Map cropped MinerU images from `images/` to the exact question (`image_url` / `images`).
  - For simple line diagrams, graphs, or circuits missing from MinerU crops, either keep the PDF crop or generate a clean inline `data:image/svg+xml` data URI.
- **Answer Key**:
  - Cross-check every question's answer key entry (`ak`) against the PDF's Answer Key page and flag any missing or mismatched numbers.

## 3. Build Standalone HTML + ZIP

Use `build_from_json_pipeline()` from `ai_v2/pipeline.py` (with `output_mode="quizzy"` or `output_mode="test"` as requested) to embed images and generate:
- `<slug>.json`
- `<slug>.html` (standalone single-file quiz/test)
- `<slug>.zip` (bundle with JSON, HTML, and assets)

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
