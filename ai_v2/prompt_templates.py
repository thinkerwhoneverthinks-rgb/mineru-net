"""Ready-to-upload AI chat prompt templates for MinerU-only (/mnet), partial resume, and /test."""

from __future__ import annotations

import json
from typing import Any


def build_ai_chat_prompt(
    chapter_title: str,
    output_mode: str = "quizzy",
    partial_info: dict[str, Any] | None = None,
    chunk_info: dict[str, Any] | None = None,
) -> str:
    """Generate a self-contained prompt embedded inside the exported JSON file
    (`instructions` field) so the user only uploads 2 files to AI chat:
    the original PDF (or chunk PDF) and the `.json` file."""
    is_test = (output_mode or "").lower() == "test"

    chunk_block = ""
    if chunk_info:
        ci = chunk_info.get("chunk_index", 1)
        ct = chunk_info.get("total_chunks", 1)
        pr = chunk_info.get("page_range", "?")
        tp = chunk_info.get("total_pages", "?")
        chunk_block = f"""
=== CHUNK {ci} OF {ct} (PDF pages {pr} of {tp}) ===
- This upload contains ONLY pages {pr} of the full PDF and the matching MinerU draft blocks in `mineru_content_list`.
- Extract EVERY question that appears on these pages (and any Answer Key table if printed on these pages).
- Do NOT invent or skip questions from other pages outside this chunk.
- Keep exact original printed question numbers so all chunks can be merged cleanly.
"""

    resume_block = ""
    if partial_info:
        done_p = partial_info.get("last_page_done", 0)
        tot_p = partial_info.get("total_pages", "?")
        rem = partial_info.get("remaining_pages") or []
        done_qs = partial_info.get("questions_done", 0)
        resume_block = f"""
=== RESUME FROM PARTIAL PROGRESS ===
This JSON already extracted {done_qs} question(s) in `qs` (and answer key in `ak`) up to PDF page {done_p} of {tot_p}.
Remaining page(s) to extract: {rem or 'check from page ' + str(done_p + 1) + ' onwards'}
1. KEEP all already-extracted questions from `qs` (fix any obvious errors if seen on the PDF).
2. Extract ALL remaining questions and the complete Answer Key from the remaining PDF page(s), using `mineru_content_list` to avoid re-OCR.
3. Merge everything into ONE complete final JSON covering 1..last_question with NO duplicates.
"""

    if is_test:
        schema_block = f"""=== REQUIRED OUTPUT FORMAT (CUSTOM TEST JSON) ===
Return a single valid JSON file (downloadable code block) matching this exact schema:
{{
  "id": "custom-test-slug",
  "name": "{chapter_title}",
  "displayName": "{chapter_title}",
  "description": "{chapter_title} · <N> Questions · <M> Marks · <D> Minutes",
  "duration": 180,
  "marking": {{"correct": 4, "incorrect": -1}},
  "syllabus": {{
    "enabled": true,
    "type": "text",
    "title": "{chapter_title} — Syllabus",
    "buttonLabel": "📄 Syllabus",
    "content": "📌 SECTION NAME (<count> Questions)\\n• Topic 1\\n• Topic 2"
  }},
  "sections": [
    {{
      "name": "Physics",
      "icon": "🔭",
      "marking": {{"correct": 4, "incorrect": -1}},
      "questions": [
        {{
          "id": "q-1",
          "question_number": 1,
          "type": "mcq",
          "question": "Exact printed question text (with HTML <table> if needed)",
          "options": ["Option A", "Option B", "Option C", "Option D"],
          "correct": 0,
          "marking": {{"correct": 4, "incorrect": -1}},
          "sub_category": "Exact printed topic heading",
          "source": "{chapter_title}",
          "image_url": null,
          "explanation": ""
        }}
      ]
    }}
  ]
}}
- Group questions into logical sections (e.g. Physics, Chemistry, Biology — or a single section if it's a single-subject test).
- `correct` is 0-based: (a)/(1) → 0, (b)/(2) → 1, (c)/(3) → 2, (d)/(4) → 3.
"""
    else:
        schema_block = f"""=== REQUIRED OUTPUT FORMAT (QUIZZY CHAPTER JSON) ===
Return a single valid JSON file (downloadable code block) matching this exact schema:
{{
  "id": "chapter-slug",
  "name": "{chapter_title}",
  "displayName": "{chapter_title}",
  "description": "{chapter_title} · <N> Questions",
  "chapters": [
    {{
      "id": "chapter-slug",
      "name": "{chapter_title}",
      "topics": [
        {{
          "topic": "Exact printed topic heading",
          "questions": [
            {{
              "id": "q-1",
              "originalNumber": 1,
              "originalOrder": 1,
              "type": "mcq",
              "chapter": "{chapter_title}",
              "category": "{chapter_title}",
              "topic": "Exact printed topic heading",
              "subtopic": "Exact printed topic heading",
              "sub_category": "Exact printed topic heading",
              "exam_name": null,
              "question": "Exact printed question text",
              "image_url": null,
              "images": null,
              "options": ["Option A", "Option B", "Option C", "Option D"],
              "correct": 0,
              "answer": null,
              "explanation": ""
            }}
          ]
        }}
      ]
    }}
  ]
}}
- `correct` is 0-based: (a)/(1) → 0, (b)/(2) → 1, (c)/(3) → 2, (d)/(4) → 3.
"""

    return f"""You are converting a NEET/JEE PDF + MinerU draft file into a PERFECT, 100% verified Quizzy JSON for:
Title: {chapter_title}
Mode: {"Custom Test (/test)" if is_test else "Quizzy Chapter"}
{chunk_block}{resume_block}
=== HOW TO USE THE ATTACHED FILES (2 FILES ONLY) ===
- You have the original PDF (or chunk PDF) AND this single `.json` file (which contains these `instructions` plus the MinerU draft in `mineru_content_list`, or partial progress in `qs`/`ak` alongside `mineru_content_list`).
- Use `mineru_content_list` as the primary text source so you do NOT have to re-OCR from scratch — just re-check every single word, equation, table, diagram, option, and Answer Key visually against the attached PDF pages and fix anything MinerU got wrong!
- Skip running headers/footers, watermarks, page numbers, and trailing Hints/Solutions after the Answer Key (only read Answer Key for `correct`).

=== STRICT EXTRACTION RULES ===
1. NO MISSING QUESTIONS: Include every numbered main-exercise question in order (1..last).
2. TOPICS: Preserve exact printed subtopic/topic headings (never use running page headers as topics).
3. HTML TABLES (CRITICAL — check BOTH MinerU `[TABLE]` blocks AND the PDF visually):
   - (A) Stem table (Match-the-Column, data table, single truth table): put `<table><thead><tr>...</tr></thead><tbody><tr>...</tr></tbody></table>` inside `question` and KEEP the real printed option text in `options`.
   - (B) Option-matrix table (rows (a)-(d)/(1)-(4) comparing columns like A/B/C/D, True/False T/F, or fill-in-the-blanks): put the 4-row table with `<th>Option</th>` first at the **VERY END** of `question` (so any question image/SVG renders BEFORE the option table!) and set `options` to `["A","B","C","D"]`.
   - (C) Per-option table (each option (a)-(d) is its own mini truth table/matrix): put clean HTML `<table>...</table>` directly inside each slot of `options`.
4. EQUATIONS: Use clean inline LaTeX `$...$` (e.g. `$v = u + at$`, `$\\mathrm{{CH_3COOH}}$`).
5. VISUALS / DIAGRAMS / GRAPHS:
   - Do NOT invent fake URLs.
   - For simple 2D physics/math graphs, circuits, or geometric diagrams, you may embed a clean inline SVG data URI (`data:image/svg+xml;base64,...`) in `image_url` / `images` / `optionImages`, OR leave `image_url: null` and list the PDF page + exact figure description in the summary table so the bot/user knows.
   - For real illustrations/complex diagrams, if a MinerU `img_path` is referenced in the attached MinerU JSON, keep it as `"images/<filename>"` so our bot can pair it automatically if zipped/uploaded.
6. OPTIONS: EXACTLY 4 options in the exact printed (a)-(d) / (1)-(4) order. Never swap option (c) into (a).
7. ANSWER KEY: Map every question's answer key from the main-exercise Answer Key table (`a/1→0, b/2→1, c/3→2, d/4→3`).

{schema_block}
=== FINAL RESPONSE FORMAT ===
1. Output the COMPLETE valid JSON in a single ```json ... ``` block (or as a downloadable `.json` file).
2. Below the JSON, print a compact Summary Table confirming:
   - Total Questions (and any missing Q#)
   - Total Topics / Sections
   - Missing Answer Keys
   - Table Qs (Stem & Option-matrix) & Option-table-last confirmation
   - Options Match (OK / issues)
   - Images/SVGs needed or attached (Q# list)
   - Corrections made vs MinerU (list Q# + what was fixed: OCR typos, LaTeX, tables, options, topics, answer key, or "None")

Once you give me the JSON, I will upload it straight back to my Telegram bot using `/build` (or just send the `.json` file) to get my final standalone HTML + ZIP!
"""


def build_partial_progress_payload(
    chapter_title: str,
    ordered_qs: list[dict[str, Any]],
    ak_map: dict[int, int],
    last_page_done: int,
    total_pages: int,
    remaining_pages: list[int],
    output_mode: str = "quizzy",
    error_reason: str = "",
    instructions: str | None = None,
    mineru_content_list: Any = None,
    mineru_markdown: str | None = None,
) -> dict[str, Any]:
    """Serializable checkpoint payload sent to the user whenever extraction stops early."""
    payload: dict[str, Any] = {}
    if instructions:
        payload["instructions"] = instructions
    payload.update(
        {
            "format": "minerunet_partial_v1",
            "output_mode": output_mode,
            "chapter": chapter_title,
            "last_page_done": last_page_done,
            "total_pages": total_pages,
            "remaining_pages": remaining_pages,
            "questions_done": len(ordered_qs),
            "error_reason": str(error_reason)[:500],
            "ak": {str(k): int(v) for k, v in sorted(ak_map.items())},
            "qs": ordered_qs,
        }
    )
    if mineru_content_list is not None:
        payload["mineru_content_list"] = mineru_content_list
    elif mineru_markdown:
        payload["mineru_markdown"] = mineru_markdown
    return payload
