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


def build_v3_check_prompt(
    chapter_title: str,
    output_mode: str = "quizzy",
    chunk_info: dict[str, Any] | None = None,
    topic_count: int = 0,
    topics: list[str] | None = None,
) -> str:
    """Prompt for v3 (Gemini Check): Gemini inspects the attached PDF + draft JSON
    and outputs ONLY compact patch JSON boxes (<= 3,000 chars per box), never rewriting
    the full JSON."""
    is_test = (output_mode or "").lower() == "test"
    chunk_line = ""
    chunk_num = 1
    if chunk_info:
        chunk_num = int(chunk_info.get("chunk_index", 1))
        ct = chunk_info.get("total_chunks", 1)
        pr = chunk_info.get("page_range", "?")
        tp = chunk_info.get("total_pages", "?")
        chunk_line = f"""
=== CHUNK {chunk_num} OF {ct} (PDF pages {pr} of {tp}) ===
- Check ONLY the questions printed on pages {pr} (plus any Answer Key on these pages).
- Verify whether any question on pages {pr} is MISSING from `qs` — if so, emit `add_missing`.
"""
    topics_preview = ", ".join(topics or []) or "(none detected yet)"

    return f"""You are a STRICT, THOROUGH proofreader auditing a draft NEET/JEE Quizzy JSON against the attached PDF.
Title: {chapter_title}
Mode: {"Custom Test (/test)" if is_test else "Quizzy Chapter"}
Draft topics detected ({topic_count}): {topics_preview}
{chunk_line}
=== ANALYZE VERY CAREFULLY (DO NOT RUSH OR SKIM) ===
1. Compare EVERY single question in `qs` word-by-word, symbol-by-symbol, and number-by-number against the actual PDF page.
2. Do NOT rewrite the full JSON or repeat questions that are already correct!
3. Output ONLY the mistakes/fixes as compact patch objects inside copyable JSON boxes.
4. Check ALL of the following on every single question:
   - **Stem text & LaTeX**: missing/extra/wrong words, OCR typos, broken `$...$` equations, wrong signs/powers/subscripts/units.
   - **Options (0..3)**: exact printed (a)-(d) / (1)-(4) order, never swapped, no merged/truncated options, no missing words.
   - **Topics & Topic Count (CRITICAL)**: verify the EXACT printed topic/subtopic headings in the PDF AND verify the total number of topics (`topic_count`). Fix wrong/header-noise topics with `rename_topic` or `set_topic`.
   - **HTML Tables (check ALL 3 patterns visually)**:
     - (A) `stem_table`: Match-the-Column / data table inside `question` (real options kept).
     - (B) `option_matrix`: 4 options in table form — 4-row table with `<th>Option</th>` first at the **VERY END** of `question` (after any image/SVG) and `options: ["A","B","C","D"]`.
     - (C) `per_option_table`: each of the 4 options is its own mini HTML `<table>`.
   - **Images & Diagrams**:
     - Verify every image (`image_url`/`images`) is attached to the RIGHT question number and no required diagram is missing.
     - Move misplaced images (`action: "move"`), attach missing MinerU image paths (`action: "attach"`), or remove junk/watermarks (`action: "remove"`).
     - Complex illustrations / biology figures → keep MinerU's cropped image (`action: "keep_image"`).
     - Simple 2D graphs / circuits / geometry → convert to clean inline SVG (`action: "to_svg"`). **If the SVG is too long to fit inside a 3,000-character box**, split it cleanly across 2+ parts using `action: "to_svg_part"`!
   - **Answer Key**: verify every question's `correct` (0-based: a/1→0, b/2→1, c/3→2, d/4→3) against the Answer Key table.
   - **Missing / Extra Qs**: add completely missing questions with `add_missing`; remove duplicate/header junk with `delete_question`.

=== DUPLICATE WORD SAFETY RULE ===
When using `"op": "replace"`, ALWAYS include **2–4 surrounding words** in `"find"` so it uniquely matches the exact spot.
If the exact phrase still appears more than once in the same field, add `"occurrence": 1` (or `2`, `3`, etc.).

=== STRICT MOBILE COPY BOX FORMAT (MAX 3,000 CHARS PER BOX) ===
- Output your patches in **one or more fenced ```json ... ``` code blocks**.
- **EVERY single code block MUST be <= 3,000 characters** (so it copies cleanly on a phone).
- You may output as many boxes as needed (`box: 1, 2, 3, ...`) — never truncate or drop a fix to fit one box!
- Exact format for each box:
```json
{{"chunk":{chunk_num},"box":1,"patches":[
  {{"q":12,"op":"replace","field":"question","find":"uniform velocitv of","replace":"uniform velocity of"}},
  {{"q":12,"op":"replace","field":"option","idx":2,"find":"$2m$","replace":"$2\\\\,\\\\mathrm{{m}}$","occurrence":1}},
  {{"q":15,"op":"set_option","idx":0,"value":"Both (A) and (B)"}},
  {{"q":18,"op":"set_question","value":"...full stem only if badly broken..."}},
  {{"q":19,"op":"set_topic","value":"Exact Printed Heading"}},
  {{"op":"rename_topic","old":"Wrong Header","new":"Exact Printed Heading"}},
  {{"q":22,"op":"set_correct","value":1}},
  {{"q":25,"op":"set_table","table_type":"option_matrix","html":"<table><thead><tr><th>Option</th>...</tr></thead><tbody>...</tbody></table>","options":["A","B","C","D"]}},
  {{"q":28,"op":"set_table","table_type":"stem_table","html":"<table>...</table>"}},
  {{"q":29,"op":"set_table","table_type":"per_option_table","options":["<table>...</table>","<table>...</table>","<table>...</table>","<table>...</table>"]}},
  {{"q":30,"op":"image","action":"move","from_q":31,"image":"images/abc.png"}},
  {{"q":32,"op":"image","action":"attach","image":"images/xyz.png","target":"question"}},
  {{"q":33,"op":"image","action":"remove","image":"images/junk.png"}},
  {{"q":34,"op":"image","action":"to_svg","svg":"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 200 120'>...</svg>"}},
  {{"q":35,"op":"image","action":"to_svg_part","part":1,"total_parts":2,"target":"question","svg_chunk":"<svg ...first half..."}},
  {{"q":35,"op":"image","action":"to_svg_part","part":2,"total_parts":2,"target":"question","svg_chunk":"...second half...</svg>"}},
  {{"q":45,"op":"add_missing","data":{{"n":45,"t":"Topic","q":"Stem","o":["A","B","C","D"],"a":0}}}},
  {{"q":99,"op":"delete_question"}}
]}}
```
*(If a question has NO mistakes, emit NO patch for it. If the entire chunk has zero mistakes, return `{{"chunk":{chunk_num},"box":1,"patches":[]}}`.)*

=== SHORT SUMMARY TABLE AFTER ALL BOXES ===
Below the last box, print a compact Summary Table confirming:
- Questions checked & any missing/deleted Q#
- Topic count verified (`<N>` topics) & exact topic names / renames made
- Total patches & boxes (`<P>` fixes across `<B>` boxes)
- Tables / Option-matrices checked (Q# list)
- Images checked / moved / converted to SVG (including any 2-part SVGs)
- Answer key checked / missing
"""

