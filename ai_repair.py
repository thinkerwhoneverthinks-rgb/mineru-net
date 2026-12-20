"""Audit QUIZZY conversion output and apply low-token Vision AI repairs.

Workflow:
1. Inspects converted QUIZZY JSON + MinerU *_content_list.json + converter warnings
   for real OCR defects:
   - Missing question numbers (gaps in sequence, missing Q.1)
   - Incomplete / fill_blank / bad options (<4, blank slots, leaked markers/captions)
   - Messy or malformed HTML <table> / un-tabled Column-I/List-I match blocks
   - Text artifacts (escaped blanks `\\_`, leaked headers/footers, truncated/merged stems)
   - Missing answer key entries
   - Tail / end-of-exercise boundary checks (last 2 questions + space above ANSWER KEY)
2. Crops ONLY tight 180-DPI PNG strips of flagged regions from the source PDF into
   `<output_dir>/_audit/` (plus composite `audit_sheet_*.png`).
3. If an LLM API key is available (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or
   `ANTHROPIC_API_KEY`) and `--apply` is used, sends ONLY those small cropped PNGs
   in compact batches to the Vision LLM, validates the returned JSON patch, saves
   `<output_dir>/<slug>.repairs.json`, re-runs `convert_to_quizzy.py`, regenerates
   the standalone HTML, and prints exact before/after & token usage stats.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont

from convert_to_quizzy import (
    DEFAULT_RULES,
    Q_START_RE,
    clean_heading,
    convert_mineru_dir,
    deep_merge_rules,
    slugify,
)
from pdf_reconciler import discover_source_pdf
from render_quizzy_html import write_question_cafe_html


SCRIPT_DIR = Path(__file__).resolve().parent

WATERMARK_LEAK_RE = re.compile(
    r"(?:"
    r"\b(?:Biology|Physics|Chemistry)\s*\|"
    r"|\bmtG\b"
    r"|\bNEET\s+Plus\b"
    r"|\bTeam\s+Kohinoor\b"
    r"|\bCheck\s+your\s+score\b"
    r"|\bANSWER\s+KEY\b"
    r"|\bExam\s+Archive\b"
    r"|\bMaster\s+NCERT\b"
    r"|\bNCERT\s+at\s+your\s+Fingertips\b"
    r")",
    re.IGNORECASE,
)
PAGE_REF_LEAK_RE = re.compile(r"\(Pages?\s*[\d,\s\-–]+\)\s*\.?\s*$", re.IGNORECASE)
EMBEDDED_OPT_IN_STEM_RE = re.compile(
    r"(?:^|\n)\s*(?:\([a-dA-D]\)|\([1-4]\)|[A-D]\))\s+\S+", re.MULTILINE
)
OPTION_IN_TABLE_RE = re.compile(r"\([a-d1-4]\)\s*\S+", re.IGNORECASE)
ESCAPED_UNDERSCORE_RE = re.compile(r"\\_")
CAPTION_LEAK_RE = re.compile(
    r"^(?:Fig\.?\s*\d|Diagram\s+(?:showing|of)\b|Picture\s+of\b)", re.IGNORECASE
)
OPT_PREFIX_STRIP_RE = re.compile(
    r"^(?:\([a-dA-D1-4]\)|[a-dA-D1-4][\).])\s+"
)
FRAGMENTED_CELL_RE = re.compile(r"(?:\b[A-Za-z]{1,3}\s+){3,}[A-Za-z]{1,3}\b")
MATCH_HEADER_RE = re.compile(
    r"\b(?:Column\s*[-\s]?I|List\s*[-\s]?I)\b.*\b(?:Column\s*[-\s]?II|List\s*[-\s]?II)\b",
    re.IGNORECASE | re.DOTALL,
)
LETTER_ANSWER_MAP = {"a": 0, "b": 1, "c": 2, "d": 3, "1": 0, "2": 1, "3": 2, "4": 3}


def load_dotenv(env_path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from .env into os.environ if not already set."""
    target = env_path or (SCRIPT_DIR / ".env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ and val:
            os.environ[key] = val


def detect_ai_provider(preferred: str = "auto") -> tuple[str | None, str | None]:
    """Return (provider, api_key) without printing secret values."""
    load_dotenv()
    pref = (preferred or "auto").strip().lower()

    candidates: list[tuple[str, list[str]]] = [
        ("gemini", ["GEMINI_API_KEY", "GOOGLE_API_KEY"]),
        ("openai", ["OPENAI_API_KEY", "AI_API_KEY"]),
        ("anthropic", ["ANTHROPIC_API_KEY"]),
    ]
    if pref != "auto":
        candidates = [c for c in candidates if c[0] == pref]

    for prov, env_names in candidates:
        for env_name in env_names:
            val = (os.environ.get(env_name) or "").strip()
            if val:
                return prov, val
    return None, None


def _inspect_html_table(html_text: str) -> list[str]:
    """Return list of structural defect codes for any <table> inside html_text."""
    reasons: list[str] = []
    open_t = len(re.findall(r"<table\b", html_text, re.IGNORECASE))
    close_t = len(re.findall(r"</table\s*>", html_text, re.IGNORECASE))
    if open_t != close_t:
        reasons.append("unclosed_table_tag")

    for tbl in re.findall(r"<table\b[^>]*>.*?</table>", html_text, re.IGNORECASE | re.DOTALL):
        rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", tbl, re.IGNORECASE | re.DOTALL)
        if len(rows) < 2:
            reasons.append("table_fewer_than_2_rows")
            continue

        col_counts: list[int] = []
        has_span = bool(re.search(r"(?:colspan|rowspan)\s*=", tbl, re.IGNORECASE))
        has_embedded_opts = False
        has_huge_cell = False
        has_fragmented = False
        for row in rows:
            cells = re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", row, re.IGNORECASE | re.DOTALL)
            if not has_span:
                col_counts.append(len(cells))
            for cell in cells:
                plain = re.sub(r"<[^>]+>", " ", cell)
                plain = re.sub(r"\s+", " ", plain).strip()
                if len(plain) > 320:
                    has_huge_cell = True
                if re.search(r"^\s*\([a-d1-4]\)\s+", plain, re.IGNORECASE):
                    has_embedded_opts = True
                if FRAGMENTED_CELL_RE.search(plain) and len(plain) <= 35:
                    has_fragmented = True

        if col_counts and (min(col_counts) < 2 or len(set(col_counts)) > 1):
            reasons.append("table_uneven_columns")
        if has_embedded_opts:
            reasons.append("table_swallowed_options")
        if has_huge_cell:
            reasons.append("table_merged_huge_cell")
        if has_fragmented:
            reasons.append("table_fragmented_word_wrap")

    return sorted(set(reasons))


def _collect_all_questions(quizzy_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten exercises/topics into ordered question records with metadata."""
    records: list[dict[str, Any]] = []
    for ex in quizzy_json.get("chapters") or []:
        ex_name = ex.get("name") or "Exercise"
        ex_id = ex.get("id") or slugify(ex_name)
        ex_qs: list[dict[str, Any]] = []
        for topic_entry in ex.get("topics") or []:
            for q in topic_entry.get("questions") or []:
                ex_qs.append(q)
        ex_qs.sort(key=lambda item: int(item.get("originalNumber") or 0))
        for q in ex_qs:
            records.append(
                {
                    "exercise": ex_name,
                    "exercise_id": ex_id,
                    "q_num": int(q.get("originalNumber") or 0),
                    "record": q,
                }
            )
    return records


def audit_quizzy_json(
    quizzy_json: dict[str, Any],
    converter_warnings: list[str] | None = None,
    include_tail_always: bool = False,
) -> dict[str, Any]:
    """Audit converted QUIZZY JSON and return structured defect report."""
    converter_warnings = converter_warnings or []
    missing_ak_by_ex: dict[str, set[int]] = {}
    for w in converter_warnings:
        m = re.match(r"^\[([^\]]+)\]\s+Q\.(\d+):\s+Missing answer key", w)
        if m:
            missing_ak_by_ex.setdefault(m.group(1), set()).add(int(m.group(2)))

    issues: list[dict[str, Any]] = []
    issues_by_q: dict[tuple[str, int], dict[str, Any]] = {}
    tail_inspect: list[dict[str, Any]] = []

    def add_issue(
        ex_name: str,
        q_num: int,
        issue_type: str,
        detail: str,
        severity: str = "error",
        q_obj: dict[str, Any] | None = None,
    ) -> None:
        key = (ex_name, q_num)
        if key not in issues_by_q:
            entry: dict[str, Any] = {
                "exercise": ex_name,
                "q_num": q_num,
                "severity": severity,
                "issue_types": [],
                "details": [],
                "topic": (q_obj or {}).get("topic"),
                "current_snippet": None,
            }
            if q_obj is not None:
                entry["current_snippet"] = {
                    "type": q_obj.get("type"),
                    "topic": q_obj.get("topic"),
                    "exam_name": q_obj.get("exam_name"),
                    "question": (q_obj.get("question") or "")[:900],
                    "options": q_obj.get("options") or [],
                    "correct": q_obj.get("correct"),
                    "has_stem_image": bool(q_obj.get("image_url") or q_obj.get("images")),
                    "has_option_images": bool(q_obj.get("optionImages")),
                }
            issues_by_q[key] = entry
            issues.append(entry)

        entry = issues_by_q[key]
        if severity == "error":
            entry["severity"] = "error"
        if issue_type not in entry["issue_types"]:
            entry["issue_types"].append(issue_type)
        if detail not in entry["details"]:
            entry["details"].append(detail)

    total_qs = 0
    for ex in quizzy_json.get("chapters") or []:
        ex_name = ex.get("name") or "Exercise"
        ex_qs: list[dict[str, Any]] = []
        for t in ex.get("topics") or []:
            ex_qs.extend(t.get("questions") or [])
        if not ex_qs:
            continue

        ex_qs.sort(key=lambda item: int(item.get("originalNumber") or 0))
        total_qs += len(ex_qs)
        present_nums = [int(q.get("originalNumber") or 0) for q in ex_qs]
        present_set = set(present_nums)
        min_q = min(present_nums)
        max_q = max(present_nums)

        # 1. Missing questions (including Q.1..min_q-1 if chapter starts > 1)
        expected_start = 1 if min_q <= 10 else min_q
        for missing_n in range(expected_start, max_q + 1):
            if missing_n not in present_set:
                add_issue(
                    ex_name,
                    missing_n,
                    "missing_question",
                    f"Q.{missing_n} missing between {expected_start} and {max_q}",
                    severity="error",
                    q_obj=None,
                )

        # Duplicate numbers
        seen_dups: set[int] = set()
        for n in present_nums:
            if present_nums.count(n) > 1 and n not in seen_dups:
                seen_dups.add(n)
                add_issue(
                    ex_name,
                    n,
                    "duplicate_question",
                    f"Q.{n} appears multiple times",
                    severity="error",
                )

        # 2. Per-question content checks
        ak_missing = missing_ak_by_ex.get(ex_name, set())
        last_two = set(present_nums[-2:])
        for q in ex_qs:
            qn = int(q.get("originalNumber") or 0)
            q_text = str(q.get("question") or "")
            q_opts = q.get("options") or []
            q_o_imgs = q.get("optionImages") or []
            q_exp = str(q.get("explanation") or "")
            q_type = q.get("type") or "mcq"

            # Answer key match
            if qn in ak_missing or q.get("correct") not in (0, 1, 2, 3):
                add_issue(
                    ex_name,
                    qn,
                    "missing_answer_key",
                    "Answer key missing or unmapped",
                    severity="warning",
                    q_obj=q,
                )

            # Options checks
            if q_type == "fill_blank":
                add_issue(
                    ex_name,
                    qn,
                    "bad_options",
                    "Classified as fill_blank (missing 4 options)",
                    severity="error",
                    q_obj=q,
                )
            else:
                if q_o_imgs:
                    bad_slots = [
                        i + 1
                        for i in range(4)
                        if (i >= len(q_o_imgs) or not q_o_imgs[i])
                        and not (i < len(q_opts) and str(q_opts[i]).strip())
                    ]
                    if bad_slots:
                        add_issue(
                            ex_name,
                            qn,
                            "bad_options",
                            f"Missing optionImages at slot(s) {bad_slots}",
                            severity="error",
                            q_obj=q,
                        )
                elif len(q_opts) != 4:
                    add_issue(
                        ex_name,
                        qn,
                        "bad_options",
                        f"Has {len(q_opts)} option(s) instead of 4",
                        severity="error",
                        q_obj=q,
                    )
                else:
                    blank_slots = [i + 1 for i, opt in enumerate(q_opts) if not str(opt).strip()]
                    if blank_slots:
                        add_issue(
                            ex_name,
                            qn,
                            "bad_options",
                            f"Blank option text at slot(s) {blank_slots}",
                            severity="error",
                            q_obj=q,
                        )
                    for idx_o, opt in enumerate(q_opts, start=1):
                        s_opt = str(opt).strip()
                        if CAPTION_LEAK_RE.search(s_opt) or WATERMARK_LEAK_RE.search(s_opt):
                            add_issue(
                                ex_name,
                                qn,
                                "text_artifact",
                                f"Option {idx_o} contains leaked caption/watermark",
                                severity="warning",
                                q_obj=q,
                            )

            # Embedded option markers left in stem (when NOT multi-statement matching like I/II or table)
            if EMBEDDED_OPT_IN_STEM_RE.search(q_text) and q_type == "fill_blank":
                add_issue(
                    ex_name,
                    qn,
                    "bad_options",
                    "Option markers found inside stem while options missing",
                    severity="error",
                    q_obj=q,
                )

            # HTML table quality & un-tabled match lists
            if "<table" in q_text.lower() or "<tr" in q_text.lower():
                t_reasons = _inspect_html_table(q_text)
                if t_reasons:
                    add_issue(
                        ex_name,
                        qn,
                        "bad_table",
                        f"Malformed HTML table: {', '.join(t_reasons)}",
                        severity="error",
                        q_obj=q,
                    )
            elif MATCH_HEADER_RE.search(q_text):
                add_issue(
                    ex_name,
                    qn,
                    "messy_match_list",
                    "Column/List match block not formatted cleanly as <table>",
                    severity="warning",
                    q_obj=q,
                )

            # Escaped underscores & watermark leaks
            if ESCAPED_UNDERSCORE_RE.search(q_text) or any(
                ESCAPED_UNDERSCORE_RE.search(str(o)) for o in q_opts
            ) or ESCAPED_UNDERSCORE_RE.search(q_exp):
                add_issue(
                    ex_name,
                    qn,
                    "text_artifact",
                    r"Contains escaped blank `\_` instead of clean `______`",
                    severity="warning",
                    q_obj=q,
                )

            if WATERMARK_LEAK_RE.search(q_text) or PAGE_REF_LEAK_RE.search(q_text):
                add_issue(
                    ex_name,
                    qn,
                    "text_artifact",
                    "Stem contains leaked header/watermark/page reference",
                    severity="warning",
                    q_obj=q,
                )

            plain_stem = re.sub(r"<[^>]+>", " ", q_text).strip()
            if len(plain_stem) < 12 and not (q.get("image_url") or q.get("images")):
                add_issue(
                    ex_name,
                    qn,
                    "stem_truncated",
                    f"Very short stem ({len(plain_stem)} chars) without diagram",
                    severity="error",
                    q_obj=q,
                )
            elif len(plain_stem) > 1600 and "<table" not in q_text.lower():
                add_issue(
                    ex_name,
                    qn,
                    "stem_bloated",
                    f"Unusually long stem ({len(plain_stem)} chars; possible bleed/merged question)",
                    severity="warning",
                    q_obj=q,
                )

            # Tail boundary inspect metadata (always recorded for last 2 Qs)
            if qn in last_two:
                tail_suspicious = (
                    WATERMARK_LEAK_RE.search(q_text)
                    or any(WATERMARK_LEAK_RE.search(str(o)) for o in q_opts)
                    or (qn == max_q and len(plain_stem) > 1200 and "<table" not in q_text.lower())
                )
                tail_inspect.append(
                    {
                        "exercise": ex_name,
                        "q_num": qn,
                        "is_max_q": qn == max_q,
                        "suspicious": bool(tail_suspicious),
                    }
                )
                if include_tail_always or tail_suspicious:
                    add_issue(
                        ex_name,
                        qn,
                        "tail_boundary",
                        "Tail question / ANSWER KEY boundary verification",
                        severity="warning" if tail_suspicious else "info",
                        q_obj=q,
                    )

    issues.sort(key=lambda it: (it["exercise"], int(it["q_num"])))
    by_type: dict[str, int] = {}
    for it in issues:
        for t in it["issue_types"]:
            by_type[t] = by_type.get(t, 0) + 1

    known_topics: list[str] = []
    for ex in quizzy_json.get("chapters") or []:
        for t in ex.get("topics") or []:
            tname = t.get("topic")
            if tname and tname not in known_topics:
                known_topics.append(tname)

    return {
        "chapter": quizzy_json.get("name"),
        "slug": quizzy_json.get("id"),
        "total_questions": total_qs,
        "issue_count": len(issues),
        "issues_by_type": by_type,
        "known_topics": known_topics,
        "tail_inspect": tail_inspect,
        "issues": issues,
    }


def _extract_block_text(block: dict[str, Any]) -> str:
    btype = block.get("type")
    if btype == "text":
        return str(block.get("text") or "")
    if btype == "table":
        return str(block.get("table_body") or "")
    return ""


def _build_pdf_anchor_index(
    blocks: list[dict[str, Any]], rules: dict[str, Any]
) -> dict[str, Any]:
    """Map question numbers, image files, and ANSWER KEY blocks to (page_idx, bbox)."""
    q_anchors: dict[int, list[dict[str, Any]]] = {}
    ak_anchors: list[dict[str, Any]] = []
    images_by_page: dict[int, list[str]] = {}
    max_page = 0

    ak_re = re.compile(rules.get("answer_key_heading_regex", r"^answer\s+keys?\b"), re.IGNORECASE)
    ex_re = re.compile(rules.get("exercise_heading_regex", r"exercise"), re.IGNORECASE)

    in_ak_zone = False
    cur_q: int | None = None

    for idx, b in enumerate(blocks):
        page_idx = b.get("page_idx")
        bbox = b.get("bbox")
        if page_idx is not None:
            max_page = max(max_page, int(page_idx))

        if b.get("type") == "image" and b.get("img_path") and page_idx is not None:
            fname = Path(str(b["img_path"])).name
            images_by_page.setdefault(int(page_idx), []).append(fname)

        txt = _extract_block_text(b)
        if txt:
            for raw_line in txt.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                hd = clean_heading(line)
                if ak_re.match(hd):
                    in_ak_zone = True
                    cur_q = None
                    if page_idx is not None and bbox:
                        ak_anchors.append({"page_idx": int(page_idx), "bbox": list(bbox), "idx": idx})
                    continue
                if in_ak_zone and ex_re.match(hd):
                    in_ak_zone = False

                if in_ak_zone and page_idx is not None and bbox:
                    ak_anchors.append({"page_idx": int(page_idx), "bbox": list(bbox), "idx": idx})
                    continue

                m_q = Q_START_RE.match(line)
                if m_q and not in_ak_zone:
                    qn = int(m_q.group(1))
                    if 1 <= qn <= 400:
                        cur_q = qn

        if cur_q is not None and not in_ak_zone and page_idx is not None and bbox:
            q_anchors.setdefault(cur_q, []).append(
                {"page_idx": int(page_idx), "bbox": list(bbox), "idx": idx}
            )

    return {
        "q_anchors": q_anchors,
        "ak_anchors": ak_anchors,
        "images_by_page": images_by_page,
        "max_page": max_page,
    }


def _col_bounds_for_bbox(bbox: list[float]) -> tuple[float, float]:
    """Return 0..1000 horizontal bounds covering single column or full page width."""
    x0, _, x1, _ = bbox
    if x0 < 430 and x1 > 570:
        return 10.0, 990.0
    cx = (x0 + x1) / 2.0
    if cx < 500.0:
        return 10.0, 520.0
    return 480.0, 990.0


def _render_crop_strip(
    doc: fitz.Document,
    page_idx: int,
    norm_box: tuple[float, float, float, float],
    dpi: int = 180,
) -> Image.Image | None:
    if page_idx < 0 or page_idx >= len(doc):
        return None
    page = doc[page_idx]
    w = float(page.rect.width) or 1.0
    h = float(page.rect.height) or 1.0
    x0, y0, x1, y1 = norm_box
    x0 = max(0.0, min(995.0, x0))
    y0 = max(0.0, min(995.0, y0))
    x1 = max(x0 + 20.0, min(1000.0, x1))
    y1 = max(y0 + 20.0, min(1000.0, y1))
    clip = fitz.Rect(x0 / 1000.0 * w, y0 / 1000.0 * h, x1 / 1000.0 * w, y1 / 1000.0 * h)
    pix = page.get_pixmap(clip=clip, dpi=dpi)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def _vstack_images(strips: list[Image.Image], header_label: str) -> Image.Image:
    """Stack PNG strips vertically with a crisp dark banner header."""
    target_w = max(im.width for im in strips)
    banner_h = 30
    gap = 6
    total_h = banner_h + sum(im.height for im in strips) + gap * (len(strips) - 1) + 4
    canvas = Image.new("RGB", (target_w, total_h), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, target_w, banner_h], fill=(24, 34, 53))
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.text((10, 8), header_label, fill=(255, 255, 255), font=font)

    y_cur = banner_h
    for idx, im in enumerate(strips):
        canvas.paste(im, (0, y_cur))
        y_cur += im.height
        if idx + 1 < len(strips):
            draw.rectangle([0, y_cur, target_w, y_cur + gap], fill=(203, 213, 225))
            y_cur += gap
    return canvas


def _plan_crop_regions_for_issue(
    q_num: int,
    issue_types: list[str],
    anchors: dict[str, Any],
) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Compute minimal PDF (page_idx, (x0, y0, x1, y1)) clip regions for one issue."""
    q_anchors: dict[int, list[dict[str, Any]]] = anchors["q_anchors"]
    ak_anchors: list[dict[str, Any]] = anchors["ak_anchors"]
    regions: list[tuple[int, tuple[float, float, float, float]]] = []

    sorted_qs = sorted(q_anchors.keys())
    if not sorted_qs:
        return regions

    if q_num in q_anchors and "missing_question" not in issue_types:
        own = q_anchors[q_num]
        by_page: dict[int, list[list[float]]] = {}
        for item in own:
            by_page.setdefault(item["page_idx"], []).append(item["bbox"])

        # If first block of q_num sits at column top (y0 < 120) while previous Q ended
        # in the left column or earlier on same/prev page, also include prev Q's tail
        # in case MinerU merged the start of q_num onto the end of prev Q.
        prev_qs = [n for n in sorted_qs if n < q_num]
        prev_tail = q_anchors[prev_qs[-1]][-1] if prev_qs else None
        first_own = own[0]
        if (
            prev_tail is not None
            and first_own["bbox"][1] < 130.0
            and (
                prev_tail["page_idx"] == first_own["page_idx"]
                and _col_bounds_for_bbox(prev_tail["bbox"]) != _col_bounds_for_bbox(first_own["bbox"])
            )
        ):
            px0, px1 = _col_bounds_for_bbox(prev_tail["bbox"])
            regions.append(
                (
                    prev_tail["page_idx"],
                    (px0, max(15.0, prev_tail["bbox"][1] - 10.0), px1, 975.0),
                )
            )

        # Find next question start as an upper Y bound when on same page/col
        next_qs = [n for n in sorted_qs if n > q_num]
        next_start = q_anchors[next_qs[0]][0] if next_qs else None

        for p_idx in sorted(by_page.keys()):
            boxes = by_page[p_idx]
            x0 = min(b[0] for b in boxes)
            y0 = min(b[1] for b in boxes)
            x1 = max(b[2] for b in boxes)
            y1 = max(b[3] for b in boxes)
            cx0, cx1 = _col_bounds_for_bbox([x0, y0, x1, y1])
            top_y = max(15.0, y0 - 18.0)
            bot_y = min(975.0, y1 + 35.0)
            if "tail_boundary" in issue_types:
                # Include space below last question up toward Check your score / ANSWER KEY
                bot_y = min(975.0, max(bot_y, y1 + 180.0))
                if next_start and next_start["page_idx"] == p_idx and next_start["bbox"][1] > y1:
                    nx0, _, nx1, _ = next_start["bbox"]
                    ncx = (nx0 + nx1) / 2.0
                    if cx0 <= ncx <= cx1:
                        bot_y = min(bot_y, next_start["bbox"][1] + 20.0)
            regions.append((p_idx, (cx0, top_y, cx1, bot_y)))

        # If tail_boundary and next page has ANSWER KEY top spillover, include top slice of next page
        if "tail_boundary" in issue_types and sorted_qs and q_num == sorted_qs[-1]:
            last_p = max(by_page.keys())
            if last_p + 1 <= anchors["max_page"]:
                ak_on_next = [a for a in ak_anchors if a["page_idx"] == last_p + 1]
                if ak_on_next:
                    first_ak_y = min(a["bbox"][1] for a in ak_on_next)
                    if first_ak_y > 60.0:
                        regions.append((last_p + 1, (10.0, 20.0, 520.0, min(550.0, first_ak_y + 25.0))))
    else:
        # Missing question: locate gap between prev_q and next_q
        prev_qs = [n for n in sorted_qs if n < q_num]
        next_qs = [n for n in sorted_qs if n > q_num]
        prev_block = q_anchors[prev_qs[-1]][-1] if prev_qs else None
        next_block = q_anchors[next_qs[0]][0] if next_qs else None

        if prev_block and next_block:
            p1, b1 = prev_block["page_idx"], prev_block["bbox"]
            p2, b2 = next_block["page_idx"], next_block["bbox"]
            c1x0, c1x1 = _col_bounds_for_bbox(b1)
            c2x0, c2x1 = _col_bounds_for_bbox(b2)
            if p1 == p2 and c1x0 == c2x0:
                regions.append(
                    (p1, (c1x0, max(15.0, b1[3] - 30.0), c1x1, min(975.0, b2[1] + 35.0)))
                )
            elif p1 == p2:
                # Gap crosses from left col to right col on same page
                if b1[3] < 920.0:
                    regions.append((p1, (c1x0, max(15.0, b1[3] - 30.0), c1x1, 975.0)))
                if b2[1] > 45.0:
                    regions.append((p2, (c2x0, 20.0, c2x1, min(975.0, b2[1] + 35.0))))
            else:
                # Gap across page boundary (keep up to 2 strips)
                if b1[3] < 930.0:
                    regions.append((p1, (c1x0, max(15.0, b1[3] - 30.0), c1x1, 975.0)))
                if b2[1] > 50.0 or len(regions) == 0:
                    regions.append((p2, (c2x0, 20.0, c2x1, min(975.0, b2[1] + 40.0))))
        elif next_block:
            p2, b2 = next_block["page_idx"], next_block["bbox"]
            c2x0, c2x1 = _col_bounds_for_bbox(b2)
            regions.append((p2, (c2x0, max(15.0, b2[1] - 280.0), c2x1, min(975.0, b2[1] + 35.0))))
        elif prev_block:
            p1, b1 = prev_block["page_idx"], prev_block["bbox"]
            c1x0, c1x1 = _col_bounds_for_bbox(b1)
            regions.append((p1, (c1x0, max(15.0, b1[3] - 30.0), c1x1, min(975.0, b1[3] + 300.0))))

    if "missing_answer_key" in issue_types and ak_anchors:
        ak_pages: dict[int, list[list[float]]] = {}
        for a in ak_anchors:
            ak_pages.setdefault(a["page_idx"], []).append(a["bbox"])
        for ap in sorted(ak_pages.keys())[:2]:
            ab = ak_pages[ap]
            regions.append(
                (
                    ap,
                    (
                        max(10.0, min(b[0] for b in ab) - 15.0),
                        max(15.0, min(b[1] for b in ab) - 15.0),
                        min(990.0, max(b[2] for b in ab) + 15.0),
                        min(975.0, max(b[3] for b in ab) + 25.0),
                    ),
                )
            )
    return regions


def crop_audit_bundles(
    audit_report: dict[str, Any],
    input_dir: Path,
    audit_dir: Path,
    pdf_path: Path | None = None,
    rules: dict[str, Any] | None = None,
    dpi: int = 180,
    max_crops: int | None = None,
) -> dict[str, Any]:
    """Render tight PNG crops + contact sheets for audited issues without holding all images in RAM."""
    audit_dir.mkdir(parents=True, exist_ok=True)
    # Clean previous crop PNGs so stale bundles don't accumulate
    for old_png in audit_dir.glob("*.png"):
        try:
            old_png.unlink()
        except OSError:
            pass

    issues = audit_report.get("issues") or []
    if not issues:
        report_path = audit_dir / "audit_report.json"
        report_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8")
        return audit_report

    resolved_pdf = discover_source_pdf(input_dir, pdf_path)
    if resolved_pdf is None or not resolved_pdf.is_file():
        report_path = audit_dir / "audit_report.json"
        audit_report["crop_warning"] = "Source PDF not found; skipped PNG crops."
        report_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8")
        return audit_report

    cl_files = sorted(input_dir.glob("*_content_list.json"))
    if not cl_files:
        report_path = audit_dir / "audit_report.json"
        audit_report["crop_warning"] = "No *_content_list.json found; skipped PNG crops."
        report_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8")
        return audit_report

    blocks = json.loads(cl_files[0].read_text(encoding="utf-8"))
    anchors = _build_pdf_anchor_index(blocks, rules or DEFAULT_RULES)
    del blocks

    # Prioritize structural/tail/option issues first if max_crops is set so a huge gap can't OOM 512 MB hosts
    target_issues = list(issues)
    if max_crops is not None and max_crops > 0 and len(target_issues) > max_crops:
        def _crop_priority(it: dict[str, Any]) -> tuple[int, int]:
            itypes = set(it.get("issue_types") or [])
            if "tail_boundary" in itypes:
                rank = 0
            elif itypes & {"bad_table", "bad_options", "duplicate_question", "stem_truncated"}:
                rank = 1
            elif "missing_answer_key" in itypes:
                rank = 2
            elif "missing_question" in itypes:
                rank = 3
            else:
                rank = 4
            return (rank, int(it.get("q_num") or 0))

        target_issues = sorted(target_issues, key=_crop_priority)[:max_crops]
        audit_report["crops_capped"] = {"cropped": len(target_issues), "total_issues": len(issues)}

    doc = fitz.open(resolved_pdf)
    crop_meta: list[tuple[Path, int, int]] = []
    try:
        for issue in target_issues:
            qn = int(issue["q_num"])
            itypes = issue["issue_types"]
            regions = _plan_crop_regions_for_issue(qn, itypes, anchors)
            strips: list[Image.Image] = []
            page_nums: list[int] = []
            nearby_imgs: list[str] = []
            for p_idx, box in regions[:3]:
                im = _render_crop_strip(doc, p_idx, box, dpi=dpi)
                if im is not None:
                    strips.append(im)
                    page_nums.append(p_idx + 1)
                    for fname in anchors["images_by_page"].get(p_idx, []):
                        if fname not in nearby_imgs:
                            nearby_imgs.append(fname)

            issue["pages"] = sorted(set(page_nums))
            issue["nearby_images"] = nearby_imgs[:12]
            if strips:
                tag = "+".join(itypes[:2])
                label = f"Q.{qn} [{tag}] | Page {','.join(str(p) for p in issue['pages'])}"
                combined = _vstack_images(strips, label)
                for s_im in strips:
                    s_im.close()
                strips.clear()
                crop_name = f"crop_q{qn:03d}_{itypes[0]}.png"
                crop_path = audit_dir / crop_name
                combined.save(crop_path, format="PNG", compress_level=1)
                crop_meta.append((crop_path, combined.width, combined.height))
                combined.close()
                issue["crop_image"] = str(crop_path)
    finally:
        doc.close()
        try:
            fitz.TOOLS.store_shrink(100)
        except Exception:
            pass

    # Build composite 2-column contact sheets reading ONE crop from disk at a time (tiny RAM footprint)
    sheets: list[str] = []
    if crop_meta:
        per_sheet = 6
        for s_idx in range(0, len(crop_meta), per_sheet):
            chunk = crop_meta[s_idx : s_idx + per_sheet]
            cols = 2 if len(chunk) > 1 else 1
            rows_cnt = math.ceil(len(chunk) / cols)
            col_w = max(w for _, w, _ in chunk)
            pad = 16
            row_heights = [
                max(
                    chunk[r * cols + c][2]
                    for c in range(cols)
                    if r * cols + c < len(chunk)
                )
                for r in range(rows_cnt)
            ]
            sheet_w = cols * col_w + pad * (cols + 1)
            sheet_h = sum(row_heights) + pad * (rows_cnt + 1)
            sheet = Image.new("RGB", (sheet_w, sheet_h), (226, 232, 240))
            y_cur = pad
            for r in range(rows_cnt):
                for c in range(cols):
                    pos = r * cols + c
                    if pos < len(chunk):
                        cp = chunk[pos][0]
                        with Image.open(cp) as cim:
                            sheet.paste(cim, (pad + c * (col_w + pad), y_cur))
                y_cur += row_heights[r] + pad
            sheet_path = audit_dir / f"audit_sheet_{s_idx // per_sheet + 1}.png"
            sheet.save(sheet_path, format="PNG", compress_level=3)
            sheet.close()
            sheets.append(str(sheet_path))

    audit_report["audit_sheets"] = sheets
    report_path = audit_dir / "audit_report.json"
    report_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit_report


def _build_batch_prompt(
    chapter_title: str,
    known_topics: list[str],
    batch_issues: list[dict[str, Any]],
) -> str:
    items_payload = []
    for it in batch_issues:
        items_payload.append(
            {
                "q_num": it["q_num"],
                "issue_types": it["issue_types"],
                "details": it["details"],
                "current_snippet": it.get("current_snippet"),
                "nearby_images": it.get("nearby_images") or [],
            }
        )

    return (
        f"You are repairing ONLY the flagged MCQ questions for chapter '{chapter_title}'.\n"
        f"Known topics in this chapter (reuse exact spelling if matching): {json.dumps(known_topics, ensure_ascii=False)}\n\n"
        "Look closely at the attached labeled cropped PDF strip(s) matching each q_num below.\n"
        "Flagged items JSON:\n"
        f"{json.dumps(items_payload, ensure_ascii=False, indent=2)}\n\n"
        "Rules:\n"
        "1. Return STRICT JSON ONLY (no markdown fences) with keys:\n"
        '   "patch_questions": { "<q_num>": { "question": "...", "options": ["...", "...", "...", "..."], "topic": "...", "correct": 0..3 } },\n'
        '   "insert_questions": [ { "q_num": 7, "topic": "...", "exam_name": null, "question": "...", "options": ["...", "...", "...", "..."] } ],\n'
        '   "delete_questions": [126],\n'
        '   "answer_key_patches": { "<q_num>": 0..3 },\n'
        '   "notes": { "<q_num>": "brief explanation of fix or NO_CHANGE" }\n'
        "2. Omit fields you do not need to change on a patched question (e.g. only include clean keys you verified from the crop!). If a 'tail_boundary' question is ALREADY completely clean and accurate, omit it from patch_questions/delete_questions and write 'NO_CHANGE' in notes.\n"
        "3. Format match/table stems cleanly using semantic HTML: `<table><thead><tr><th>...</th></tr></thead><tbody><tr><td>...</td></tr></tbody></table>`.\n"
        "   - Fix broken hyphenless column line wraps (e.g. `Fa mil y` -> `Family`).\n"
        "   - NEVER put options (a)-(d) inside table cells.\n"
        "4. Options must be an array of 4 clean strings WITHOUT leading `(a)`, `(b)`, `(c)`, `(d)` or `(1)-(4)` prefixes.\n"
        "5. Replace any escaped blanks `\\_` with `______`.\n"
        "6. Remove stray watermarks (`Biology |`, `mtG`, `NEET Plus`, `Team Kohinoor`, `Check your score`, page numbers).\n"
        "7. For `tail_boundary`: if a fake question leaked from `Exam Archive` / `Check your score` above `ANSWER KEY`, add its q_num to `delete_questions`; if the true final question had extra text merged onto it, patch its `question` and `options` cleanly.\n"
    )


def _strip_json_fences(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


def _call_vision_llm(
    provider: str,
    api_key: str,
    model: str | None,
    prompt: str,
    image_paths: list[Path],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Invoke Gemini (`google.genai`), OpenAI, or Anthropic on cropped PNG strips."""
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    if provider == "gemini":
        from google import genai
        from google.genai import types

        chosen_model = model or os.environ.get("GEMINI_MODEL") or os.environ.get("AI_MODEL") or "gemini-2.5-flash"
        client = genai.Client(api_key=api_key)
        parts: list[Any] = [prompt]
        for p in image_paths:
            parts.append(types.Part.from_bytes(data=p.read_bytes(), mime_type="image/png"))

        resp = client.models.generate_content(
            model=chosen_model,
            contents=parts,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        um = getattr(resp, "usage_metadata", None)
        if um is not None:
            in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
            tot_tok = int(getattr(um, "total_token_count", 0) or (in_tok + out_tok))
            usage = {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": tot_tok}
        parsed = json.loads(_strip_json_fences(resp.text or "{}"))
        return parsed, usage

    if provider == "openai":
        from openai import OpenAI

        base_url = (os.environ.get("OPENAI_BASE_URL") or os.environ.get("AI_BASE_URL") or "").strip() or None
        chosen_model = model or os.environ.get("OPENAI_MODEL") or os.environ.get("AI_MODEL") or "gpt-4o-mini"
        client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in image_paths:
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"},
                }
            )
        resp = client.chat.completions.create(
            model=chosen_model,
            temperature=0.1,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": content_parts}],
        )
        u = getattr(resp, "usage", None)
        if u is not None:
            in_tok = int(getattr(u, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(u, "completion_tokens", 0) or 0)
            tot_tok = int(getattr(u, "total_tokens", 0) or (in_tok + out_tok))
            usage = {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": tot_tok}
        raw_txt = resp.choices[0].message.content or "{}"
        parsed = json.loads(_strip_json_fences(raw_txt))
        return parsed, usage

    if provider == "anthropic":
        import anthropic

        chosen_model = (
            model
            or os.environ.get("ANTHROPIC_MODEL")
            or os.environ.get("AI_MODEL")
            or "claude-3-5-haiku-latest"
        )
        client = anthropic.Anthropic(api_key=api_key)
        content_parts_cl: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in image_paths:
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            content_parts_cl.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": b64},
                }
            )
        resp = client.messages.create(
            model=chosen_model,
            max_tokens=4096,
            temperature=0.1,
            messages=[{"role": "user", "content": content_parts_cl}],
        )
        u = getattr(resp, "usage", None)
        if u is not None:
            in_tok = int(getattr(u, "input_tokens", 0) or 0)
            out_tok = int(getattr(u, "output_tokens", 0) or 0)
            usage = {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok}
        raw_txt = "".join(
            getattr(block, "text", "") for block in getattr(resp, "content", [])
        )
        parsed = json.loads(_strip_json_fences(raw_txt))
        return parsed, usage

    raise ValueError(f"Unsupported AI provider: {provider}")


def _clean_ai_text(val: str) -> str:
    txt = str(val or "").replace("\\_", "_").strip()
    txt = PAGE_REF_LEAK_RE.sub("", txt).strip()
    return txt


def _clean_ai_options(opts: Any) -> list[str] | None:
    if not isinstance(opts, list) or len(opts) != 4:
        return None
    cleaned: list[str] = []
    for o in opts:
        s = OPT_PREFIX_STRIP_RE.sub("", _clean_ai_text(str(o))).strip()
        if not s:
            return None
        cleaned.append(s)
    return cleaned


def _normalize_correct_idx(val: Any) -> int | None:
    if isinstance(val, int) and 0 <= val <= 3:
        return val
    s = str(val or "").strip().lower().strip("().")
    if s in LETTER_ANSWER_MAP:
        return LETTER_ANSWER_MAP[s]
    return None


def _sanitize_ai_patch(
    raw_patch: dict[str, Any],
    allowed_qnums: set[int],
    default_topic: str,
) -> dict[str, Any]:
    """Validate & normalize AI-generated patches before writing .repairs.json."""
    clean_patch_qs: dict[str, Any] = {}
    for k, v in (raw_patch.get("patch_questions") or {}).items():
        try:
            qn = int(k)
        except (TypeError, ValueError):
            continue
        if qn not in allowed_qnums or not isinstance(v, dict):
            continue
        entry: dict[str, Any] = {}
        if "question" in v and str(v["question"]).strip():
            entry["question"] = _clean_ai_text(v["question"])
        if "options" in v:
            opts = _clean_ai_options(v["options"])
            if opts is not None:
                entry["options"] = opts
                entry["optionImages"] = None
        if "topic" in v and str(v["topic"]).strip():
            entry["topic"] = str(v["topic"]).strip()
        if "correct" in v:
            c_idx = _normalize_correct_idx(v["correct"])
            if c_idx is not None:
                entry["correct"] = c_idx
        if entry:
            clean_patch_qs[str(qn)] = entry

    clean_inserts: list[dict[str, Any]] = []
    for ins in (raw_patch.get("insert_questions") or []):
        if not isinstance(ins, dict) or "q_num" not in ins:
            continue
        try:
            qn = int(ins["q_num"])
        except (TypeError, ValueError):
            continue
        if qn not in allowed_qnums:
            continue
        q_txt = _clean_ai_text(ins.get("question") or "")
        opts = _clean_ai_options(ins.get("options"))
        if not q_txt or opts is None:
            continue
        ins_obj: dict[str, Any] = {
            "q_num": qn,
            "topic": str(ins.get("topic") or default_topic).strip(),
            "exam_name": ins.get("exam_name") or None,
            "question": q_txt,
            "options": opts,
        }
        if ins.get("correct") is not None:
            c_idx = _normalize_correct_idx(ins.get("correct"))
            if c_idx is not None:
                ins_obj["correct"] = c_idx
        clean_inserts.append(ins_obj)

    clean_deletes: list[int] = []
    for d in (raw_patch.get("delete_questions") or []):
        try:
            qn = int(d)
        except (TypeError, ValueError):
            continue
        if qn in allowed_qnums and qn not in clean_deletes:
            clean_deletes.append(qn)

    clean_ak: dict[str, int] = {}
    for k, v in (raw_patch.get("answer_key_patches") or {}).items():
        try:
            qn = int(k)
        except (TypeError, ValueError):
            continue
        c_idx = _normalize_correct_idx(v)
        if c_idx is not None:
            clean_ak[str(qn)] = c_idx

    return {
        "patch_questions": clean_patch_qs,
        "insert_questions": clean_inserts,
        "delete_questions": sorted(clean_deletes),
        "answer_key_patches": clean_ak,
    }


def _merge_repairs_into_file(local_repairs_path: Path, new_patch: dict[str, Any]) -> None:
    existing: dict[str, Any] = {}
    if local_repairs_path.is_file():
        existing = json.loads(local_repairs_path.read_text(encoding="utf-8"))

    merged_patches = dict(existing.get("patch_questions") or {})
    for k, v in (new_patch.get("patch_questions") or {}).items():
        key = str(k)
        prev = dict(merged_patches.get(key) or {})
        incoming = dict(v or {})
        # Protect full-crop `image_mcq` cards: never let a later text patch re-add duplicate question/options
        # unless it explicitly changes `type` away from `image_mcq`.
        if prev.get("type") == "image_mcq" and incoming.get("type", "image_mcq") == "image_mcq":
            incoming.pop("question", None)
            incoming.pop("options", None)
            if prev.get("stem_images") and "stem_images" in incoming and not incoming["stem_images"]:
                incoming.pop("stem_images", None)
        merged_entry = {**prev, **incoming}
        if merged_entry.get("type") == "image_mcq" and merged_entry.get("stem_images"):
            merged_entry["question"] = ""
            merged_entry["options"] = ["A", "B", "C", "D"]
            merged_entry["optionImages"] = None
        merged_patches[key] = merged_entry

    ins_map = {int(it["q_num"]): dict(it) for it in (existing.get("insert_questions") or [])}
    for it in (new_patch.get("insert_questions") or []):
        ins_map[int(it["q_num"])] = dict(it)

    # Conflict guard: NEVER keep a question in `delete_questions` if it is also patched or inserted!
    # (Fixes Photosynthesis Q.83/Q.101 and Respiration Q.75/Q.76 being deleted despite having valid patches.)
    protected_from_delete = {
        int(k) for k in merged_patches if str(k).isdigit() and int(k) > 0
    } | set(ins_map.keys())
    merged_del = sorted(
        (
            {int(x) for x in (existing.get("delete_questions") or [])}
            | {int(x) for x in (new_patch.get("delete_questions") or [])}
        )
        - protected_from_delete
    )

    merged_ak = dict(existing.get("answer_key_patches") or {})
    for k, v in (new_patch.get("answer_key_patches") or {}).items():
        merged_ak[str(k)] = int(v)

    payload = {
        "patch_questions": merged_patches,
        "insert_questions": [ins_map[k] for k in sorted(ins_map)],
        "delete_questions": merged_del,
        "answer_key_patches": merged_ak,
    }
    local_repairs_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def audit_and_repair_output(
    output_dir: Path,
    input_dir: Path,
    rules: dict[str, Any] | None = None,
    pdf_path: Path | None = None,
    solutions_dir: Path | None = None,
    chapter_override: str | None = None,
    global_repairs: dict[str, Any] | None = None,
    converter_warnings: list[str] | None = None,
    apply_ai: bool = False,
    provider: str = "auto",
    model: str | None = None,
    batch_size: int = 5,
    include_tail_always: bool = False,
    generate_html: bool = True,
    embed_images: bool = True,
    crop_dpi: int = 180,
    max_crops: int | None = None,
) -> dict[str, Any]:
    """Run full audit, crop flagged strips to _audit/, and optionally run Vision AI repair."""
    rules = rules or dict(DEFAULT_RULES)
    json_files = sorted(
        p for p in output_dir.glob("*.json") if not p.name.endswith(".repairs.json")
    )
    if not json_files:
        raise FileNotFoundError(f"No converted QUIZZY .json found in {output_dir}")

    quizzy_json = json.loads(json_files[0].read_text(encoding="utf-8"))
    before_report = audit_quizzy_json(
        quizzy_json,
        converter_warnings=converter_warnings,
        include_tail_always=include_tail_always,
    )
    audit_dir = output_dir / "_audit"
    before_report = crop_audit_bundles(
        before_report,
        input_dir=input_dir,
        audit_dir=audit_dir,
        pdf_path=pdf_path,
        rules=rules,
        dpi=crop_dpi,
        max_crops=max_crops,
    )

    result: dict[str, Any] = {
        "status": "clean" if before_report["issue_count"] == 0 else "issues_found",
        "before": before_report,
        "after": before_report,
        "ai_applied": False,
        "token_usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        "repairs_file": str(output_dir / f"{json_files[0].stem}.repairs.json"),
    }

    issues_with_crops = [it for it in before_report["issues"] if it.get("crop_image")]
    if not apply_ai or not issues_with_crops:
        return result

    chosen_prov, api_key = detect_ai_provider(provider)
    if not chosen_prov or not api_key:
        result["status"] = "audit_only_no_api_key"
        print(
            "[AI SKIP] No LLM API key found in environment/.env "
            "(set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY). "
            f"Cropped audit bundle is ready in {audit_dir}"
        )
        return result

    chapter_title = quizzy_json.get("name") or output_dir.name
    known_topics = before_report.get("known_topics") or []
    default_topic = known_topics[-1] if known_topics else chapter_title

    total_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    local_repairs_path = output_dir / f"{json_files[0].stem}.repairs.json"
    applied_any = False

    for b_idx in range(0, len(issues_with_crops), max(1, batch_size)):
        batch = issues_with_crops[b_idx : b_idx + max(1, batch_size)]
        img_paths = [Path(it["crop_image"]) for it in batch if Path(it["crop_image"]).is_file()]
        if not img_paths:
            continue
        prompt = _build_batch_prompt(chapter_title, known_topics, batch)
        print(
            f"[AI REPAIR] Sending batch {b_idx // max(1, batch_size) + 1} "
            f"({len(img_paths)} crop(s), provider={chosen_prov})..."
        )
        raw_resp, batch_usage = _call_vision_llm(chosen_prov, api_key, model, prompt, img_paths)
        for k in total_usage:
            total_usage[k] += batch_usage.get(k, 0)

        allowed_qs = {int(it["q_num"]) for it in batch}
        sanitized = _sanitize_ai_patch(raw_resp, allowed_qs, default_topic=default_topic)
        if any(
            sanitized[k]
            for k in ("patch_questions", "insert_questions", "delete_questions", "answer_key_patches")
        ):
            _merge_repairs_into_file(local_repairs_path, sanitized)
            applied_any = True

    result["token_usage"] = total_usage
    result["ai_applied"] = applied_any

    if applied_any:
        # Re-run deterministic converter + local AI repairs + HTML render
        new_json_path, new_quizzy_json, new_warnings = convert_mineru_dir(
            input_dir=input_dir,
            output_dir=output_dir,
            rules=rules,
            chapter_override=chapter_override,
            solutions_dir=solutions_dir,
            pdf_path=pdf_path,
            repairs=global_repairs,
            load_local_repairs=True,
        )
        if generate_html:
            html_path = output_dir / f"{new_json_path.stem}.html"
            write_question_cafe_html(
                new_quizzy_json,
                html_path,
                asset_base_dir=output_dir,
                embed_images=embed_images,
            )
        after_report = audit_quizzy_json(
            new_quizzy_json,
            converter_warnings=new_warnings,
            include_tail_always=False,
        )
        result["after"] = after_report
        result["status"] = "repaired_clean" if after_report["issue_count"] == 0 else "repaired_partial"
        # Save updated summary
        (audit_dir / "audit_report.json").write_text(
            json.dumps(
                {
                    "before_issue_count": before_report["issue_count"],
                    "after_issue_count": after_report["issue_count"],
                    "token_usage": total_usage,
                    "before": before_report,
                    "after": after_report,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit QUIZZY JSON, crop ONLY flagged strips, and optionally apply Vision AI repair."
    )
    parser.add_argument("output_dir", help="Converted QUIZZY output directory containing *.json.")
    parser.add_argument("--input-dir", required=True, help="MinerU extracted OCR folder.")
    parser.add_argument("--pdf", default=None, help="Optional original PDF path.")
    parser.add_argument("--rules", default=str(SCRIPT_DIR / "rules.json"), help="Rules JSON path.")
    parser.add_argument("--repairs", default=str(SCRIPT_DIR / "repairs.json"), help="Global repairs JSON path.")
    parser.add_argument("--solutions-dir", default=None, help="Optional MinerU solutions directory.")
    parser.add_argument("--chapter", default=None, help="Optional chapter title override.")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Invoke Vision LLM on cropped audit strips and regenerate QUIZZY JSON + HTML.",
    )
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "gemini", "openai", "anthropic"],
        help="Vision LLM provider (default: auto-detect from .env/environment).",
    )
    parser.add_argument("--model", default=None, help="Optional LLM model override.")
    parser.add_argument("--batch-size", type=int, default=5, help="Cropped strips per AI request (default: 5).")
    parser.add_argument(
        "--check-tail",
        action="store_true",
        help="Always include last 2 questions + ANSWER KEY boundary in the AI verification batch.",
    )
    parser.add_argument("--no-html", action="store_true", help="Skip re-rendering HTML after repair.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    in_dir = Path(args.input_dir).resolve()
    rules = dict(DEFAULT_RULES)
    rules_path = Path(args.rules)
    if rules_path.is_file():
        rules = deep_merge_rules(rules, json.loads(rules_path.read_text(encoding="utf-8")))

    global_repairs: dict[str, Any] = {}
    repairs_path = Path(args.repairs)
    if repairs_path.is_file():
        global_repairs = {
            k.lower(): v for k, v in json.loads(repairs_path.read_text(encoding="utf-8")).items()
        }

    res = audit_and_repair_output(
        output_dir=out_dir,
        input_dir=in_dir,
        rules=rules,
        pdf_path=Path(args.pdf).resolve() if args.pdf else None,
        solutions_dir=Path(args.solutions_dir).resolve() if args.solutions_dir else None,
        chapter_override=args.chapter,
        global_repairs=global_repairs,
        apply_ai=args.apply,
        provider=args.provider,
        model=args.model,
        batch_size=args.batch_size,
        include_tail_always=args.check_tail,
        generate_html=not args.no_html,
    )

    before = res["before"]
    after = res["after"]
    print(
        f"[AUDIT] {before['chapter']} | total={before['total_questions']} Qs | "
        f"before_issues={before['issue_count']} {before['issues_by_type']}"
    )
    if res["ai_applied"]:
        tok = res["token_usage"]
        print(
            f"[AI DONE] after_issues={after['issue_count']} {after['issues_by_type']} | "
            f"tokens(in={tok['input_tokens']}, out={tok['output_tokens']}, total={tok['total_tokens']}) | "
            f"repairs -> {res['repairs_file']}"
        )
    elif before["issue_count"] > 0:
        print(f"[AUDIT BUNDLE] Wrote crops + sheets -> {out_dir / '_audit'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
