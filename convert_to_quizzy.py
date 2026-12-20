"""Convert MinerU parsed outputs (_content_list.json + images/) to QUIZZY JSON + HTML."""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
import uuid
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import fitz

from pdf_reconciler import (
    PdfPageCache,
    discover_source_pdf,
    reconcile_question_with_pdf,
    recover_missing_stem_text,
)

UUID_NAMESPACE = uuid.UUID("7f3d5f1c-5b9a-4e28-9f1d-08c6f2f0d921")

DEFAULT_RULES: dict[str, Any] = {
    "ignore_block_types": ["header", "footer", "page_number", "aside_text"],
    "ignore_sections": ["PROGRESS CHECK", "Check your score!"],
    "ignore_headings": [
        "Build Up Your Understanding",
        "Master Your Understanding",
        "NCERT EXTRACT MCQ's CORNER",
        "NCERT EXTRACT MCQS CORNER",
    ],
    "ignore_text_regex": [
        r"^NL\d{3,}$",
        r"^[A-Z]{2}\d{3,}$",
        r"^Visit:\s*https?://",
        r"QR Code for video",
        r"^\*?This topic is not in the latest NCERT",
        r"^mtG\s+NEET-AIPMT\b",
        r"^mtG\s+Objective\s+NCERT",
        r"Scanned with OKEN Scanner",
        r"@TeamKohinoor.*",
        r"^Team\s+Kohinoor$",
        r"^Assessment is complementary",
        r"^NCERT Connector:",
        r"^(?:EXCELLENT|GOOD|MEDIOCRE|NOT SATISFACTORY)!?$",
        r"^[<>]?\s*\d{2}(?:\s*-\s*\d{2})?\s*%$",
        r"^\\?-\s*(?:Move on to the next|Revise once more|Work on your weak|Understand your weak|This is where you fall)",
    ],
    "inline_strip_regex": [
        r"\s*\b[A-Z]{2}\d{4}\b",
        r"\s*\bNL\d{3,}\b",
        r"\s*mtG\s+NEET-AIPMT\s+Chapterwise\s+Topicwise\s+Solutions\s+Physics\s*",
        r"\s*\*This topic is not in the latest NCERT[^\n]*",
        r"\s*\(Pages?\s*[\d,\s\-–]+\)\s*\.?",
        r"\s*Team\s+Kohinoor\s*",
    ],
    "ignore_images": {
        "before_first_question": True,
        "skip_video_badges": True,
        "skip_qr_codes": True,
        "min_width_px": 0,
        "min_height_px": 0,
        "blacklist_filenames": [],
    },
    "exercise_heading_regex": r"^EXERCISE[-\s]*(?:I|II|III|IV|V|\d+)\b",
    "exam_heading_regex": r"^(?:AIPMT|Re-AIPMT|NEET|JEE|AIIMS|AFMC|RPMT|KCET|MHT-CET|CBSE|BHU|JIPMER)(?:[^\n]{0,40}\d{4}(?:\s*\([^)]+\))?|/NEET)$",
    "answer_key_heading_regex": r"^ANSWER\s+KEY\b",
    "explanation_heading_regex": r"^(?:Hints\s*&\s*Explanations|Hints\s+and\s+Solutions|Solutions|Detailed\s+Solutions|Explanations)\b",
    "include_explanations": True,
    "solution_exercises": ["conceptual"],
    "option_style": "auto",
    "marking": {"correct": 4, "incorrect": -1},
    "default_topic_fallback": "Practice Questions",
}

Q_START_RE = re.compile(r"^\s*(\d{1,3})\.(?:(?:\s+|(?=[A-Z\"'(\[]))(.*)|)$", re.DOTALL)
SCORECARD_TRIGGER_RE = re.compile(
    r"(?:check\s+your\s+score|progress\s+check|(?:very\s*good|not\s*satisfactory|mediocre|excellent)\s*!|move\s+on\s+to\s+the\s+next\s+chapter|this\s+is\s+where\s+you\s+fall\s+behind|>\s*95\s*%|<\s*65\s*%)",
    re.IGNORECASE,
)
TRAILING_EXAM_RE = re.compile(
    r"\s*\(((?:(?:Re-)?AIPMT|NEET(?:-I{1,2}|-UG|\(UG\))?|Mains|JEE(?:\s*(?:Main|Advanced))?|AIIMS|Karnataka\s+NEET|CBSE|AFMC|RPMT|BHU|JIPMER|Odisha)[^()]{0,30}\d{4}[^()]*|\d{4}(?:\s+Cancelled)?)\)\s*\.?\s*$",
    re.IGNORECASE,
)
ANSWER_ITEM_RE = re.compile(
    r"(\d{1,3})\s*\*?\s*[.:]?\s*\(?\s*([a-dA-D1-4])\s*\)?"
)
NUM_OPT_TOKEN_RE = re.compile(r"(?:^|(?<=[\s:\-–—]))\(([1-4])\)(?:\.?\s+|(?=[A-Za-z$\\])|$)")
ALPHA_OPT_TOKEN_RE = re.compile(r"(?:^|(?<=[\s:\-–—]))\(([a-dA-D])\)(?!\s*[-–—]\s+[a-zA-Z])(?![-–—][a-zA-Z])(?:\.?\s+|$)")
LOWER_ALPHA_OPT_TOKEN_RE = re.compile(r"(?:^|(?<=[\s:\-–—]))\(([a-d])\)(?!\s*[-–—]\s+[a-zA-Z])(?![-–—][a-zA-Z])(?:\.?\s+|$)")
SOLO_OPT_RE = re.compile(r"^\(([1-4a-dA-D])\)$")
CAP_SOLO_OPT_RE = re.compile(r"^\(?([1-4a-dA-D])\)?\.?$")
CAP_TEXT_OPT_RE = re.compile(r"^\(?([1-4a-dA-D])\)?\s+(.+)$")
ALL_OPT_TOKEN_RE = re.compile(r"(?:^|(?<=[\s:\-–—]))\(([1-4a-dA-D])\)(?:\s+|$)")
QUESTION_END_CODE_RE = re.compile(r"(?:^|\s)(?:[A-Z]{2}\d{4}|NL\d{3,})\s*$")
OPT_NUM_MAP = {"1": 0, "2": 1, "3": 2, "4": 3, "a": 0, "b": 1, "c": 2, "d": 3}


class _TableParser(HTMLParser):
    """Extract table rows of cell strings from an HTML table."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._row = []
        elif t in ("td", "th") and self._row is not None:
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._row is not None and self._cell is not None:
            text = re.sub(r"\s+", " ", "".join(self._cell)).strip()
            self._row.append(text)
            self._cell = None
        elif t == "tr" and self._row is not None:
            if any(c for c in self._row):
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def deep_merge_rules(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            sub = dict(merged[k])
            sub.update(v)
            merged[k] = sub
        else:
            merged[k] = v
    return merged


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "item").lower()).strip("-")
    return s or "item"


def get_category_icon(name: str) -> str:
    low = (name or "").lower()
    if "analytical" in low:
        return "🔬"
    if "conceptual" in low:
        return "💡"
    if "pyq" in low or "previous" in low:
        return "📝"
    if "practice" in low:
        return "🎯"
    if "ncert" in low:
        return "📚"
    return "📘"


def clean_heading(raw: str) -> str:
    s = raw.replace("\\*", "*").strip()
    s = re.sub(r"\*+$", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def is_ignored_line(line: str, compiled_ignore: list[re.Pattern[str]]) -> bool:
    s = line.strip()
    if not s:
        return True
    return any(p.search(s) for p in compiled_ignore)


def clean_text_block(
    raw_text: str,
    compiled_ignore: list[re.Pattern[str]],
    compiled_inline: list[re.Pattern[str]],
) -> str:
    kept_lines: list[str] = []
    for line in raw_text.splitlines():
        cleaned = line.strip()
        cleaned = re.sub(r"\\_", "_", cleaned)
        for pat in compiled_inline:
            cleaned = pat.sub("", cleaned).strip()
        if not cleaned or is_ignored_line(cleaned, compiled_ignore):
            continue
        kept_lines.append(cleaned)
    return "\n".join(kept_lines).strip()


def should_ignore_image(
    img_rel_path: str,
    input_dir: Path,
    img_rules: dict[str, Any],
    seen_first_question: bool,
) -> tuple[bool, str]:
    """Check whether a cropped image is noise (QR code, video badge, tiny icon, blacklisted)."""
    filename = Path(img_rel_path).name
    if filename in set(img_rules.get("blacklist_filenames") or []):
        return True, "blacklisted"

    if img_rules.get("before_first_question", True) and not seen_first_question:
        return True, "before_first_question"

    img_file = input_dir / img_rel_path
    if not img_file.is_file():
        return True, "missing_file"

    try:
        pix = fitz.Pixmap(str(img_file))
    except Exception:
        return True, "unreadable"

    w, h = pix.width, pix.height
    min_w = int(img_rules.get("min_width_px") or 0)
    min_h = int(img_rules.get("min_height_px") or 0)
    if (min_w and w < min_w) or (min_h and h < min_h):
        return True, f"below_min_size({w}x{h})"

    if pix.n >= 3:
        samples = pix.samples
        n_pix = max(1, w * h)
        step = max(1, n_pix // 500) * pix.n
        red_cnt = 0
        dark_cnt = 0
        sampled = 0
        for idx in range(0, len(samples) - 2, step):
            r, g, b = samples[idx], samples[idx + 1], samples[idx + 2]
            sampled += 1
            if r > 140 and g < 80 and b < 80:
                red_cnt += 1
            if r < 60 and g < 60 and b < 60:
                dark_cnt += 1
        sampled = max(1, sampled)
        red_ratio = red_cnt / sampled
        dark_ratio = dark_cnt / sampled

        if img_rules.get("skip_video_badges", True) and max(w, h) <= 130 and red_ratio >= 0.03:
            return True, f"video_badge({w}x{h},red={red_ratio:.2f})"

        aspect = w / max(1, h)
        if (
            img_rules.get("skip_qr_codes", True)
            and 0.78 <= aspect <= 1.28
            and max(w, h) <= 180
            and dark_ratio >= 0.16
        ):
            return True, f"qr_code({w}x{h},dark={dark_ratio:.2f})"

    return False, ""


def is_answer_key_table(table_body: str) -> bool:
    low = table_body.lower()
    if "que." in low or "ans." in low or "answer key" in low:
        return True
    parser = _TableParser()
    parser.feed(table_body)
    if not parser.rows:
        return False
    flat_cells = [c for row in parser.rows for c in row]
    pair_hits = sum(
        1
        for i in range(0, len(flat_cells) - 1, 2)
        if re.fullmatch(r"\d{1,3}\.?\*?", flat_cells[i])
        and re.fullmatch(r"\(?[a-dA-D1-4]\)?", flat_cells[i + 1])
    )
    if pair_hits >= 4:
        return True
    plain = re.sub(r"<[^>]+>", " ", table_body)
    return len(ANSWER_ITEM_RE.findall(plain)) >= 8


def is_match_table(table_body: str) -> bool:
    low = table_body.lower()
    if any(
        kw in low
        for kw in ("list-i", "list i", "list-ii", "list ii", "column-i", "column i", "column-ii", "column ii")
    ):
        return True
    # Also keep HTML tables that represent structured option matrices or genuine multi-row data tables
    parser = _TableParser()
    parser.feed(table_body)
    first_cols = {row[0].strip().lower() for row in parser.rows if row}
    if {"(1)", "(2)", "(3)", "(4)"}.issubset(first_cols) or {"(a)", "(b)", "(c)", "(d)"}.issubset(first_cols):
        return True
    if len(parser.rows) >= 3 and sum(len(r) for r in parser.rows) >= 9 and not (
        "rowspan=" in low and len(parser.rows) <= 3
    ):
        return True
    return False


def format_data_table_html(table_body: str) -> str:
    """Promote row 0 to <thead><th> and tag non-match multi-row data tables with class='data-table'."""
    low = table_body.lower()
    if any(
        kw in low
        for kw in ("list-i", "list i", "list-ii", "list ii", "column-i", "column i", "column-ii", "column ii")
    ):
        return table_body
    parser = _TableParser()
    parser.feed(table_body)
    rows = parser.rows
    if len(rows) < 3 or sum(len(r) for r in rows) < 9:
        return table_body
    first_cols = {row[0].strip().lower() for row in rows if row}
    if {"(1)", "(2)", "(3)", "(4)"}.issubset(first_cols) or {"(a)", "(b)", "(c)", "(d)"}.issubset(first_cols):
        return table_body

    table_m = re.match(r"^\s*<table\b([^>]*)>(.*)</table>\s*$", table_body, flags=re.DOTALL | re.IGNORECASE)
    if not table_m:
        return table_body
    attrs, inner = table_m.group(1), table_m.group(2)
    if re.search(r"class\s*=\s*[\"'][^\"']*[\"']", attrs, flags=re.IGNORECASE):
        if "data-table" not in attrs.lower():
            attrs = re.sub(
                r"(class\s*=\s*[\"'])([^\"']*)([\"'])",
                r"\1\2 data-table\3",
                attrs,
                count=1,
                flags=re.IGNORECASE,
            )
    else:
        attrs = f'{attrs} class="data-table"'

    if (
        "<thead" in low
        or "<tbody" in low
        or "<th" in low
        or len(rows[0]) < 2
        or any(not c.strip() for c in rows[0][1:])
    ):
        return f"<table{attrs}>{inner}</table>"

    tr_matches = list(re.finditer(r"<tr\b[^>]*>.*?</tr>", inner, flags=re.DOTALL | re.IGNORECASE))
    if len(tr_matches) < 3:
        return f"<table{attrs}>{inner}</table>"
    row0 = tr_matches[0].group(0)
    if "rowspan=" in row0.lower() or "colspan=" in row0.lower():
        return f"<table{attrs}>{inner}</table>"

    header_row = re.sub(r"<(/?)td\b", r"<\1th", row0, flags=re.IGNORECASE)
    body_rows = "".join(m.group(0) for m in tr_matches[1:])
    return f"<table{attrs}><thead>{header_row}</thead><tbody>{body_rows}</tbody></table>"


def parse_answer_key_table(table_body: str) -> dict[int, int]:
    """Parse either Allen-style (Que./Ans. rows) or MTG-style (1. (a) pairs) HTML tables."""
    parser = _TableParser()
    parser.feed(table_body)
    rows = parser.rows
    answers: dict[int, int] = {}

    # Style 1: Que. / Ans. paired rows (Allen)
    for idx in range(len(rows) - 1):
        r0 = rows[idx]
        r1 = rows[idx + 1]
        if any("que" in c.lower() for c in r0) and any("ans" in c.lower() for c in r1):
            q_nums = [c for c in r0 if re.fullmatch(r"\d{1,3}", c)]
            a_vals = [c for c in r1 if re.fullmatch(r"[a-dA-D1-4]", c)]
            for q_str, a_str in zip(q_nums, a_vals):
                mapped = OPT_NUM_MAP.get(a_str.lower())
                if mapped is not None:
                    answers[int(q_str)] = mapped

    if answers:
        return answers

    # Style 2: Alternating number & answer cells (MTG)
    flat_cells = [c for row in rows for c in row]
    for i in range(len(flat_cells) - 1):
        c0 = flat_cells[i].strip()
        c1 = flat_cells[i + 1].strip()
        m_q = re.fullmatch(r"(\d{1,3})\.?\*?", c0)
        m_a = re.fullmatch(r"\(?([a-dA-D1-4])\)?", c1)
        if m_q and m_a:
            mapped = OPT_NUM_MAP.get(m_a.group(1).lower())
            if mapped is not None:
                answers[int(m_q.group(1))] = mapped

    if answers:
        return answers

    # Fallback: regex over stripped table text
    plain = re.sub(r"<[^>]+>", " ", table_body)
    for m in ANSWER_ITEM_RE.finditer(plain):
        mapped = OPT_NUM_MAP.get(m.group(2).lower())
        if mapped is not None:
            answers[int(m.group(1))] = mapped
    return answers


def detect_document_option_style(blocks: list[dict[str, Any]]) -> str:
    """Detect whether the document predominantly uses (1)-(4), lowercase (a)-(d), or mixed alpha options."""
    sample = "\n".join((b.get("text") or "") for b in blocks if b.get("type") == "text")
    num_hits = len(NUM_OPT_TOKEN_RE.findall(sample))
    lower_alpha_hits = len(LOWER_ALPHA_OPT_TOKEN_RE.findall(sample))
    alpha_hits = len(ALPHA_OPT_TOKEN_RE.findall(sample))
    if num_hits >= alpha_hits and num_hits > 0:
        return "numeric"
    if lower_alpha_hits >= 12:
        return "alpha_lower"
    return "alpha"


def detect_option_token_regex(
    full_text: str, option_style: str, doc_default: str = "numeric"
) -> re.Pattern[str]:
    if option_style == "numeric":
        return NUM_OPT_TOKEN_RE
    if option_style == "alpha":
        return LOWER_ALPHA_OPT_TOKEN_RE if doc_default == "alpha_lower" else ALPHA_OPT_TOKEN_RE
    if doc_default == "alpha_lower":
        return LOWER_ALPHA_OPT_TOKEN_RE
    num_keys = {m.group(1).lower() for m in NUM_OPT_TOKEN_RE.finditer(full_text)}
    alpha_keys = {m.group(1).lower() for m in ALPHA_OPT_TOKEN_RE.finditer(full_text)}
    if len(num_keys) >= 3 and len(num_keys) >= len(alpha_keys):
        return NUM_OPT_TOKEN_RE
    if len(alpha_keys) >= 3 and len(alpha_keys) > len(num_keys):
        return ALPHA_OPT_TOKEN_RE
    if len(num_keys) > len(alpha_keys):
        return NUM_OPT_TOKEN_RE
    if len(alpha_keys) > len(num_keys):
        return ALPHA_OPT_TOKEN_RE
    return NUM_OPT_TOKEN_RE if doc_default == "numeric" else ALPHA_OPT_TOKEN_RE


def extract_exam_tag(text: str) -> tuple[str, str | None]:
    m = TRAILING_EXAM_RE.search(text)
    if not m:
        return text.strip(), None
    tag = re.sub(r"\s+", " ", m.group(1)).strip()
    cleaned = text[: m.start()].strip()
    return cleaned, tag


def _make_item(kind: str, val: str, block: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create a rich question item retaining MinerU coordinates and captions."""
    return {
        "kind": kind,
        "val": val,
        "page_idx": block.get("page_idx") if block else None,
        "bbox": block.get("bbox") if block else None,
        "caption": list(block.get("image_caption") or []) if block else [],
    }


def _as_rich_item(item: dict[str, Any] | tuple[str, str]) -> dict[str, Any]:
    """Normalize either legacy (kind, val) tuples or rich item dicts."""
    if isinstance(item, dict):
        return item
    return {"kind": item[0], "val": item[1], "page_idx": None, "bbox": None, "caption": []}


def _sort_grid_images(imgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort 4 option diagrams in 2D visual reading order (top-to-bottom rows, left-to-right)."""
    if len(imgs) <= 1 or any(not isinstance(im.get("bbox"), list) or len(im["bbox"]) != 4 for im in imgs):
        return list(imgs)
    by_y = sorted(imgs, key=lambda im: (im["bbox"][1], im["bbox"][0]))
    rows: list[list[dict[str, Any]]] = []
    for im in by_y:
        cy = (im["bbox"][1] + im["bbox"][3]) / 2.0
        h = max(20.0, im["bbox"][3] - im["bbox"][1])
        if rows:
            prev_cy = sum((r["bbox"][1] + r["bbox"][3]) / 2.0 for r in rows[-1]) / len(rows[-1])
            prev_h = max(20.0, max(r["bbox"][3] - r["bbox"][1] for r in rows[-1]))
            if abs(cy - prev_cy) <= min(h, prev_h) * 0.65:
                rows[-1].append(im)
                continue
        rows.append([im])
    ordered: list[dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda im: im["bbox"][0])
        ordered.extend(row)
    return ordered


def _infer_option_images_from_layout(
    stem_images: list[dict[str, Any]],
    option_images_map: dict[int, dict[str, Any]],
    trailing_images: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Infer stem vs 4 option images from captions and 2D spatial layout (works on scans too)."""
    if len(option_images_map) >= 4:
        return stem_images, option_images_map, trailing_images

    # Combine all image items in original document order when some option captions exist
    if 1 <= len(option_images_map) < 4:
        missing_slots = [i for i in range(4) if i not in option_images_map]
        all_candidates = stem_images + trailing_images
        if len(option_images_map) + len(all_candidates) == 4:
            # Exactly 4 total diagrams (e.g. Q98: [unlabeled_chart, (2), (3), (4)]) -> 0 stem, 4 options
            for slot, im in zip(missing_slots, all_candidates):
                option_images_map[slot] = im
            return [], option_images_map, []
        if len(option_images_map) + len(all_candidates) >= 5 and len(missing_slots) <= len(all_candidates):
            # Stem figure(s) precede option graphs (e.g. Q106: [stem, (1), (2), unlabeled_3, (4)])
            needed_tail = len(missing_slots)
            kept_stem = all_candidates[:-needed_tail] if needed_tail else all_candidates
            fill_imgs = all_candidates[-needed_tail:] if needed_tail else []
            for slot, im in zip(missing_slots, fill_imgs):
                option_images_map[slot] = im
            return kept_stem, option_images_map, []

    if not option_images_map:
        all_imgs = stem_images + trailing_images
        if len(all_imgs) == 4:
            sorted_4 = _sort_grid_images(all_imgs)
            return [], {i: im for i, im in enumerate(sorted_4)}, []
        if len(all_imgs) >= 5:
            sorted_4 = _sort_grid_images(all_imgs[-4:])
            return all_imgs[:-4], {i: im for i, im in enumerate(sorted_4)}, []

    return stem_images, option_images_map, trailing_images


def parse_question_parts(
    raw_items: list[dict[str, Any] | tuple[str, str]],
    default_exam: str | None,
    option_style: str,
    doc_default_style: str = "numeric",
    q_num: int = 0,
    page_cache: PdfPageCache | None = None,
    next_q_hint: tuple[int, list[float] | None] | None = None,
    stem_gap_hint: tuple[int | None, list[float] | None, int | None, list[float] | None] | None = None,
) -> dict[str, Any]:
    """Convert collected question items into stem, options, images, and type with PDF repair."""
    rich_items = [_as_rich_item(it) for it in raw_items]
    combined_text_for_detect = "\n".join(
        str(it["val"]) for it in rich_items if it["kind"] in ("text", "equation")
    )
    opt_re = detect_option_token_regex(combined_text_for_detect, option_style, doc_default_style)

    stem_parts: list[str] = []
    stem_images: list[dict[str, Any]] = []
    options_map: dict[int, str] = {}
    option_images_map: dict[int, dict[str, Any]] = {}
    unassigned_eqs: list[dict[str, Any]] = []
    trailing_stem_eqs: list[dict[str, Any]] = []
    trailing_images: list[dict[str, Any]] = []
    exam_name = default_exam

    current_opt_idx: int | None = None
    seen_any_option = False

    def append_to_opt(opt_idx: int, chunk: str) -> None:
        chunk = chunk.strip()
        if not chunk:
            return
        prev = options_map.get(opt_idx, "")
        options_map[opt_idx] = (prev + " " + chunk).strip() if prev else chunk

    def feed_text_segment(text: str) -> None:
        nonlocal current_opt_idx, seen_any_option, exam_name
        text = text.strip()
        if not text:
            return

        text_no_exam, found_exam = extract_exam_tag(text)
        if found_exam and not exam_name:
            exam_name = found_exam
        text = text_no_exam
        if not text:
            return

        raw_matches = list(opt_re.finditer(text))
        matches = []
        sim_opt_idx = current_opt_idx if seen_any_option else None
        sim_seen = set(options_map.keys())
        for m in raw_matches:
            o_idx = OPT_NUM_MAP[m.group(1).lower()]
            pre_ctx = text[: m.start()]
            post_ctx = text[m.end() :]
            is_cross_ref = (
                sim_opt_idx is not None
                and (
                    bool(re.search(r"\b(?:both|between|either|neither)\s+$", pre_ctx, re.IGNORECASE))
                    or (
                        (o_idx in sim_seen or o_idx <= sim_opt_idx)
                        and (
                            bool(re.search(r"\b(?:and|or)\s+$", pre_ctx, re.IGNORECASE))
                            or bool(re.match(r"\s*(?:,\s*\([a-dA-D1-4]\)|\s+(?:and|or)\s+\([a-dA-D1-4]\))", post_ctx, re.IGNORECASE))
                        )
                    )
                )
            )
            if is_cross_ref:
                continue
            matches.append(m)
            sim_opt_idx = o_idx
            sim_seen.add(o_idx)
        if not matches:
            if seen_any_option and current_opt_idx is not None:
                append_to_opt(current_opt_idx, text)
            else:
                stem_parts.append(text)
            return

        before = text[: matches[0].start()].strip()
        if before:
            if seen_any_option and current_opt_idx is not None:
                append_to_opt(current_opt_idx, before)
            else:
                stem_parts.append(before)

        for idx, m in enumerate(matches):
            token = m.group(1).lower()
            opt_idx = OPT_NUM_MAP[token]
            seen_any_option = True
            current_opt_idx = opt_idx
            seg_start = m.end()
            seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            seg = text[seg_start:seg_end].strip()
            options_map.setdefault(opt_idx, "")
            if seg:
                append_to_opt(opt_idx, seg)

    for it in rich_items:
        kind = it["kind"]
        val = str(it["val"])
        if kind == "table_html":
            trailing_stem_eqs.clear()
            stem_parts.append(format_data_table_html(val))
            continue

        if kind == "image":
            trailing_stem_eqs.clear()
            captions = [str(c).strip() for c in (it.get("caption") or []) if str(c).strip()]
            cap_joined = " ".join(captions).strip()
            cap_solo = CAP_SOLO_OPT_RE.match(cap_joined) if len(captions) == 1 else None
            cap_text = CAP_TEXT_OPT_RE.match(cap_joined) if (len(captions) == 1 and not cap_solo) else None

            if cap_solo:
                cap_tok = cap_solo.group(1).lower()
                cap_idx = OPT_NUM_MAP.get(cap_tok)
                style_ok = (opt_re is NUM_OPT_TOKEN_RE and cap_tok.isdigit()) or (
                    opt_re in (ALPHA_OPT_TOKEN_RE, LOWER_ALPHA_OPT_TOKEN_RE) and cap_tok.isalpha()
                )
                if cap_idx is not None and style_ok and cap_idx not in option_images_map:
                    option_images_map[cap_idx] = it
                    continue

            if cap_text:
                cap_tok = cap_text.group(1).lower()
                style_ok = (opt_re is NUM_OPT_TOKEN_RE and cap_tok.isdigit()) or (
                    opt_re in (ALPHA_OPT_TOKEN_RE, LOWER_ALPHA_OPT_TOKEN_RE) and cap_tok.isalpha()
                )
                if style_ok:
                    # Caption holds option text swallowed below a stem diagram (e.g., Kinematics Q103)
                    stem_images.append(it)
                    feed_text_segment(f"({cap_tok}) {cap_text.group(2)}")
                    continue

            if (
                seen_any_option
                and current_opt_idx is not None
                and not options_map.get(current_opt_idx)
                and current_opt_idx not in option_images_map
            ):
                option_images_map[current_opt_idx] = it
            elif seen_any_option:
                trailing_images.append(it)
            else:
                stem_images.append(it)
            continue

        if kind == "equation":
            eq = val.strip()
            # Unwrap option labels placed inside display equations (e.g. '$$\n(4) T_1 = 20N\n$$')
            m_eq_opt = re.match(
                r"^(\$\$?)\s*\(([1-4a-dA-D])\)\s+(.+?)(\$\$?)$", eq, flags=re.DOTALL
            )
            if m_eq_opt:
                eq_tok = m_eq_opt.group(2).lower()
                style_ok = (opt_re is NUM_OPT_TOKEN_RE and eq_tok.isdigit()) or (
                    opt_re in (ALPHA_OPT_TOKEN_RE, LOWER_ALPHA_OPT_TOKEN_RE) and eq_tok.isalpha()
                )
                if style_ok:
                    opt_idx = OPT_NUM_MAP[eq_tok]
                    seen_any_option = True
                    current_opt_idx = opt_idx
                    clean_eq = f"{m_eq_opt.group(1)}\n{m_eq_opt.group(3).strip()}\n{m_eq_opt.group(4)}"
                    if not options_map.get(opt_idx):
                        options_map[opt_idx] = clean_eq
                    continue

            if seen_any_option and current_opt_idx is not None and not options_map.get(current_opt_idx):
                options_map[current_opt_idx] = eq
            elif seen_any_option:
                unassigned_eqs.append(it)
            else:
                trailing_stem_eqs.append(it)
                unassigned_eqs.append(it)
                stem_parts.append(eq)
            continue

        # kind == "text"
        trailing_stem_eqs.clear()
        feed_text_segment(val)

    # Single diagram placed after text options (e.g., MTG Q12) is a stem diagram, not an option image.
    if (
        len(option_images_map) == 1
        and not trailing_images
        and not stem_images
        and sum(1 for v in options_map.values() if str(v).strip()) >= 2
    ):
        stem_images.extend(option_images_map.values())
        option_images_map.clear()

    # Track whether PDF reconciliation resolved missing options / option images cleanly
    repaired = False
    repair_notes: list[str] = []

    needs_pdf_check = (
        page_cache is not None
        and (
            len(options_map) < 4
            or any(not options_map.get(i, "").strip() for i in range(4))
            or any("\n" in str(v) for v in options_map.values())
            or len(unassigned_eqs) > 0
            or (len(stem_images) + len(option_images_map) + len(trailing_images)) >= 4
        )
    )
    if needs_pdf_check:
        rec = reconcile_question_with_pdf(
            page_cache=page_cache,
            q_num=q_num,
            rich_items=rich_items,
            next_q_hint=next_q_hint,
            doc_default_style=doc_default_style,
            stem_images=stem_images,
            option_images_map=option_images_map,
            trailing_images=trailing_images,
            options_map=options_map,
            unassigned_eqs=unassigned_eqs,
            all_opt_re=ALL_OPT_TOKEN_RE,
        )
        if rec["repaired"]:
            stem_images = rec["stem_images"]
            option_images_map = rec["option_images_map"]
            trailing_images = rec["trailing_images"]
            options_map = rec["options_map"]
            unassigned_eqs = rec["unassigned_eqs"]
            repaired = True
            repair_notes = rec["repair_notes"]
            # Remove promoted equations from stem_parts so they don't duplicate options
            promoted_eq_vals = {
                str(v).strip() for v in (rec.get("promoted_eq_vals") or []) if str(v).strip()
            }
            if promoted_eq_vals:
                stem_parts = [p for p in stem_parts if p.strip() not in promoted_eq_vals]

    has_text_opts = any(str(v).strip() for v in options_map.values())

    # Stage A spatial / layout fallback (for scanned PDFs or when PDF reconciliation didn't apply)
    if not has_text_opts:
        stem_images, option_images_map, trailing_images = _infer_option_images_from_layout(
            stem_images, option_images_map, trailing_images
        )
        # Recover 4 trailing unlabeled equation options when stem has no options (e.g. scanned Kin Ex-II Q28)
        if not option_images_map and len(trailing_stem_eqs) == 4:
            eq_vals = [str(e["val"]).strip() for e in trailing_stem_eqs]
            for i, eq_val in enumerate(eq_vals):
                options_map[i] = eq_val
            stem_parts = [p for p in stem_parts if p.strip() not in set(eq_vals)]
            unassigned_eqs = [e for e in unassigned_eqs if e not in trailing_stem_eqs]

    if trailing_images:
        stem_images.extend(trailing_images)

    # Fill missing equation-only options when residual unassigned equations remain (after PDF pass)
    if unassigned_eqs and len(options_map) > 0:
        missing_slots = [i for i in range(4) if not options_map.get(i) and i not in option_images_map]
        eq_strs = [str(e["val"]).strip() for e in unassigned_eqs]
        if len(eq_strs) <= len(missing_slots):
            for slot, eq in zip(missing_slots, eq_strs):
                options_map[slot] = eq
                stem_parts = [p for p in stem_parts if p.strip() != eq]

    stem = "\n".join(p for p in stem_parts if p).strip()
    if not stem and stem_gap_hint and page_cache is not None:
        recovered_stem = recover_missing_stem_text(
            page_cache=page_cache,
            q_num=q_num,
            prev_page=stem_gap_hint[0],
            prev_bbox=stem_gap_hint[1],
            cur_page=stem_gap_hint[2],
            cur_bbox=stem_gap_hint[3],
        )
        if recovered_stem:
            stem = recovered_stem
            repaired = True
            repair_notes.append("recovered_missing_stem")
    stem = re.sub(r"\s*:-?\s*$", " :-", stem) if stem.endswith(":-") else stem

    stem_img_paths = [str(im["val"]) for im in stem_images]

    if len(option_images_map) >= 2:
        options = [options_map.get(i, "") for i in range(4)]
        opt_imgs: list[str | None] | None = [
            str(option_images_map[i]["val"]) if i in option_images_map else None for i in range(4)
        ]
        q_type = "mcq"
    else:
        if option_images_map:
            stem_img_paths.extend(str(im["val"]) for im in option_images_map.values())
            option_images_map.clear()
        max_idx = max(options_map.keys()) if options_map else -1
        opt_count = max(4, max_idx + 1) if options_map else 0
        options = []
        for i in range(opt_count):
            opt_txt = options_map.get(i, "").strip()
            opt_txt, opt_exam = extract_exam_tag(opt_txt)
            if opt_exam and not exam_name:
                exam_name = opt_exam
            options.append(opt_txt)
        opt_imgs = None
        if not options and any("<table" in p.lower() for p in stem_parts):
            tbl_text = " ".join(p for p in stem_parts if "<table" in p.lower())
            if all(k in tbl_text for k in ("(1)", "(2)", "(3)", "(4)")):
                options = ["(1)", "(2)", "(3)", "(4)"]
            elif all(k in tbl_text.lower() for k in ("(a)", "(b)", "(c)", "(d)")):
                options = ["(a)", "(b)", "(c)", "(d)"]
        q_type = "mcq" if options else "fill_blank"
        # Prevent QUIZZY's bare-key placeholder detector from hiding non-placeholder single-letter choices (e.g. D,F,C,E)
        if options and all(re.fullmatch(r"[A-Fa-f]", o.strip()) for o in options if o.strip()):
            canonical = [chr(65 + i) for i in range(len(options))]
            is_canonical_seq = [o.strip().upper() for o in options] == canonical
            if not is_canonical_seq:
                upper_count = sum(1 for o in options if re.fullmatch(r"[A-F]", o.strip()))
                all_upper = upper_count >= max(2, len([o for o in options if o.strip()]) - 1)
                options = [
                    f"${o.strip().upper() if all_upper else o.strip()}$"
                    if re.fullmatch(r"[A-Fa-f]", o.strip())
                    else o
                    for o in options
                ]

    return {
        "type": q_type,
        "question": stem,
        "stem_images": stem_img_paths,
        "options": options,
        "optionImages": opt_imgs,
        "exam_name": exam_name,
        "repaired": repaired,
        "repair_notes": repair_notes,
    }


def matches_solution_exercise(exercise_name: str, allowed_keywords: list[str] | None) -> bool:
    """Return True if an exercise should receive parsed explanations."""
    if not allowed_keywords:
        return True
    low_kws = [str(k).strip().lower() for k in allowed_keywords if str(k).strip()]
    if not low_kws or "all" in low_kws:
        return True
    low_name = (exercise_name or "").lower()
    return any(k in low_name for k in low_kws)


def should_include_exercise_solutions(ex: dict[str, Any], allowed_keywords: list[str] | None) -> bool:
    """Include explanations for matched exercises or single non-exercise fallback chapters (e.g. MTG)."""
    if ex.get("is_fallback"):
        return True
    return matches_solution_exercise(ex.get("name", ""), allowed_keywords)


def parse_explanations_blocks(
    blocks: list[dict[str, Any]],
    compiled_ignore: list[re.Pattern[str]],
    compiled_inline: list[re.Pattern[str]],
    ignore_headings: set[str] | None = None,
    source_dir: Path | None = None,
) -> dict[int, dict[str, Any]]:
    """Parse solution/explanation blocks into {q_num: {explanation, images}}."""
    exps: dict[int, dict[str, Any]] = {}
    current_q: int | None = None
    seen_q_nums: set[int] = set()
    ign_heads = ignore_headings or set()

    for b in blocks:
        btype = b.get("type")
        if btype in ("image", "chart"):
            img = b.get("img_path")
            if current_q is not None and img:
                exps[current_q]["images"].append((img, source_dir or b.get("_source_dir")))
            continue
        if btype not in ("text", "equation"):
            continue

        txt = clean_text_block(b.get("text") or "", compiled_ignore, compiled_inline)
        if not txt:
            continue

        if btype == "equation":
            if current_q is not None:
                exps[current_q]["parts"].append(txt)
            continue

        for line in txt.splitlines():
            s = line.strip()
            if not s:
                continue
            if clean_heading(s).lower() in ign_heads:
                continue
            m = re.match(
                r"^\s*(\d{1,3})\.(?:\s+(?:\([a-dA-D1-4]\)\s*[:.\-]?\s*)?(.*)|$)$",
                s,
            )
            if m:
                cand_num = int(m.group(1))
                # Guard against numbered sub-steps (1., 2.) inside a higher question's solution,
                # while allowing slight 2-column page inversions (e.g., 40 -> 36).
                is_valid_q = (
                    1 <= cand_num <= 500
                    and cand_num not in seen_q_nums
                    and (current_q is None or cand_num > current_q - 15)
                )
                if is_valid_q:
                    current_q = cand_num
                    seen_q_nums.add(cand_num)
                    rest = (m.group(2) or "").strip()
                    exps.setdefault(current_q, {"parts": [], "images": []})
                    if rest:
                        exps[current_q]["parts"].append(rest)
                    continue
            if current_q is not None:
                exps[current_q]["parts"].append(s)

    return {
        q_num: {
            "explanation": "\n".join(v["parts"]).strip(),
            "images": v["images"],
        }
        for q_num, v in exps.items()
    }


def load_external_solutions(
    sol_dir: Path,
    rules: dict[str, Any],
) -> dict[str, dict[int, dict[str, Any]]]:
    """Load parsed solutions from an external MinerU folder, keeping only allowed exercises."""
    cl_files = sorted(sol_dir.glob("*_content_list.json"))
    if not cl_files:
        raise FileNotFoundError(f"No *_content_list.json found in {sol_dir}")
    blocks: list[dict[str, Any]] = json.loads(cl_files[0].read_text(encoding="utf-8"))

    compiled_ignore = [re.compile(p, re.IGNORECASE) for p in rules.get("ignore_text_regex", [])]
    compiled_inline = [re.compile(p, re.IGNORECASE) for p in rules.get("inline_strip_regex", [])]
    ignore_block_types = set(rules.get("ignore_block_types", []))
    ignore_headings = {clean_heading(h).lower() for h in rules.get("ignore_headings", [])}
    img_rules = rules.get("ignore_images", {})
    exercise_re = re.compile(rules["exercise_heading_regex"], re.IGNORECASE)
    allowed_kws = rules.get("solution_exercises", ["conceptual"])

    grouped_blocks: dict[str, list[dict[str, Any]]] = {}
    has_exercise_headings = any(
        b.get("type") == "text"
        and exercise_re.match(clean_heading(clean_text_block(b.get("text") or "", compiled_ignore, compiled_inline)))
        for b in blocks
    )

    current_ex: str | None = None if has_exercise_headings else "Conceptual Questions"
    cut_page: int | None = None
    cut_y0: float | None = None

    for b in blocks:
        btype = b.get("type")
        if btype in ignore_block_types:
            continue
        pg = b.get("page_idx")
        bb = b.get("bbox") or [0, 0, 0, 0]

        if btype == "text":
            cleaned = clean_text_block(b.get("text") or "", compiled_ignore, compiled_inline)
            if not cleaned:
                continue
            head = clean_heading(cleaned)
            if exercise_re.match(head):
                current_ex = head
                cut_page = pg
                cut_y0 = bb[1]
                continue

        if current_ex is None:
            continue
        # Drop blocks above a mid-page Exercise header on that boundary page (both columns)
        if cut_page is not None and pg == cut_page and cut_y0 is not None and bb[1] < (cut_y0 - 4):
            continue
        if not matches_solution_exercise(current_ex, allowed_kws):
            continue

        if btype in ("image", "chart"):
            img_rel = b.get("img_path") or ""
            skip, _ = should_ignore_image(img_rel, sol_dir, img_rules, True)
            if skip or not img_rel:
                continue
            item = dict(b)
            item["_source_dir"] = sol_dir
            grouped_blocks.setdefault(current_ex, []).append(item)
        elif btype in ("text", "equation"):
            grouped_blocks.setdefault(current_ex, []).append(b)

    return {
        ex_name: parse_explanations_blocks(
            ex_blocks,
            compiled_ignore,
            compiled_inline,
            ignore_headings=ignore_headings,
            source_dir=sol_dir,
        )
        for ex_name, ex_blocks in grouped_blocks.items()
    }


def normalize_block_reading_order(
    blocks: list[dict[str, Any]],
    ignore_sections: set[str],
    ak_re: re.Pattern[str],
    exp_re: re.Pattern[str] | None = None,
) -> list[dict[str, Any]]:
    """Sort blocks per page in strict 2-column reading order within horizontal banner bands."""
    if not blocks or not any(b.get("page_idx") is not None and b.get("bbox") for b in blocks):
        return blocks

    by_page: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    no_page: list[dict[str, Any]] = []
    for idx, b in enumerate(blocks):
        pg = b.get("page_idx")
        bx = b.get("bbox")
        if pg is None or not isinstance(bx, list) or len(bx) != 4:
            no_page.append(b)
        else:
            by_page.setdefault(pg, []).append((idx, b))

    ordered: list[dict[str, Any]] = []
    for pg in sorted(by_page.keys()):
        items = by_page[pg]
        # Find true full-width or centered spanning banners (e.g., title, ANSWER KEY, Hints & Explanations, PROGRESS CHECK)
        split_ys: list[float] = []
        for _orig_i, b in items:
            if b.get("type") in ("header", "footer", "page_number", "aside_text"):
                continue
            bx = b["bbox"]
            txt = (b.get("text") or "").strip()
            t_or_tbl = txt or (b.get("table_body") or "")
            low_txt = clean_heading(txt).lower() if txt else ""
            is_ak_line = bool(re.match(r"^\s*\d{1,3}\s*\*?\s*[.,:]\s*\(\s*[a-dA-D1-4]\s*\)", txt))
            is_q_text = b.get("type") == "text" and bool(Q_START_RE.match(txt)) and not is_ak_line
            spans_center = (not is_q_text) and bx[0] < 445 and bx[2] > 555
            is_banner = (
                spans_center
                or low_txt in ignore_sections
                or low_txt.startswith("check your score")
                or bool(SCORECARD_TRIGGER_RE.search(t_or_tbl))
                or bool(ak_re.match(low_txt))
                or bool(exp_re and exp_re.match(low_txt))
            )
            if is_banner:
                split_ys.append(float(bx[1]))

        # Merge closely aligned split_y bands into clean horizontal cuts
        cut_ys: list[float] = []
        for y in sorted(split_ys):
            if not cut_ys or y - cut_ys[-1] > 35.0:
                cut_ys.append(y - 4.0)

        # Assign each block on page to a vertical band between horizontal cuts
        bands: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for orig_i, b in items:
            cy = (b["bbox"][1] + b["bbox"][3]) / 2.0
            band_id = 0
            for cy_cut in cut_ys:
                if cy >= cy_cut:
                    band_id += 1
            bands.setdefault(band_id, []).append((orig_i, b))

        for band_id in sorted(bands.keys()):
            band_items = bands[band_id]
            wide_top = []
            left_col = []
            right_col = []
            for orig_i, b in band_items:
                if b.get("type") in ("header", "footer", "page_number", "aside_text"):
                    right_col.append((orig_i, b))
                    continue
                bx = b["bbox"]
                cx = (bx[0] + bx[2]) / 2.0
                txt_b = (b.get("text") or "").strip()
                is_ak_line = bool(re.match(r"^\s*\d{1,3}\s*\*?\s*[.,:]\s*\(\s*[a-dA-D1-4]\s*\)", txt_b))
                is_q_text = b.get("type") == "text" and bool(Q_START_RE.match(txt_b)) and not is_ak_line
                if (not is_q_text) and bx[0] < 445 and bx[2] > 555:
                    wide_top.append((orig_i, b))
                elif (cx <= 485 and bx[2] <= 550) or (is_q_text and bx[0] < 350 and cx <= 485):
                    left_col.append((orig_i, b))
                else:
                    right_col.append((orig_i, b))

            wide_top.sort(key=lambda t: (t[1]["bbox"][1], t[1]["bbox"][0], t[0]))
            left_col.sort(key=lambda t: (t[1]["bbox"][1], t[1]["bbox"][0], t[0]))
            right_col.sort(key=lambda t: (t[1]["bbox"][1], t[1]["bbox"][0], t[0]))
            # If this band contains an ignored section trigger (e.g. PROGRESS CHECK / Check your score!),
            # emit the trigger before any images inside the same band so box artwork isn't attached to previous Q.
            band_all = [b for _, b in wide_top + left_col + right_col]
            ign_triggers = [
                it for it in band_all
                if (
                    it.get("type") == "text"
                    and (
                        clean_heading(it.get("text") or "").lower() in ignore_sections
                        or any(clean_heading(it.get("text") or "").lower().startswith(s) for s in ignore_sections)
                        or bool(SCORECARD_TRIGGER_RE.search(it.get("text") or ""))
                    )
                )
                or (
                    it.get("type") == "table"
                    and bool(SCORECARD_TRIGGER_RE.search(it.get("table_body") or ""))
                )
            ]
            if ign_triggers:
                rest_band = [it for it in band_all if it not in ign_triggers]
                ordered.extend(ign_triggers + rest_band)
            else:
                ordered.extend(band_all)

    ordered.extend(no_page)
    return ordered


def _active_q_has_four_options(items: list[dict[str, Any]], doc_default_style: str) -> bool:
    """Return True if accumulated items of active_q already contain all 4 options (0..3)."""
    txt = "\n".join(str(it.get("val") or "") for it in items if it.get("kind") == "text")
    if doc_default_style == "numeric":
        opt_re = NUM_OPT_TOKEN_RE
    elif doc_default_style == "alpha_lower":
        opt_re = LOWER_ALPHA_OPT_TOKEN_RE
    else:
        opt_re = LOWER_ALPHA_OPT_TOKEN_RE if LOWER_ALPHA_OPT_TOKEN_RE.search(txt) else ALPHA_OPT_TOKEN_RE
    keys = {m.group(1).lower() for m in opt_re.finditer(txt)}
    if len(keys) >= 4:
        return True
    if keys == {"1", "2", "3", "4"} or keys == {"a", "b", "c", "d"}:
        return True
    return False


def _normalize_repairs_entry(raw: Any, chapter_title: str) -> dict[str, Any]:
    """Normalize flat or chapter-keyed repair dicts into one chapter repair config."""
    if not isinstance(raw, dict):
        return {}
    chap_keys = ("patch_questions", "insert_questions", "delete_questions", "answer_key_patches")
    if any(k in raw for k in chap_keys):
        return raw
    low_map = {str(k).lower(): v for k, v in raw.items() if isinstance(v, dict)}
    return low_map.get(chapter_title.lower(), {})


def _merge_chapter_repairs(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Merge two chapter repair dicts, letting extra extend/override base."""
    if not base:
        return dict(extra or {})
    if not extra:
        return dict(base or {})
    merged_patches: dict[str, Any] = {}
    for k, v in (base.get("patch_questions") or {}).items():
        merged_patches[str(k)] = dict(v)
    for k, v in (extra.get("patch_questions") or {}).items():
        sk = str(k)
        merged_patches[sk] = {**merged_patches.get(sk, {}), **v}

    merged_ak = {str(k): int(v) for k, v in (base.get("answer_key_patches") or {}).items()}
    for k, v in (extra.get("answer_key_patches") or {}).items():
        merged_ak[str(k)] = int(v)

    merged_del = sorted(
        {int(x) for x in (base.get("delete_questions") or [])}
        | {int(x) for x in (extra.get("delete_questions") or [])}
    )

    ins_by_q: dict[int, dict[str, Any]] = {}
    for item in (base.get("insert_questions") or []):
        ins_by_q[int(item["q_num"])] = dict(item)
    for item in (extra.get("insert_questions") or []):
        ins_by_q[int(item["q_num"])] = dict(item)

    return {
        "patch_questions": merged_patches,
        "insert_questions": [ins_by_q[k] for k in sorted(ins_by_q)],
        "delete_questions": merged_del,
        "answer_key_patches": merged_ak,
    }


def convert_mineru_dir(
    input_dir: Path,
    output_dir: Path,
    rules: dict[str, Any],
    chapter_override: str | None = None,
    image_prefix: str = "images/",
    solutions_dir: Path | None = None,
    pdf_path: Path | None = None,
    repairs: dict[str, Any] | None = None,
    load_local_repairs: bool = True,
) -> tuple[Path, dict[str, Any], list[str]]:
    """Convert one MinerU extracted directory into QUIZZY JSON and copy valid images."""
    cl_files = sorted(input_dir.glob("*_content_list.json"))
    if not cl_files:
        raise FileNotFoundError(f"No *_content_list.json found in {input_dir}")
    blocks: list[dict[str, Any]] = json.loads(cl_files[0].read_text(encoding="utf-8"))

    compiled_ignore = [re.compile(p, re.IGNORECASE) for p in rules.get("ignore_text_regex", [])]
    compiled_inline = [re.compile(p, re.IGNORECASE) for p in rules.get("inline_strip_regex", [])]
    ignore_block_types = set(rules.get("ignore_block_types", []))
    ignore_sections = {s.lower() for s in rules.get("ignore_sections", [])}
    ignore_headings = {clean_heading(h).lower() for h in rules.get("ignore_headings", [])}
    img_rules = rules.get("ignore_images", {})

    exercise_re = re.compile(rules["exercise_heading_regex"], re.IGNORECASE)
    exam_re = re.compile(rules["exam_heading_regex"], re.IGNORECASE)
    ak_re = re.compile(rules["answer_key_heading_regex"], re.IGNORECASE)
    exp_re = re.compile(rules["explanation_heading_regex"], re.IGNORECASE)

    blocks = normalize_block_reading_order(blocks, ignore_sections, ak_re, exp_re)
    doc_default_style = detect_document_option_style(blocks)
    # Derive chapter title
    chapter_title = chapter_override
    if not chapter_title:
        for b in blocks[:10]:
            if b.get("type") == "text" and b.get("text_level") == 1:
                cand = clean_heading(clean_text_block(b.get("text") or "", compiled_ignore, compiled_inline))
                if cand and not exercise_re.match(cand):
                    chapter_title = cand
                    break
    if not chapter_title:
        chapter_title = re.sub(r"^\d+_", "", input_dir.name).replace("_", " ").strip()

    # Track exercises/chapters
    exercises: list[dict[str, Any]] = []
    current_ex: dict[str, Any] | None = None

    def ensure_exercise(name: str, is_fallback: bool = False) -> dict[str, Any]:
        nonlocal current_ex
        for ex in exercises:
            if ex["name"].lower() == name.lower():
                current_ex = ex
                return ex
        ex = {
            "name": name,
            "icon": get_category_icon(name),
            "is_fallback": is_fallback,
            "raw_questions": [],
            "answer_key": {},
            "exp_blocks": [],
        }
        exercises.append(ex)
        current_ex = ex
        return ex

    ensure_exercise(chapter_title, is_fallback=True)

    current_topic: str | None = None
    current_exam: str | None = None
    active_q_num: int | None = None
    active_q_items: list[dict[str, Any]] = []
    active_q_topic: str | None = None
    active_q_exam: str | None = None
    pending_question_close = False
    pending_page_close = False
    closed_by_page_ref = False
    pending_next_images: list[dict[str, Any]] = []
    seen_first_question = False
    mode = "questions"  # "questions" | "answer_key" | "explanations" | "ignored"
    sol_target_ex: dict[str, Any] | None = None
    ak_target_ex: dict[str, Any] | None = None
    active_stem_gap: tuple[int | None, list[float] | None, int | None, list[float] | None] | None = None
    exp_cut_page: int | None = None
    exp_cut_y0: float | None = None
    allowed_sol_kws = rules.get("solution_exercises", ["conceptual"])
    ignored_images_log: list[str] = []

    def flush_question() -> None:
        nonlocal active_q_num, active_q_items, active_q_topic, active_q_exam, pending_question_close, pending_page_close, active_stem_gap
        pending_question_close = False
        pending_page_close = False
        if active_q_num is None or current_ex is None:
            active_stem_gap = None
            return
        topic_name = active_q_topic
        if not topic_name:
            low_ex = current_ex["name"].lower()
            if "analytical" in low_ex:
                topic_name = "Analytical Questions"
            elif "previous" in low_ex or "pyq" in low_ex:
                topic_name = "Previous Year Questions"
            elif "conceptual" in low_ex:
                topic_name = "Conceptual Questions"
            else:
                topic_name = rules.get("default_topic_fallback") or chapter_title

        current_ex["raw_questions"].append(
            {
                "q_num": active_q_num,
                "topic": topic_name,
                "exam": active_q_exam,
                "items": active_q_items,
                "stem_gap_hint": active_stem_gap,
            }
        )
        active_q_num = None
        active_q_items = []
        active_q_topic = None
        active_q_exam = None
        active_stem_gap = None

    for b in blocks:
        btype = b.get("type")
        if btype in ignore_block_types:
            continue

        def process_answer_key_lines(ak_lines: list[str]) -> None:
            nonlocal ak_target_ex
            for ak_line in ak_lines:
                ak_cand = clean_heading(ak_line)
                ak_low = ak_cand.lower()
                if not ak_cand:
                    continue
                if re.match(r"^(?:mcqs?\s+corner)\b", ak_low):
                    ak_target_ex = next(
                        (ex for ex in exercises if "mcq" in ex["name"].lower()),
                        exercises[0] if exercises else current_ex,
                    )
                    continue
                if any(
                    kw in ak_low
                    for kw in (
                        "exam scorer",
                        "ncert exemplar",
                        "assertion & reason",
                        "statement based",
                        "matching type",
                        "case based",
                        "figure based",
                        "multidimensional",
                        "exam archive",
                    )
                ):
                    ak_target_ex = next(
                        (
                            ex
                            for ex in exercises
                            if ak_low in ex["name"].lower() or ex["name"].lower() in ak_low
                        ),
                        None,
                    )
                    continue
                if ak_target_ex is not None:
                    for m_ak in re.finditer(r"(?:^|\s)(\d{1,3})\s*[.,:]\s*\(?\s*([a-dA-D1-4])\s*\)?", ak_line):
                        mapped = OPT_NUM_MAP.get(m_ak.group(2).lower())
                        if mapped is not None:
                            ak_target_ex["answer_key"][int(m_ak.group(1))] = mapped

        # Handle table blocks first (Answer Keys vs Scorecard vs inline Match/Diagram tables)
        if btype == "table":
            tbody = b.get("table_body") or ""
            if SCORECARD_TRIGGER_RE.search(tbody):
                flush_question()
                mode = "ignored"
                continue
            if mode == "answer_key" or is_answer_key_table(tbody):
                flush_question()
                tp = _TableParser()
                tp.feed(tbody)
                row_lines = [" ".join(c for c in r if c.strip()) for r in tp.rows]
                if mode == "answer_key" or any("exam scorer" in l.lower() or "exam archive" in l.lower() for l in row_lines):
                    if ak_target_ex is None:
                        ak_target_ex = current_ex
                    process_answer_key_lines(row_lines)
                elif current_ex is not None:
                    current_ex["answer_key"].update(parse_answer_key_table(tbody))
                continue
            if mode == "questions" and active_q_num is not None:
                if not is_match_table(tbody) and b.get("img_path"):
                    active_q_items.append(_make_item("image", b["img_path"], b))
                elif tbody:
                    active_q_items.append(_make_item("table_html", tbody, b))
            continue

        if btype in ("image", "chart"):
            img_rel = b.get("img_path") or ""
            if not img_rel:
                continue
            if mode == "explanations" and sol_target_ex is not None:
                pg = b.get("page_idx")
                bb = b.get("bbox") or [0, 0, 0, 0]
                if exp_cut_page is not None and pg == exp_cut_page and exp_cut_y0 is not None and bb[1] < (exp_cut_y0 - 4):
                    continue
                if not should_include_exercise_solutions(sol_target_ex, allowed_sol_kws):
                    continue
                skip, reason = should_ignore_image(img_rel, input_dir, img_rules, True)
                if not skip:
                    sol_target_ex["exp_blocks"].append(b)
                else:
                    ignored_images_log.append(f"{Path(img_rel).name}: {reason}")
                continue
            if mode == "questions":
                skip, reason = should_ignore_image(
                    img_rel, input_dir, img_rules, seen_first_question
                )
                if skip:
                    ignored_images_log.append(f"{Path(img_rel).name}: {reason}")
                elif active_q_num is not None:
                    has_img = any(it["kind"] == "image" for it in active_q_items)
                    has_txt = " ".join(str(it["val"]) for it in active_q_items if it["kind"] == "text")
                    has_opts = bool(NUM_OPT_TOKEN_RE.search(has_txt) or ALPHA_OPT_TOKEN_RE.search(has_txt))
                    img_item = _make_item("image", img_rel, b)
                    if pending_question_close and has_img and has_opts:
                        pending_next_images.append(img_item)
                    else:
                        active_q_items.append(img_item)
                elif seen_first_question:
                    pending_next_images.append(_make_item("image", img_rel, b))
            continue

        if btype not in ("text", "equation"):
            continue

        raw_txt = b.get("text") or ""
        had_end_code = btype == "text" and bool(QUESTION_END_CODE_RE.search(raw_txt))
        if btype == "text" and SCORECARD_TRIGGER_RE.search(raw_txt):
            flush_question()
            mode = "ignored"
            continue
        cleaned = clean_text_block(raw_txt, compiled_ignore, compiled_inline)
        if not cleaned:
            if had_end_code and mode == "questions" and active_q_num is not None:
                pending_question_close = True
            continue

        # Section & heading classification
        if btype == "text":
            heading_cand = clean_heading(cleaned)
            low_head = heading_cand.lower()

            if low_head in ignore_sections or any(low_head.startswith(s) for s in ignore_sections):
                flush_question()
                mode = "ignored"
                continue

            if ak_re.match(heading_cand):
                flush_question()
                mode = "answer_key"
                ak_target_ex = current_ex
                continue

            if exp_re.match(heading_cand):
                flush_question()
                mode = "explanations" if rules.get("include_explanations", True) else "ignored"
                sol_target_ex = current_ex
                exp_cut_page = b.get("page_idx")
                exp_cut_y0 = (b.get("bbox") or [0, 0, 0, 0])[1]
                continue

            if exercise_re.match(heading_cand):
                flush_question()
                existing_ex = next(
                    (ex for ex in exercises if ex["name"].lower() == heading_cand.lower()),
                    None,
                )
                is_trailing_solutions = mode == "explanations" or bool(
                    existing_ex and existing_ex["raw_questions"] and existing_ex["answer_key"]
                )
                if is_trailing_solutions:
                    mode = "explanations" if rules.get("include_explanations", True) else "ignored"
                    sol_target_ex = existing_ex or current_ex
                    exp_cut_page = b.get("page_idx")
                    exp_cut_y0 = (b.get("bbox") or [0, 0, 0, 0])[1]
                    continue

                mode = "questions"
                pending_next_images.clear()
                # Remove the initial default exercise if it never collected any questions
                if (
                    len(exercises) == 1
                    and not exercises[0]["raw_questions"]
                    and exercises[0]["name"] == chapter_title
                ):
                    exercises.clear()
                ensure_exercise(heading_cand)
                current_topic = None
                current_exam = None
                continue

            if mode == "explanations":
                if sol_target_ex is not None and should_include_exercise_solutions(sol_target_ex, allowed_sol_kws):
                    pg = b.get("page_idx")
                    bb = b.get("bbox") or [0, 0, 0, 0]
                    if not (exp_cut_page is not None and pg == exp_cut_page and exp_cut_y0 is not None and bb[1] < (exp_cut_y0 - 4)):
                        sol_target_ex["exp_blocks"].append({"type": "text", "text": cleaned})
                continue
            if mode == "ignored":
                continue

            if mode == "questions":
                is_all_caps_topic = (
                    len(heading_cand) >= 4
                    and len(heading_cand) <= 90
                    and heading_cand == heading_cand.upper()
                    and sum(1 for ch in heading_cand if ch.isalpha()) >= 4
                    and not Q_START_RE.match(cleaned)
                    and not QUESTION_END_CODE_RE.search(cleaned)
                    and not exam_re.match(heading_cand)
                    and not any(ch in heading_cand for ch in ("?", "=", "$", "\\", "(", ")"))
                    and not heading_cand.endswith((":", ":-", "."))
                )
                is_heading = (bool(b.get("text_level")) or is_all_caps_topic) and not Q_START_RE.match(cleaned)
                if (
                    is_heading
                    and active_q_num is not None
                    and not _active_q_has_four_options(active_q_items, doc_default_style)
                    and not re.match(r"^\d+\.(?:\d+|[A-Z])\b", heading_cand)
                    and low_head not in ignore_headings
                    and not exam_re.match(heading_cand)
                ):
                    is_heading = False
                if is_heading:
                    if low_head in ignore_headings or low_head == chapter_title.lower() or heading_cand in ("ALLEN", "PHYSICS", "CHEMISTRY", "BIOLOGY", "MATHEMATICS"):
                        continue
                    if exam_re.match(heading_cand):
                        flush_question()
                        current_exam = heading_cand
                        continue
                    flush_question()
                    clean_topic_title = re.sub(r"^NEET\s+Plus\s*\|\s*", "", heading_cand, flags=re.IGNORECASE).strip()
                    current_topic = clean_topic_title or heading_cand
                    continue

        if mode == "answer_key":
            process_answer_key_lines(cleaned.splitlines())
            continue

        if mode == "explanations":
            if sol_target_ex is not None and should_include_exercise_solutions(sol_target_ex, allowed_sol_kws):
                pg = b.get("page_idx")
                bb = b.get("bbox") or [0, 0, 0, 0]
                if not (exp_cut_page is not None and pg == exp_cut_page and exp_cut_y0 is not None and bb[1] < (exp_cut_y0 - 4)):
                    sol_target_ex["exp_blocks"].append({"type": btype, "text": cleaned})
            continue
        if mode != "questions":
            continue

        if btype == "text" and (b.get("bbox") or [0])[0] >= 940 and len(cleaned) <= 6:
            continue

        # Check for question start (handle multi-line text blocks)
        lines = cleaned.splitlines()
        line_buf: list[str] = []

        def flush_line_buf() -> None:
            nonlocal line_buf
            if line_buf and active_q_num is not None:
                active_q_items.append(_make_item(btype, "\n".join(line_buf), b))
            line_buf = []

        for line in lines:
            m_q = Q_START_RE.match(line) if btype == "text" else None
            last_num = active_q_num if active_q_num is not None else (
                current_ex["raw_questions"][-1]["q_num"]
                if current_ex["raw_questions"]
                else 0
            )
            if not m_q and btype == "text" and last_num > 0:
                # Handle OCR missing dot on question number like '27 Name of the author...'
                m_nodot = re.match(r"^\s*(\d{1,3})\s+([A-Z][a-zA-Z].*)$", line)
                if m_nodot and int(m_nodot.group(1)) in (last_num + 1, last_num + 2):
                    m_q = m_nodot

            if m_q:
                cand_num = int(m_q.group(1))
                if (
                    cand_num <= last_num
                    and active_q_num is not None
                    and _active_q_has_four_options(active_q_items, doc_default_style)
                ):
                    target_num = last_num + 1
                    s_cand, s_targ = str(cand_num), str(target_num)
                    if (
                        len(s_cand) == len(s_targ) >= 2
                        and sum(a != b for a, b in zip(s_cand, s_targ)) == 1
                        and (NUM_OPT_TOKEN_RE.search(cleaned) or ALPHA_OPT_TOKEN_RE.search(cleaned))
                    ):
                        cand_num = target_num
                # Ensure sequential question number (allows minor OCR jumps/skips, avoids bullets like "1.")
                is_seq = (1 <= cand_num <= 500) and (
                    (last_num == 0 and cand_num <= 5)
                    or (last_num < cand_num <= last_num + 12)
                )
                if is_seq:
                    flush_line_buf()
                    flush_question()
                    closed_by_page_ref = False
                    seen_first_question = True
                    active_q_num = cand_num
                    active_q_topic = current_topic
                    active_q_exam = current_exam
                    if pending_next_images:
                        for p_img in pending_next_images:
                            active_q_items.append(p_img)
                        pending_next_images.clear()
                    rest = (m_q.group(2) or "").strip()
                    if rest:
                        line_buf.append(rest)
                    continue
            elif (
                btype == "text"
                and active_q_num is not None
                and not line_buf
                and (
                    (doc_default_style in ("alpha", "alpha_lower") and re.match(r"^\s*\(a\)\s+", line))
                    or (doc_default_style == "numeric" and re.match(r"^\s*\(1\)\s+", line))
                )
                and _active_q_has_four_options(active_q_items, doc_default_style)
            ):
                # Previous question already finished all 4 options and OCR dropped next question stem/number
                prev_last = next(
                    (it for it in reversed(active_q_items) if it.get("bbox")),
                    None,
                )
                prev_num = active_q_num
                flush_question()
                seen_first_question = True
                active_q_num = prev_num + 1
                active_q_topic = current_topic
                active_q_exam = current_exam
                if prev_last is not None:
                    active_stem_gap = (
                        prev_last.get("page_idx"),
                        prev_last.get("bbox"),
                        b.get("page_idx"),
                        b.get("bbox"),
                    )
                line_buf.append(line)
                continue
            elif (
                btype == "text"
                and active_q_num is not None
                and pending_page_close
                and not NUM_OPT_TOKEN_RE.match(line)
                and not ALPHA_OPT_TOKEN_RE.match(line)
                and not re.search(r"\([a1]\)\s+", cleaned)
            ):
                flush_line_buf()
                flush_question()
                closed_by_page_ref = True
                continue
            elif (
                btype == "text"
                and (active_q_num is None or pending_question_close)
                and current_ex is not None
                and not NUM_OPT_TOKEN_RE.match(line)
                and not ALPHA_OPT_TOKEN_RE.match(line)
                and re.search(r"[A-Za-z]{3,}", line)
                and not closed_by_page_ref
            ):
                if active_q_num is not None and pending_question_close:
                    flush_line_buf()
                    flush_question()
                if active_q_num is None and current_ex["raw_questions"]:
                    # Recover questions whose leading number ("9.") was dropped by OCR after an end-code/exam boundary.
                    closed_by_page_ref = False
                    seen_first_question = True
                    active_q_num = current_ex["raw_questions"][-1]["q_num"] + 1
                    active_q_topic = current_topic
                    active_q_exam = current_exam
                    if pending_next_images:
                        for p_img in pending_next_images:
                            active_q_items.append(p_img)
                        pending_next_images.clear()
                    line_buf.append(line)
                    continue
            line_buf.append(line)

        flush_line_buf()
        had_page_close = (
            btype == "text"
            and active_q_num is not None
            and bool(re.search(r"\(Pages?\s*[\d,\s\-–]+\)\s*\.?\s*$", raw_txt, re.IGNORECASE))
            and _active_q_has_four_options(active_q_items, doc_default_style)
        )
        if had_page_close:
            pending_page_close = True
        elif had_end_code and active_q_num is not None:
            pending_question_close = True

    flush_question()

    # Build QUIZZY structure and copy kept images
    out_images_dir = output_dir / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_images_dir.mkdir(parents=True, exist_ok=True)
    used_images: set[str] = set()

    def register_img(img_ref: str | tuple[str, Path | None]) -> str:
        if isinstance(img_ref, tuple):
            img_rel, src_root = img_ref
        else:
            img_rel, src_root = img_ref, input_dir
        base_dir = src_root or input_dir
        src = base_dir / img_rel
        fname = src.name
        dest = out_images_dir / fname
        if src.is_file() and fname not in used_images:
            shutil.copy2(src, dest)
            used_images.add(fname)
        prefix = image_prefix.rstrip("/") + "/" if image_prefix else ""
        return f"{prefix}{fname}"

    external_solutions = (
        load_external_solutions(solutions_dir, rules)
        if solutions_dir and rules.get("include_explanations", True)
        else {}
    )

    quizzy_chapters: list[dict[str, Any]] = []
    warnings: list[str] = []
    total_questions = 0
    matched_solutions = 0
    repaired_questions = 0

    resolved_pdf = discover_source_pdf(input_dir, pdf_path)
    page_cache = PdfPageCache(resolved_pdf) if resolved_pdf is not None else None

    chap_rep = _normalize_repairs_entry(repairs or {}, chapter_title)
    if load_local_repairs:
        local_rep_path = output_dir / f"{slugify(chapter_title)}.repairs.json"
        if local_rep_path.is_file():
            local_raw = json.loads(local_rep_path.read_text(encoding="utf-8"))
            chap_rep = _merge_chapter_repairs(
                chap_rep, _normalize_repairs_entry(local_raw, chapter_title)
            )
    patch_map = {int(k): v for k, v in (chap_rep.get("patch_questions") or {}).items()}
    insert_list = list(chap_rep.get("insert_questions") or [])
    delete_set = {int(x) for x in (chap_rep.get("delete_questions") or [])}
    ak_patches = {int(k): int(v) for k, v in (chap_rep.get("answer_key_patches") or {}).items()}

    try:
        for ex in exercises:
            if not ex["raw_questions"]:
                continue
            explanations_map: dict[int, dict[str, Any]] = {}
            if rules.get("include_explanations", True) and should_include_exercise_solutions(ex, allowed_sol_kws):
                if ex["exp_blocks"]:
                    explanations_map.update(
                        parse_explanations_blocks(
                            ex["exp_blocks"],
                            compiled_ignore,
                            compiled_inline,
                            ignore_headings=ignore_headings,
                            source_dir=input_dir,
                        )
                    )
                for sol_ex_name, sol_map in external_solutions.items():
                    if sol_ex_name.lower() == ex["name"].lower() or (
                        "conceptual" in sol_ex_name.lower() and "conceptual" in ex["name"].lower()
                    ) or len(exercises) == 1:
                        explanations_map.update(sol_map)
            answer_key: dict[int, int] = dict(ex["answer_key"])
            if ak_patches:
                answer_key.update(ak_patches)

            # Group by topic preserving first-seen order
            topic_groups: dict[str, list[dict[str, Any]]] = {}
            raw_qs = ex["raw_questions"]

            def record_warnings(q_rec: dict[str, Any]) -> None:
                qn = q_rec["originalNumber"]
                if q_rec.get("correct") is None:
                    warnings.append(f"[{ex['name']}] Q.{qn}: Missing answer key match (defaulted to 0)")
                q_t = q_rec["type"]
                q_o_imgs = q_rec.get("optionImages")
                q_opts = q_rec.get("options") or []
                if q_t == "fill_blank":
                    warnings.append(
                        f"[{ex['name']}] Q.{qn}: Classified as fill_blank (missing all 4 options)"
                    )
                elif q_t == "mcq":
                    if q_o_imgs:
                        missing_opt_imgs = [i + 1 for i, im in enumerate(q_o_imgs) if not im]
                        if len(q_o_imgs) != 4 or missing_opt_imgs:
                            warnings.append(
                                f"[{ex['name']}] Q.{qn}: Missing option image(s) at slot(s) {missing_opt_imgs}"
                            )
                    elif len(q_opts) != 4:
                        warnings.append(
                            f"[{ex['name']}] Q.{qn}: Parsed {len(q_opts)} options instead of 4"
                        )
                    else:
                        empty_slots = [i + 1 for i, o in enumerate(q_opts) if not str(o).strip()]
                        if empty_slots:
                            warnings.append(
                                f"[{ex['name']}] Q.{qn}: Blank option text at slot(s) {empty_slots}"
                            )

            for qi, rq in enumerate(raw_qs):
                q_num = rq["q_num"]
                # Conflict guard: never delete a question that also has a repair patch in patch_map
                if q_num in delete_set and q_num not in patch_map:
                    repaired_questions += 1
                    continue
                next_q_hint = None
                if qi + 1 < len(raw_qs) and raw_qs[qi + 1]["items"]:
                    first_next = _as_rich_item(raw_qs[qi + 1]["items"][0])
                    if first_next.get("page_idx") is not None and first_next.get("bbox"):
                        next_q_hint = (first_next["page_idx"], first_next["bbox"])

                parsed = parse_question_parts(
                    rq["items"],
                    default_exam=rq["exam"],
                    option_style=rules.get("option_style", "auto"),
                    doc_default_style=doc_default_style,
                    q_num=q_num,
                    page_cache=page_cache,
                    next_q_hint=next_q_hint,
                    stem_gap_hint=rq.get("stem_gap_hint"),
                )
                if parsed.get("repaired"):
                    repaired_questions += 1

                stem_imgs = [register_img(im) for im in parsed["stem_images"]]
                opt_imgs = (
                    [register_img(im) if im else None for im in parsed["optionImages"]]
                    if parsed["optionImages"]
                    else None
                )

                exp_entry = explanations_map.get(q_num, {})
                exp_text = exp_entry.get("explanation", "")
                exp_imgs = [register_img(im) for im in exp_entry.get("images", [])]
                if exp_text or exp_imgs:
                    matched_solutions += 1

                correct_idx = answer_key.get(q_num)
                if correct_idx is None:
                    warnings.append(f"[{ex['name']}] Q.{q_num}: Missing answer key match (defaulted to 0)")
                    correct_idx = 0

                topic_name = rq["topic"]
                q_uuid = str(
                    uuid.uuid5(
                        UUID_NAMESPACE,
                        f"{chapter_title}::{ex['name']}::{q_num}::{parsed['question'][:80]}",
                    )
                )
                q_obj: dict[str, Any] = {
                    "id": q_uuid,
                    "originalNumber": q_num,
                    "originalOrder": q_num,
                    "type": parsed["type"],
                    "chapter": chapter_title,
                    "category": ex["name"],
                    "topic": topic_name,
                    "subtopic": topic_name,
                    "sub_category": topic_name,
                    "exam_name": parsed["exam_name"],
                    "question": parsed["question"],
                    "image_url": stem_imgs[0] if len(stem_imgs) == 1 else None,
                    "images": stem_imgs if len(stem_imgs) > 1 else None,
                    "options": parsed["options"],
                    "correct": correct_idx,
                    "answer": None,
                    "explanation": exp_text,
                }
                if opt_imgs:
                    q_obj["optionImages"] = opt_imgs
                if len(exp_imgs) == 1:
                    q_obj["explanation_image"] = exp_imgs[0]
                elif len(exp_imgs) > 1:
                    q_obj["explanation_images"] = exp_imgs

                if q_num in patch_map:
                    p_cfg = patch_map[q_num]
                    if "topic" in p_cfg:
                        topic_name = p_cfg["topic"]
                        q_obj["topic"] = topic_name
                        q_obj["subtopic"] = topic_name
                        q_obj["sub_category"] = topic_name
                    if "exam_name" in p_cfg:
                        q_obj["exam_name"] = p_cfg["exam_name"]
                    if "question" in p_cfg:
                        q_obj["question"] = p_cfg["question"]
                    if "options" in p_cfg:
                        q_obj["options"] = p_cfg["options"]
                        if len(p_cfg["options"]) == 4:
                            q_obj["type"] = "mcq"
                    if "type" in p_cfg:
                        q_obj["type"] = p_cfg["type"]
                    if "correct" in p_cfg and p_cfg["correct"] is not None:
                        q_obj["correct"] = int(p_cfg["correct"])
                    if "stem_images" in p_cfg:
                        p_imgs = [register_img(im) for im in (p_cfg["stem_images"] or [])]
                        q_obj["image_url"] = p_imgs[0] if len(p_imgs) == 1 else None
                        q_obj["images"] = p_imgs if len(p_imgs) > 1 else None
                    opt_img_patch = p_cfg.get("optionImages", "KEEP")
                    if opt_img_patch is None:
                        q_obj.pop("optionImages", None)
                    elif opt_img_patch != "KEEP" and isinstance(opt_img_patch, list):
                        q_obj["optionImages"] = [register_img(im) if im else None for im in opt_img_patch]
                    # Rule: full question+option image cards (`image_mcq`) must NOT show duplicate text/options
                    if q_obj.get("type") == "image_mcq" and (q_obj.get("image_url") or q_obj.get("images")):
                        q_obj["question"] = ""
                        q_obj["options"] = ["A", "B", "C", "D"]
                        q_obj.pop("optionImages", None)
                    if "explanation" in p_cfg and p_cfg["explanation"] is not None:
                        q_obj["explanation"] = str(p_cfg["explanation"])
                    if "explanation_images" in p_cfg:
                        ex_im_patch = p_cfg["explanation_images"]
                        q_obj.pop("explanation_image", None)
                        q_obj.pop("explanation_images", None)
                        if isinstance(ex_im_patch, list) and ex_im_patch:
                            reg_ex = [register_img(im) for im in ex_im_patch if im]
                            if len(reg_ex) == 1:
                                q_obj["explanation_image"] = reg_ex[0]
                            elif len(reg_ex) > 1:
                                q_obj["explanation_images"] = reg_ex
                    repaired_questions += 1

                record_warnings(q_obj)
                topic_groups.setdefault(topic_name, []).append(q_obj)
                total_questions += 1

            existing_nums = {
                rq["q_num"]
                for rq in raw_qs
                if not (rq["q_num"] in delete_set and rq["q_num"] not in patch_map)
            }
            for ins in insert_list:
                ins_num = int(ins["q_num"])
                if ins_num in existing_nums:
                    continue
                ins_topic = ins["topic"]
                ins_imgs = [register_img(im) for im in (ins.get("stem_images") or [])]
                ins_correct = answer_key.get(ins_num)
                if ins_correct is None and ins.get("correct") is not None:
                    ins_correct = int(ins["correct"])
                if ins_correct is None:
                    warnings.append(f"[{ex['name']}] Q.{ins_num}: Missing answer key match (defaulted to 0)")
                    ins_correct = 0
                ins_exp = explanations_map.get(ins_num, {})
                ins_uuid = str(
                    uuid.uuid5(
                        UUID_NAMESPACE,
                        f"{chapter_title}::{ex['name']}::{ins_num}::{ins['question'][:80]}",
                    )
                )
                ins_obj: dict[str, Any] = {
                    "id": ins_uuid,
                    "originalNumber": ins_num,
                    "originalOrder": ins_num,
                    "type": "mcq" if len(ins.get("options") or []) == 4 else "fill_blank",
                    "chapter": chapter_title,
                    "category": ex["name"],
                    "topic": ins_topic,
                    "subtopic": ins_topic,
                    "sub_category": ins_topic,
                    "exam_name": ins.get("exam_name"),
                    "question": ins["question"],
                    "image_url": ins_imgs[0] if len(ins_imgs) == 1 else None,
                    "images": ins_imgs if len(ins_imgs) > 1 else None,
                    "options": ins.get("options") or [],
                    "correct": ins_correct,
                    "answer": None,
                    "explanation": ins_exp.get("explanation", ""),
                }
                record_warnings(ins_obj)
                topic_groups.setdefault(ins_topic, []).append(ins_obj)
                existing_nums.add(ins_num)
                repaired_questions += 1
                total_questions += 1

            for t_qs in topic_groups.values():
                t_qs.sort(key=lambda item: int(item["originalNumber"]))

            quizzy_chapters.append(
                {
                    "id": slugify(ex["name"]),
                    "name": ex["name"],
                    "icon": ex["icon"],
                    "topics": [
                        {"topic": t_name, "questions": qs}
                        for t_name, qs in topic_groups.items()
                    ],
                }
            )
    finally:
        if page_cache is not None:
            page_cache.close()

    quizzy_json = {
        "id": slugify(chapter_title),
        "name": chapter_title,
        "displayName": chapter_title,
        "description": f"{chapter_title} · {total_questions} Questions",
        "duration": max(15, total_questions),
        "marking": rules.get("marking", {"correct": 4, "incorrect": -1}),
        "chapters": quizzy_chapters,
    }

    json_path = output_dir / f"{slugify(chapter_title)}.json"
    json_path.write_text(
        json.dumps(quizzy_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"[JSON OK] {json_path.name}: {len(quizzy_chapters)} chapter(s), "
        f"{total_questions} question(s), {matched_solutions} explanation(s), "
        f"{repaired_questions} PDF-repaired, {len(used_images)} image(s), "
        f"{len(ignored_images_log)} noise image(s) ignored"
    )
    if warnings:
        print(f"[REVIEW FLAGS] {len(warnings)} item(s) to check:")
        for w in warnings[:20]:
            print("  -", w)
        if len(warnings) > 20:
            print(f"  ... and {len(warnings) - 20} more")

    return json_path, quizzy_json, warnings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MinerU output folder into QUIZZY JSON (+ optional ignore rules)."
    )
    parser.add_argument(
        "input_dir",
        help="MinerU extracted directory containing *_content_list.json and images/.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Destination folder for QUIZZY JSON, images/, and HTML (default: ./output_quizzy/<name>).",
    )
    parser.add_argument(
        "--rules",
        default=str(Path(__file__).resolve().parent / "rules.json"),
        help="Path to JSON rules file (default: ./rules.json).",
    )
    parser.add_argument(
        "--repairs",
        default=str(Path(__file__).resolve().parent / "repairs.json"),
        help="Optional per-chapter JSON overrides/insertions for OCR drops (default: ./repairs.json).",
    )
    parser.add_argument(
        "--no-repairs",
        action="store_true",
        help="Disable global and chapter-local repairs JSON files (useful for baseline audit testing).",
    )
    parser.add_argument("--chapter", default=None, help="Override chapter title.")
    parser.add_argument(
        "--image-prefix",
        default="images/",
        help="Relative prefix placed before image filenames in JSON (default: images/).",
    )
    parser.add_argument(
        "--ignore-section",
        action="append",
        default=[],
        help="Section heading to ignore (repeatable), e.g. --ignore-section 'Hints & Explanations'.",
    )
    parser.add_argument(
        "--ignore-regex",
        action="append",
        default=[],
        help="Extra text regex to ignore (repeatable).",
    )
    parser.add_argument(
        "--ignore-image",
        action="append",
        default=[],
        help="Specific image filename to ignore (repeatable).",
    )
    parser.add_argument(
        "--no-explanations",
        action="store_true",
        help="Skip parsing Hints & Explanations.",
    )
    parser.add_argument(
        "--solutions-dir",
        default=None,
        help="Optional MinerU extracted solution directory to merge explanations from.",
    )
    parser.add_argument(
        "--pdf",
        default=None,
        help="Optional original PDF path for zero-token layout/text reconciliation (auto-detects *_origin.pdf).",
    )
    parser.add_argument(
        "--solution-exercises",
        default=None,
        help="Comma-separated exercise keywords to attach solutions to (default: conceptual; use 'all' for all).",
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Skip generating standalone Question Cafe HTML preview.",
    )
    parser.add_argument(
        "--no-embed-images",
        action="store_true",
        help="Keep relative image paths in HTML instead of embedding base64 images.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    input_dir = Path(args.input_dir).resolve()

    rules = dict(DEFAULT_RULES)
    rules_path = Path(args.rules)
    if rules_path.is_file():
        rules = deep_merge_rules(rules, json.loads(rules_path.read_text(encoding="utf-8")))

    if args.ignore_section:
        rules["ignore_sections"] = list(rules.get("ignore_sections", [])) + args.ignore_section
    if args.ignore_regex:
        rules["ignore_text_regex"] = list(rules.get("ignore_text_regex", [])) + args.ignore_regex
    if args.ignore_image:
        img_cfg = dict(rules.get("ignore_images", {}))
        img_cfg["blacklist_filenames"] = list(img_cfg.get("blacklist_filenames", [])) + args.ignore_image
        rules["ignore_images"] = img_cfg
    if args.no_explanations:
        rules["include_explanations"] = False
    if args.solution_exercises:
        rules["solution_exercises"] = [
            s.strip() for s in args.solution_exercises.split(",") if s.strip()
        ]

    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (script_dir / "output_quizzy" / input_dir.name)
    )
    sol_dir = Path(args.solutions_dir).resolve() if args.solutions_dir else None
    pdf_path = Path(args.pdf).resolve() if args.pdf else None

    repairs_data: dict[str, Any] = {}
    if not args.no_repairs:
        repairs_path = Path(args.repairs)
        if repairs_path.is_file():
            repairs_data = {
                k.lower(): v for k, v in json.loads(repairs_path.read_text(encoding="utf-8")).items()
            }

    json_path, quizzy_json, _warnings = convert_mineru_dir(
        input_dir=input_dir,
        output_dir=out_dir,
        rules=rules,
        chapter_override=args.chapter,
        image_prefix=args.image_prefix,
        solutions_dir=sol_dir,
        pdf_path=pdf_path,
        repairs=repairs_data,
        load_local_repairs=not args.no_repairs,
    )

    if not args.no_html:
        try:
            from render_quizzy_html import write_question_cafe_html

            html_path = out_dir / f"{json_path.stem}.html"
            write_question_cafe_html(
                quizzy_json,
                html_path,
                asset_base_dir=out_dir,
                embed_images=not args.no_embed_images,
            )
            print(f"[HTML OK] Question Cafe viewer -> {html_path}")
        except ImportError:
            print("[INFO] render_quizzy_html.py not found yet; skipped HTML generation.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
