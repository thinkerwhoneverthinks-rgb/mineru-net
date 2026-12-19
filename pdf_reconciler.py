"""Zero-token PDF cross-checking and layout reconciliation for MinerU outputs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import fitz

_RAPID_OCR_INSTANCE: Any = None
_RAPID_OCR_TRIED = False


def _get_rapidocr() -> Any:
    """Lazily initialize offline RapidOCR engine for scanned-page fallback (0 LLM tokens)."""
    global _RAPID_OCR_INSTANCE, _RAPID_OCR_TRIED
    if not _RAPID_OCR_TRIED:
        _RAPID_OCR_TRIED = True
        import os

        if os.environ.get("SKIP_RAPIDOCR", "").strip().lower() in ("1", "true", "yes"):
            _RAPID_OCR_INSTANCE = None
            return None
        try:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID_OCR_INSTANCE = RapidOCR(use_angle_cls=False)
        except Exception:
            _RAPID_OCR_INSTANCE = None
    return _RAPID_OCR_INSTANCE

OPT_NUM_MAP: dict[str, int] = {"1": 0, "2": 1, "3": 2, "4": 3}
OPT_ALPHA_MAP: dict[str, int] = {"a": 0, "b": 1, "c": 2, "d": 3}

CODE_OR_META_LINE_RE = re.compile(
    r"^(?:[A-Z]{2}\d{3,}|NL\d{3,}|KN\d{3,}|ALLEN®?|Pre-Medical.*|Session\s*:.*|Z:\\.*|Page\s+\d+|E|\d{1,3})$",
    re.IGNORECASE,
)
ANSWER_KEY_LINE_RE = re.compile(r"^ANSWER\s+KEY\b", re.IGNORECASE)
NEXT_Q_LINE_RE = re.compile(r"^\s*(\d{1,3})\.(?:\s|$)")

# Font glyph translations seen in Allen/Indian test-prep PDFs encoded with SymbolMT
SYMBOL_CHAR_MAP: dict[str, str] = {
    "a": "α",
    "b": "β",
    "g": "γ",
    "d": "δ",
    "D": "Δ",
    "e": "ε",
    "q": "θ",
    "Q": "Θ",
    "l": "λ",
    "L": "Λ",
    "m": "µ",
    "p": "π",
    "r": "ρ",
    "s": "σ",
    "S": "Σ",
    "t": "τ",
    "f": "φ",
    "j": "φ",
    "w": "ω",
    "W": "Ω",
    "£": "≤",
    "³": "≥",
    "¹": "≠",
    "»": "≈",
    "¥": "∞",
    "´": "×",
    "¸": "÷",
    "±": "±",
    "°": "°",
    "®": "→",
    "-": "-",
}
PAREN_ART_CHARS = set("æçèö÷øéêëúûü")


def discover_source_pdf(input_dir: Path, pdf_override: Path | None = None) -> Path | None:
    """Locate the original PDF associated with a MinerU output folder."""
    if pdf_override is not None and pdf_override.is_file():
        return pdf_override

    origin_pdfs = sorted(input_dir.glob("*_origin.pdf"))
    if origin_pdfs:
        return origin_pdfs[0]

    for parent in (input_dir.parent, input_dir.parent.parent):
        cand = parent / f"{input_dir.name}.pdf"
        if cand.is_file():
            return cand
    return None


def _clean_pdf_line_spans(line: dict[str, Any]) -> tuple[str, bool]:
    """Flatten one PyMuPDF dict line into text and detect stacked paren-art math."""
    parts: list[str] = []
    has_paren_art = False
    for span in line.get("spans") or []:
        txt = span.get("text") or ""
        if not txt:
            continue
        font = (span.get("font") or "").lower()
        if "mt-extra" in font:
            # Floating vector arrows ("r") sit on separate offset spans; skip raw glyph noise
            if txt.strip() in {"r", "ˆ", "^"}:
                continue
        if "symbol" in font:
            converted: list[str] = []
            for ch in txt:
                if ch in PAREN_ART_CHARS:
                    has_paren_art = True
                    continue
                converted.append(SYMBOL_CHAR_MAP.get(ch, ch))
            txt = "".join(converted)
        parts.append(txt)
    joined = re.sub(r"\s+", " ", "".join(parts)).strip()
    return joined, has_paren_art


def _split_inline_options(
    text: str,
    bbox: list[float],
    has_paren_art: bool,
    opt_style: str,
) -> list[dict[str, Any]]:
    """Split a single horizontal line containing multiple options like '(1) 60 m (2) 25 m'."""
    if opt_style == "num":
        token_pat = r"\(([1-4])\)"
    elif opt_style == "alpha":
        token_pat = r"\(([a-dA-D])\)"
    else:
        token_pat = r"\(([1-4a-dA-D])\)"

    # Require marker at start or preceded by whitespace, and exclude matches inside Fig./Case/words
    anchor_re = re.compile(rf"(?:^|\s){token_pat}(?=\s|$|[^A-Za-z0-9\)])")
    matches = [m for m in anchor_re.finditer(text)]
    if not matches:
        return [{"text": text, "bbox": bbox, "has_paren_art": has_paren_art}]

    # Filter out false positives like 'Fig. (1)' or 'Case (a)'
    valid_matches: list[re.Match[str]] = []
    for m in matches:
        prefix_ctx = text[max(0, m.start() - 10) : m.start()].lower()
        if re.search(r"\b(?:fig\.?|case|part)\s*$", prefix_ctx):
            continue
        valid_matches.append(m)

    if len(valid_matches) <= 1:
        return [{"text": text, "bbox": bbox, "has_paren_art": has_paren_art}]

    total_len = max(1, len(text))
    x0, y0, x1, y1 = bbox
    width = x1 - x0
    segments: list[dict[str, Any]] = []

    leading = text[: valid_matches[0].start()].strip()
    if leading:
        frac_end = valid_matches[0].start() / total_len
        segments.append(
            {
                "text": leading,
                "bbox": [x0, y0, round(x0 + width * frac_end, 1), y1],
                "has_paren_art": has_paren_art,
            }
        )

    for idx, m in enumerate(valid_matches):
        seg_start = m.start() + (1 if text[m.start()].isspace() else 0)
        seg_end = valid_matches[idx + 1].start() if idx + 1 < len(valid_matches) else len(text)
        seg_text = text[seg_start:seg_end].strip()
        if not seg_text:
            continue
        fx0 = seg_start / total_len
        fx1 = seg_end / total_len
        segments.append(
            {
                "text": seg_text,
                "bbox": [round(x0 + width * fx0, 1), y0, round(x0 + width * fx1, 1), y1],
                "has_paren_art": has_paren_art,
            }
        )
    return segments


class PdfPageCache:
    """Lazy cache of normalized PDF horizontal text segments (0..1000 coordinates)."""

    def __init__(self, pdf_path: Path) -> None:
        self.pdf_path = pdf_path
        self._doc: fitz.Document | None = fitz.open(pdf_path)
        self._pages: dict[int, list[dict[str, Any]]] = {}
        self._stop_lines: dict[int, list[dict[str, Any]]] = {}

    def close(self) -> None:
        self._pages.clear()
        self._stop_lines.clear()
        if self._doc is not None:
            self._doc.close()
            self._doc = None
            try:
                fitz.TOOLS.store_shrink(100)
            except Exception:
                pass

    def get_page_segments(self, page_idx: int) -> list[dict[str, Any]]:
        if page_idx in self._pages:
            return self._pages[page_idx]
        if self._doc is None or page_idx < 0 or page_idx >= len(self._doc):
            self._pages[page_idx] = []
            self._stop_lines[page_idx] = []
            return []

        page = self._doc[page_idx]
        w = float(page.rect.width) or 1.0
        h = float(page.rect.height) or 1.0
        raw_lines: list[dict[str, Any]] = []
        stop_lines: list[dict[str, Any]] = []

        text_dict = page.get_text("dict")
        for blk in text_dict.get("blocks") or []:
            if blk.get("type") != 0:
                continue
            for line in blk.get("lines") or []:
                # Skip vertical/rotated axis labels (normal horizontal text has dir ~= (1, 0))
                ldir = line.get("dir") or (1.0, 0.0)
                if abs(ldir[0]) < 0.9:
                    continue
                bx = line.get("bbox") or [0, 0, 0, 0]
                norm_bbox = [
                    round(bx[0] / w * 1000.0, 1),
                    round(bx[1] / h * 1000.0, 1),
                    round(bx[2] / w * 1000.0, 1),
                    round(bx[3] / h * 1000.0, 1),
                ]
                cleaned, has_art = _clean_pdf_line_spans(line)
                if not cleaned and not has_art:
                    continue
                if cleaned and (
                    re.match(r"^(?:[A-Z]{2}\d{3,}|NL\d{3,}|KN\d{3,})$", cleaned)
                    or ANSWER_KEY_LINE_RE.match(cleaned)
                    or NEXT_Q_LINE_RE.match(cleaned)
                ):
                    stop_lines.append({"text": cleaned, "bbox": norm_bbox})
                if CODE_OR_META_LINE_RE.match(cleaned) and not re.match(r"^\d{1,3}$", cleaned):
                    continue
                raw_lines.append(
                    {
                        "text": cleaned,
                        "bbox": norm_bbox,
                        "has_paren_art": has_art,
                    }
                )

        raw_lines.sort(key=lambda it: (round(it["bbox"][1] / 5.0), it["bbox"][0]))
        self._pages[page_idx] = raw_lines
        self._stop_lines[page_idx] = stop_lines
        return raw_lines

    def get_page_stop_lines(self, page_idx: int) -> list[dict[str, Any]]:
        if page_idx not in self._stop_lines:
            self.get_page_segments(page_idx)
        return self._stop_lines.get(page_idx, [])

    def page_has_text(self, page_idx: int) -> bool:
        segs = self.get_page_segments(page_idx)
        alpha_chars = sum(sum(1 for ch in s["text"] if ch.isalpha()) for s in segs)
        return alpha_chars >= 40


def infer_column_bounds(bboxes: list[list[float]]) -> tuple[float, float]:
    """Infer left/right/full column x-interval in 0..1000 space from item bboxes."""
    if not bboxes:
        return (0.0, 1000.0)
    x0 = min(b[0] for b in bboxes)
    x1 = max(b[2] for b in bboxes)
    if x0 < 470 and x1 > 530:
        return (0.0, 1000.0)
    if x1 <= 515:
        return (0.0, 505.0)
    if x0 >= 485:
        return (495.0, 1000.0)
    return (0.0, 1000.0)


def _find_question_y_end(
    page_cache: PdfPageCache,
    page_idx: int,
    q_num: int,
    col_x0: float,
    col_x1: float,
    y_start: float,
    default_y_end: float,
) -> float:
    """Clamp question bottom boundary using cached end-codes or next question number in PDF."""
    y_end = default_y_end
    for item in page_cache.get_page_stop_lines(page_idx):
        nx0, ny0, nx1, _ = item["bbox"]
        cx = (nx0 + nx1) / 2.0
        if not (col_x0 <= cx <= col_x1) or ny0 <= y_start + 15:
            continue
        txt = item["text"]
        if re.match(r"^(?:[A-Z]{2}\d{3,}|NL\d{3,}|KN\d{3,})$", txt):
            y_end = min(y_end, ny0)
            continue
        if ANSWER_KEY_LINE_RE.match(txt):
            y_end = min(y_end, ny0 - 2)
            continue
        m_nq = NEXT_Q_LINE_RE.match(txt)
        if m_nq:
            cand = int(m_nq.group(1))
            if nx0 <= col_x0 + 55 and q_num < cand <= q_num + 5:
                y_end = min(y_end, ny0 - 2)
    return max(y_start + 20.0, y_end)


def _extract_region_option_anchors(
    page_cache: PdfPageCache,
    page_idx: int,
    region: tuple[float, float, float, float],
    opt_style: str,
    stem_y_hint: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Return (anchors, region_segments, detected_style) from PDF lines inside region."""
    x_lo, y_lo, x_hi, y_hi = region
    raw_segs = page_cache.get_page_segments(page_idx)

    region_segs: list[dict[str, Any]] = []
    for seg in raw_segs:
        bx = seg["bbox"]
        cx = (bx[0] + bx[2]) / 2.0
        cy = (bx[1] + bx[3]) / 2.0
        if not (x_lo <= cx <= x_hi and y_lo <= cy <= y_hi):
            continue
        split_list = _split_inline_options(seg["text"], bx, seg["has_paren_art"], opt_style)
        region_segs.extend(split_list)

    def scan_style(style_name: str) -> list[dict[str, Any]]:
        tok_map = OPT_NUM_MAP if style_name == "num" else OPT_ALPHA_MAP
        pat = (
            re.compile(r"^\(([1-4])\)(?:\s+(.*)|$)")
            if style_name == "num"
            else re.compile(r"^\(([a-dA-D])\)(?:\s+(.*)|$)")
        )
        found: list[dict[str, Any]] = []
        seen_idx: set[int] = set()
        for seg in region_segs:
            if seg["bbox"][1] < stem_y_hint - 8:
                continue
            m = pat.match(seg["text"])
            if not m:
                continue
            idx = tok_map[m.group(1).lower()]
            # Keep first occurrence of each option index in reading order
            if idx in seen_idx:
                continue
            seen_idx.add(idx)
            found.append(
                {
                    "opt_idx": idx,
                    "bbox": seg["bbox"],
                    "inline_text": (m.group(2) or "").strip(),
                    "has_paren_art": seg["has_paren_art"],
                }
            )
        return found

    if opt_style in ("num", "numeric"):
        anchors = scan_style("num")
        return anchors, region_segs, "num"
    if opt_style == "alpha":
        anchors = scan_style("alpha")
        return anchors, region_segs, "alpha"

    anchors_num = scan_style("num")
    anchors_alpha = scan_style("alpha")
    if len(anchors_num) >= len(anchors_alpha) and len(anchors_num) >= 2:
        return anchors_num, region_segs, "num"
    if len(anchors_alpha) >= 2:
        return anchors_alpha, region_segs, "alpha"
    return anchors_num, region_segs, "num"


def _assign_anchor_boxes(
    anchors: list[dict[str, Any]],
    col_x0: float,
    col_x1: float,
    y_end: float,
) -> dict[int, tuple[float, float, float, float]]:
    """Build 2D bounding rectangles [x0, y0, x1, y1] for each option index."""
    if not anchors:
        return {}
    sorted_a = sorted(anchors, key=lambda a: (a["bbox"][1], a["bbox"][0]))
    rows: list[list[dict[str, Any]]] = []
    for a in sorted_a:
        if rows and abs(a["bbox"][1] - rows[-1][0]["bbox"][1]) <= 14.0:
            rows[-1].append(a)
        else:
            rows.append([a])

    boxes: dict[int, tuple[float, float, float, float]] = {}
    for r_idx, row in enumerate(rows):
        row.sort(key=lambda a: a["bbox"][0])
        row_y0 = min(a["bbox"][1] for a in row) - 6.0
        if r_idx + 1 < len(rows):
            row_y1 = min(a["bbox"][1] for a in rows[r_idx + 1]) - 6.0
        else:
            row_y1 = y_end
        for c_idx, a in enumerate(row):
            bx0 = max(col_x0, a["bbox"][0] - 6.0) if c_idx > 0 else col_x0
            bx1 = (row[c_idx + 1]["bbox"][0] - 6.0) if c_idx + 1 < len(row) else col_x1
            boxes[a["opt_idx"]] = (bx0, row_y0, bx1, row_y1)
    return boxes


def _point_to_box_dist(px: float, py: float, bbox: list[float]) -> float:
    dx = max(bbox[0] - px, 0.0, px - bbox[2])
    dy = max(bbox[1] - py, 0.0, py - bbox[3])
    return (dx * dx + dy * dy) ** 0.5


def reconcile_question_with_pdf(
    page_cache: PdfPageCache | None,
    q_num: int,
    rich_items: list[dict[str, Any]],
    next_q_hint: tuple[int, list[float]] | None,
    doc_default_style: str,
    stem_images: list[dict[str, Any]],
    option_images_map: dict[int, dict[str, Any]],
    trailing_images: list[dict[str, Any]],
    options_map: dict[int, str],
    unassigned_eqs: list[dict[str, Any]],
    all_opt_re: re.Pattern[str],
) -> dict[str, Any]:
    """Use local PDF layout/text spans to fix missing/shifted options and option images."""
    result = {
        "stem_images": list(stem_images),
        "option_images_map": dict(option_images_map),
        "trailing_images": list(trailing_images),
        "options_map": dict(options_map),
        "unassigned_eqs": list(unassigned_eqs),
        "promoted_eq_vals": [],
        "repaired": False,
        "repair_notes": [],
    }
    if page_cache is None:
        return result

    bboxes_with_page = [
        (it.get("page_idx"), it.get("bbox"))
        for it in rich_items
        if it.get("page_idx") is not None and isinstance(it.get("bbox"), list) and len(it["bbox"]) == 4
    ]
    if not bboxes_with_page:
        return result

    primary_page = bboxes_with_page[0][0]
    page_bboxes = [bx for pg, bx in bboxes_with_page if pg == primary_page]
    has_missing_text_opt = len(result["options_map"]) < 4 or any(
        not result["options_map"].get(i, "").strip() for i in range(4)
    )
    all_imgs_pre = result["stem_images"] + [
        result["option_images_map"][k] for k in sorted(result["option_images_map"])
    ] + result["trailing_images"]

    if not page_cache.page_has_text(primary_page):
        if (
            has_missing_text_opt
            and not result["option_images_map"]
            and len(all_imgs_pre) < 4
            and page_cache._doc is not None
        ):
            _recover_scanned_options_with_ocr(
                page_cache._doc[primary_page],
                page_bboxes,
                next_q_hint[1] if (next_q_hint and next_q_hint[0] == primary_page) else None,
                doc_default_style,
                result,
                rich_items=rich_items,
            )
        return result

    col_x0, col_x1 = infer_column_bounds(page_bboxes)
    y_start = min(b[1] for b in page_bboxes) - 5.0
    default_y_end = 935.0
    if next_q_hint and next_q_hint[0] == primary_page and next_q_hint[1]:
        nb = next_q_hint[1]
        ncx = (nb[0] + nb[2]) / 2.0
        if col_x0 <= ncx <= col_x1 and nb[1] > y_start:
            default_y_end = min(default_y_end, nb[1] - 2.0)

    y_end = _find_question_y_end(page_cache, primary_page, q_num, col_x0, col_x1, y_start, default_y_end)

    # Estimate bottom of stem text to avoid matching (1)/(a) mentioned inside stem prose
    stem_text_bottom = y_start + 15.0
    for it in rich_items:
        if it.get("page_idx") == primary_page and it.get("kind") == "text" and it.get("bbox"):
            txt_s = str(it.get("val") or "")
            if not all_opt_re.search(txt_s):
                stem_text_bottom = max(stem_text_bottom, it["bbox"][3])
            else:
                break

    anchors, region_segs, _style = _extract_region_option_anchors(
        page_cache,
        primary_page,
        (col_x0, y_start, col_x1, y_end),
        doc_default_style,
        stem_y_hint=max(y_start + 10.0, stem_text_bottom - 16.0),
    )
    if len(anchors) < 2 and col_x1 <= 515.0 and y_end >= 870.0:
        # Handle page-bottom left-column stem wrapping into top of right column on same page
        rx0, ry0, rx1, ry1 = 495.0, 65.0, 1000.0, 260.0
        r_anchors, r_segs, _ = _extract_region_option_anchors(
            page_cache, primary_page, (rx0, ry0, rx1, ry1), doc_default_style, stem_y_hint=ry0
        )
        if len(r_anchors) >= 2:
            col_x0, col_x1, y_start, y_end = rx0, rx1, ry0, ry1
            anchors, region_segs = r_anchors, r_segs

    if len(anchors) < 2:
        return result

    all_imgs = result["stem_images"] + [
        result["option_images_map"][k] for k in sorted(result["option_images_map"])
    ] + result["trailing_images"]
    page_imgs = [im for im in all_imgs if im.get("page_idx") == primary_page and im.get("bbox")]

    def _inside_any_image(sb: list[float], pad: float = 2.0) -> bool:
        scx = (sb[0] + sb[2]) / 2.0
        scy = (sb[1] + sb[3]) / 2.0
        for im in page_imgs:
            ib = im["bbox"]
            if (ib[0] - pad) <= scx <= (ib[2] + pad) and (ib[1] - pad) <= scy <= (ib[3] + pad):
                return True
        return False

    anchor_boxes = _assign_anchor_boxes(anchors, col_x0, col_x1, y_end)
    first_anchor_y = min(a["bbox"][1] for a in anchors)

    # Collect text inside each PDF anchor box, ignoring axis/graph labels inside cropped image boxes
    pdf_slot_texts: dict[int, str] = {}
    pdf_clean_prefixes: dict[int, str] = {}
    pdf_slot_has_art: dict[int, bool] = {}
    for a in anchors:
        idx = a["opt_idx"]
        box = anchor_boxes[idx]
        slot_chunks: list[str] = []
        clean_prefix_chunks: list[str] = []
        has_art = a["has_paren_art"]
        seen_art_in_slot = has_art
        if a["inline_text"]:
            slot_chunks.append(a["inline_text"])
            if not a["has_paren_art"]:
                clean_prefix_chunks.append(a["inline_text"])
        for seg in region_segs:
            sb = seg["bbox"]
            if sb == a["bbox"] or _inside_any_image(sb):
                continue
            cx = (sb[0] + sb[2]) / 2.0
            cy = (sb[1] + sb[3]) / 2.0
            if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
                if seg["has_paren_art"]:
                    has_art = True
                    seen_art_in_slot = True
                # Skip leading duplicate (k) if already in inline_text
                t = seg["text"]
                if not t or re.match(r"^\([1-4a-dA-D]\)$", t):
                    continue
                if re.match(r"^\([1-4a-dA-D]\)\s+", t):
                    t = re.sub(r"^\([1-4a-dA-D]\)\s+", "", t).strip()
                if t:
                    slot_chunks.append(t)
                    if not seen_art_in_slot:
                        clean_prefix_chunks.append(t)
        pdf_slot_texts[idx] = re.sub(r"\s+", " ", " ".join(slot_chunks)).strip()
        pdf_clean_prefixes[idx] = re.sub(r"\s+", " ", " ".join(clean_prefix_chunks)).strip()
        pdf_slot_has_art[idx] = has_art

    # Heuristic: distinguish image-option questions (no real text outside graph bboxes)
    non_axis_text_slots = sum(
        1 for idx, t in pdf_slot_texts.items() if t and len(re.sub(r"[^A-Za-z0-9]", "", t)) >= 1
    )

    has_missing_text_opt = len(result["options_map"]) < 4 or any(
        not result["options_map"].get(i, "").strip() for i in range(4)
    )
    has_multiline_opt = any("\n" in str(v) for v in result["options_map"].values())

    # Case 1: Image-option matching via PDF (1)..(4) label coordinates (e.g., Q85, Q97, Q106)
    if (
        len(anchors) == 4
        and len(page_imgs) >= 4
        and not result["options_map"]
        and non_axis_text_slots <= 1
    ):
        stem_imgs_fixed: list[dict[str, Any]] = []
        cand_imgs: list[dict[str, Any]] = []
        for im in page_imgs:
            ib = im["bbox"]
            # A diagram strictly above all 4 (1)..(4) anchors belongs to the stem
            if ib[3] <= first_anchor_y - 10.0 and len(page_imgs) >= 5:
                stem_imgs_fixed.append(im)
            else:
                cand_imgs.append(im)

        if len(cand_imgs) > 4:
            # Keep the 4 diagrams closest to the anchors; extra top diagrams stay in stem
            cand_imgs.sort(key=lambda im: im["bbox"][1])
            stem_imgs_fixed.extend(cand_imgs[:-4])
            cand_imgs = cand_imgs[-4:]

        if len(cand_imgs) == 4:
            # Find optimal 1-to-1 anchor <-> image matching (24 permutations = instant & exact)
            import itertools

            best_perm: tuple[int, ...] | None = None
            best_cost = float("inf")
            anchor_by_idx = {a["opt_idx"]: a for a in anchors}
            for perm in itertools.permutations(range(4)):
                cost = 0.0
                for opt_i, img_pos in enumerate(perm):
                    a_bx = anchor_by_idx[opt_i]["bbox"]
                    ax = (a_bx[0] + a_bx[2]) / 2.0
                    ay = (a_bx[1] + a_bx[3]) / 2.0
                    cost += _point_to_box_dist(ax, ay, cand_imgs[img_pos]["bbox"])
                if cost < best_cost:
                    best_cost = cost
                    best_perm = perm
            if best_perm is not None:
                # Preserve any images from other pages as stem images
                other_imgs = [im for im in all_imgs if im not in page_imgs]
                result["stem_images"] = other_imgs + stem_imgs_fixed
                result["option_images_map"] = {
                    opt_i: cand_imgs[img_pos] for opt_i, img_pos in enumerate(best_perm)
                }
                result["trailing_images"] = []
                result["repaired"] = True
                result["repair_notes"].append("pdf_option_image_alignment")
                return result

    # Case 2: Re-align unassigned equations / fix mis-slotted options / strip diagram label bleed
    if len(anchors) >= 3 and (result["unassigned_eqs"] or has_missing_text_opt or has_multiline_opt):
        # First assign any unassigned_eqs to exact PDF anchor box by coordinate
        still_unassigned: list[dict[str, Any]] = []
        for eq in result["unassigned_eqs"]:
            eb = eq.get("bbox")
            if eq.get("page_idx") == primary_page and isinstance(eb, list) and len(eb) == 4:
                ecx = (eb[0] + eb[2]) / 2.0
                ecy = (eb[1] + eb[3]) / 2.0
                matched_idx = None
                for idx, box in anchor_boxes.items():
                    if box[0] <= ecx <= box[2] and box[1] <= ecy <= box[3]:
                        matched_idx = idx
                        break
                if matched_idx is not None:
                    prev = result["options_map"].get(matched_idx, "").strip()
                    val = str(eq.get("val") or "").strip()
                    result["options_map"][matched_idx] = (prev + " " + val).strip() if prev else val
                    result["promoted_eq_vals"].append(val)
                    result["repaired"] = True
                    continue
            still_unassigned.append(eq)
        result["unassigned_eqs"] = still_unassigned

        # Check if an earlier MinerU text line with missing prefix got appended onto a wrong slot
        # (e.g. NLM Ex-II Q17 where (3)'s continuation 'with the vertical is sin^-1(a/g)' glued onto (2))
        if has_missing_text_opt:
            reassigned_from_items: dict[int, list[str]] = {}
            for it in rich_items:
                if it.get("page_idx") != primary_page or it.get("kind") not in ("text", "equation"):
                    continue
                bx = it.get("bbox")
                if not isinstance(bx, list) or len(bx) != 4:
                    continue
                cy = (bx[1] + bx[3]) / 2.0
                cx = (bx[0] + bx[2]) / 2.0
                if cy < first_anchor_y - 6.0:
                    continue
                txt_val = str(it.get("val") or "").strip()
                if not txt_val:
                    continue
                if all_opt_re.search(txt_val):
                    continue
                # Non-prefixed block strictly inside PDF option zone -> find which PDF box owns it
                for idx, box in anchor_boxes.items():
                    if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
                        reassigned_from_items.setdefault(idx, []).append(txt_val)
                        break

            # If an originally empty slot has a MinerU block sitting inside its PDF box, move it out of wrong slot
            for idx, moved_parts in reassigned_from_items.items():
                if not result["options_map"].get(idx, "").strip():
                    moved_str = " ".join(moved_parts).strip()
                    # Strip accidental duplicate from previous slot if MinerU concatenated it there
                    for prev_i in range(4):
                        if prev_i == idx:
                            continue
                        cur_prev = result["options_map"].get(prev_i, "")
                        if cur_prev.endswith(moved_str):
                            result["options_map"][prev_i] = cur_prev[: -len(moved_str)].strip()
                    # Combine PDF clean prefix text + MinerU LaTeX tail
                    pdf_t = pdf_slot_texts.get(idx, "")
                    clean_pre = pdf_clean_prefixes.get(idx, "")
                    prefix_src = pdf_t if (pdf_t and not pdf_slot_has_art.get(idx)) else clean_pre
                    if prefix_src:
                        first_words = moved_str.split()[:3]
                        tail_probe = " ".join(first_words)
                        if tail_probe and tail_probe in prefix_src:
                            prefix_part = prefix_src.split(tail_probe, 1)[0].strip()
                            result["options_map"][idx] = (prefix_part + " " + moved_str).strip()
                        else:
                            result["options_map"][idx] = (prefix_src + " " + moved_str).strip()
                    else:
                        result["options_map"][idx] = moved_str
                    result["repaired"] = True
                    result["repair_notes"].append(f"realigned_slot_{idx + 1}")

        # Strip leaked diagram labels appended onto multiline options when question has a diagram
        if all_imgs and has_multiline_opt:
            for idx in range(4):
                cur_val = result["options_map"].get(idx, "").strip()
                if "\n" not in cur_val or cur_val.startswith("$$"):
                    continue
                pdf_t = pdf_slot_texts.get(idx, "").strip()
                if not pdf_t or pdf_slot_has_art.get(idx):
                    continue
                lines = [ln.strip() for ln in cur_val.splitlines() if ln.strip()]
                if len(lines) < 2:
                    continue
                norm_first = re.sub(r"\s+", "", lines[0]).lower()
                norm_pdf = re.sub(r"\s+", "", pdf_t).lower()
                trailing_joined = " ".join(lines[1:])
                # Confirm first line matches PDF option text and trailing lines aren't in PDF option box
                if (norm_first == norm_pdf or norm_pdf.startswith(norm_first)) and not any(
                    ln.lower() in pdf_t.lower() for ln in lines[1:] if len(ln) >= 2
                ):
                    result["options_map"][idx] = lines[0]
                    result["repaired"] = True
                    result["repair_notes"].append(f"stripped_diagram_caption_slot_{idx + 1}")

        # Finally, fill any still-empty slots cleanly from PDF text
        for idx in range(4):
            if result["options_map"].get(idx, "").strip() or idx in result["option_images_map"]:
                continue
            pdf_t = pdf_slot_texts.get(idx, "").strip()
            if pdf_t and not pdf_slot_has_art.get(idx):
                result["options_map"][idx] = pdf_t
                result["repaired"] = True
                result["repair_notes"].append(f"pdf_recovered_slot_{idx + 1}")

    return result


def _recover_scanned_options_with_ocr(
    page: fitz.Page,
    page_bboxes: list[list[float]],
    next_q_bbox: list[float] | None,
    doc_default_style: str,
    result: dict[str, Any],
    rich_items: list[dict[str, Any]] | None = None,
) -> None:
    """Render a question's crop on a scanned page and fill missing options via offline RapidOCR."""
    ocr = _get_rapidocr()
    if ocr is None or not page_bboxes:
        return

    w = float(page.rect.width) or 1.0
    h = float(page.rect.height) or 1.0
    min_x0 = min(b[0] for b in page_bboxes)
    max_x1 = max(b[2] for b in page_bboxes)
    y_start = max(0.0, min(b[1] for b in page_bboxes) - 6.0)
    # If question has a table/diagram above options and options are missing below it, start cleanly below it
    if rich_items:
        tbl_img_bottoms = [
            it["bbox"][3]
            for it in rich_items
            if it.get("kind") in ("table_html", "image")
            and isinstance(it.get("bbox"), list)
            and len(it["bbox"]) == 4
        ]
        if tbl_img_bottoms and not result["options_map"]:
            y_start = max(y_start, max(tbl_img_bottoms) + 1.0)

    y_max = max(b[3] for b in page_bboxes)

    # Keep crop strictly inside the question's own column so adjacent column text never bleeds in
    col_x0, col_x1 = infer_column_bounds(page_bboxes)
    cx0 = max(col_x0, min_x0 - 15.0)
    cx1 = min(col_x1, max(col_x0 + 440.0, max_x1 + 120.0))
    if next_q_bbox and len(next_q_bbox) == 4 and (
        col_x0 <= (next_q_bbox[0] + next_q_bbox[2]) / 2.0 <= col_x1
        and next_q_bbox[1] > y_start
    ):
        cy1 = min(920.0, max(y_max + 1.0, next_q_bbox[1] + 2.0))
    else:
        cy1 = min(920.0, y_max + 45.0)
    if cy1 <= y_start + 12.0:
        return

    clip = fitz.Rect(cx0 / 1000.0 * w, y_start / 1000.0 * h, cx1 / 1000.0 * w, cy1 / 1000.0 * h)
    pix = page.get_pixmap(clip=clip, dpi=300)
    ocr_res, _ = ocr(pix.tobytes("png"))
    if not ocr_res:
        return

    # Group OCR detections into visual rows sorted top-to-bottom, left-to-right
    items: list[tuple[float, float, str]] = []
    for box, txt, conf in ocr_res:
        if float(conf) < 0.70:
            continue
        t = str(txt or "").strip()
        if not t:
            continue
        low_t = t.lower()
        if any(noise in low_t for noise in ("teamkohinoor", "oken scanner", "syllobus", "syllabus")):
            continue
        ys = [pt[1] for pt in box]
        xs = [pt[0] for pt in box]
        items.append((sum(ys) / len(ys), min(xs), t))
    if not items:
        return

    items.sort(key=lambda it: (round(it[0] / 14.0), it[1]))
    rows_txt: list[str] = []
    cur_y: float | None = None
    cur_parts: list[str] = []
    for cy, _x0, t in items:
        if cur_y is None or abs(cy - cur_y) <= 16.0:
            cur_parts.append(t)
            cur_y = cy if cur_y is None else (cur_y * 0.5 + cy * 0.5)
        else:
            rows_txt.append(" ".join(cur_parts))
            cur_parts = [t]
            cur_y = cy
    if cur_parts:
        rows_txt.append(" ".join(cur_parts))

    combined = "\n".join(rows_txt)
    # Restore clipped opening '(' on row-start option keys like 'd) P-(ii)...'
    combined = re.sub(r"(?m)^\s*([a-dA-D1-4])\)\s*", r"(\1) ", combined)
    # Remove stray leading OCR glyph glued right before '(a)' / '(1)' like 'A(a)'
    combined = re.sub(r"(?:^|\s)[A-Za-z0-9](\([1-4a-dA-D]\))", r" \1", combined)
    # Normalize OCR-glued option tokens like '(a)D' or '(c)B' -> '(a) D' / '(c) B'
    combined = re.sub(r"\(([1-4a-dA-D])\)\s*([^\s])", r"(\1) \2", combined)
    # Strip trailing exam year tags and page numbers
    combined = re.sub(r"\s*\(Pages?\s*[\d,\s\-–]+\)\s*\.?", "", combined, flags=re.IGNORECASE)
    combined = re.sub(r"\s*\((?:[A-Za-z\s]{0,25})?\d{4}\)\s*$", "", combined, flags=re.MULTILINE)

    use_num = doc_default_style in ("num", "numeric")
    opt_re = (
        re.compile(r"(?:^|\s)\(([1-4])\)\s+")
        if use_num
        else re.compile(r"(?:^|\s)\(([a-dA-D])\)\s+")
    )
    tok_map = OPT_NUM_MAP if use_num else OPT_ALPHA_MAP
    matches = list(opt_re.finditer(combined))
    if len(matches) < 2 and not use_num:
        # Retry numeric if alpha failed
        alt_re = re.compile(r"(?:^|\s)\(([1-4])\)\s+")
        matches = list(alt_re.finditer(combined))
        tok_map = OPT_NUM_MAP
    elif len(matches) < 2 and use_num:
        alt_re = re.compile(r"(?:^|\s)\(([a-dA-D])\)\s+")
        matches = list(alt_re.finditer(combined))
        tok_map = OPT_ALPHA_MAP

    if len(matches) < 2:
        return

    for idx_m, m in enumerate(matches):
        slot = tok_map.get(m.group(1).lower())
        if slot is None:
            continue
        seg_start = m.end()
        seg_end = matches[idx_m + 1].start() if idx_m + 1 < len(matches) else len(combined)
        seg_val = re.sub(r"\s+", " ", combined[seg_start:seg_end]).strip()
        seg_val = re.sub(r"(^|\s)[a-z]{1,2}(?=[PQRS]-\()", r"\1", seg_val).strip()
        if seg_val and not result["options_map"].get(slot, "").strip():
            result["options_map"][slot] = seg_val
            result["repaired"] = True
            result["repair_notes"].append(f"scanned_ocr_slot_{slot + 1}")


def recover_missing_stem_text(
    page_cache: PdfPageCache | None,
    q_num: int,
    prev_page: int | None,
    prev_bbox: list[float] | None,
    cur_page: int | None,
    cur_bbox: list[float] | None,
) -> str:
    """Recover a question stem dropped between prev_bbox and cur_bbox via PDF text or RapidOCR."""
    if page_cache is None or page_cache._doc is None or cur_page is None or not cur_bbox:
        return ""
    if prev_page != cur_page or not prev_bbox:
        return ""

    col_x0, col_x1 = infer_column_bounds([prev_bbox, cur_bbox])
    y0 = max(0.0, prev_bbox[3] - 12.0)
    y1 = min(980.0, cur_bbox[1] + 4.0)
    if y1 <= y0 + 8.0:
        return ""

    # Digital PDF path
    if page_cache.page_has_text(cur_page):
        segs = page_cache.get_page_segments(cur_page)
        picked = []
        for s in segs:
            bx = s["bbox"]
            cx = (bx[0] + bx[2]) / 2.0
            cy = (bx[1] + bx[3]) / 2.0
            if col_x0 <= cx <= col_x1 and y0 <= cy <= y1:
                picked.append(s["text"])
        raw_txt = " ".join(picked).strip()
    else:
        ocr = _get_rapidocr()
        if ocr is None:
            return ""
        page = page_cache._doc[cur_page]
        w = float(page.rect.width) or 1.0
        h = float(page.rect.height) or 1.0
        clip = fitz.Rect(
            max(0.0, col_x0 - 20.0) / 1000.0 * w,
            y0 / 1000.0 * h,
            min(990.0, col_x1 + 20.0) / 1000.0 * w,
            y1 / 1000.0 * h,
        )
        pix = page.get_pixmap(clip=clip, dpi=320)
        ocr_res, _ = ocr(pix.tobytes("png"))
        if not ocr_res:
            return ""
        lines_found = []
        for box, txt, _ in ocr_res:
            ys = [pt[1] for pt in box]
            xs = [pt[0] for pt in box]
            lines_found.append((sum(ys) / len(ys), min(xs), str(txt).strip()))
        lines_found.sort(key=lambda t: (round(t[0] / 12.0), t[1]))
        raw_txt = " ".join(t[2] for t in lines_found)

    # Prefer substring starting at `<q_num>.` if present
    m_num = re.search(rf"(?:^|\s){q_num}\.?\s*(?:[A-Z](?=\s+[A-Z]))?\s*(.+)$", raw_txt)
    cand = m_num.group(1) if m_num else raw_txt
    cand = re.sub(r"\s*\(Pages?\s*[\d,\s\-–]+\)\s*\.?", "", cand, flags=re.IGNORECASE).strip()
    return cand
