"""v4 Hybrid Engine: PyMuPDF structural parser (v4_parser + v4_detector)
merged with MinerU v4 formulas, HTML tables, and images matched by page + bbox.

Zero Playwright / Chrome / OpenVPN — lightweight enough for Render Free (512 MB RAM).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ai_v2.v4_detector import classify_question
from ai_v2.v4_parser import (
    ANSWER_KEY_RE,
    detect_column_divider,
    detect_topic_title,
    extract_options_from_block_text,
    extract_question_blocks_from_page,
    get_text_blocks,
    parse_answer_keys,
)
from ai_v2.v3_draft import _split_question_and_options


def _norm_mineru_bbox_to_pt(
    bbox: Any,
    page_w: float,
    page_h: float,
) -> tuple[float, float, float, float] | None:
    """Convert MinerU normalized bbox [x0,y0,x1,y1] (0..1000 or 0..1) into PDF points."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    except (TypeError, ValueError):
        return None
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.5:
        x0, x1 = x0 * page_w, x1 * page_w
        y0, y1 = y0 * page_h, y1 * page_h
    elif max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1050.0:
        x0, x1 = (x0 / 1000.0) * page_w, (x1 / 1000.0) * page_w
        y0, y1 = (y0 / 1000.0) * page_h, (y1 / 1000.0) * page_h
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _bbox_overlap_ratio(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Fraction of block `b` area that overlaps question rect `a`."""
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    b_area = max((b[2] - b[0]) * (b[3] - b[1]), 1.0)
    return inter / b_area


def _contains_latex(text: str) -> bool:
    s = text or ""
    return ("$" in s) or ("\\(" in s) or ("\\frac" in s) or ("\\sqrt" in s) or ("\\mathrm" in s)


def _match_mineru_blocks_to_q(
    q_rect: tuple[float, float, float, float],
    page_blocks: list[tuple[tuple[float, float, float, float], dict[str, Any]]],
    pad_y: float = 10.0,
    pad_x: float = 12.0,
) -> list[dict[str, Any]]:
    """Return MinerU blocks overlapping `q_rect` (with small padding), sorted top-to-bottom."""
    expanded = (q_rect[0] - pad_x, q_rect[1] - pad_y, q_rect[2] + pad_x, q_rect[3] + pad_y)
    hits: list[tuple[float, dict[str, Any]]] = []
    for b_rect, blk in page_blocks:
        # Must overlap meaningfully (>= 30% of block area) to avoid neighbor column bleed
        if _bbox_overlap_ratio(expanded, b_rect) >= 0.30:
            hits.append((b_rect[1], blk))
    hits.sort(key=lambda x: x[0])
    return [b for _, b in hits]


def _pick_best_ak(
    parser_aks: dict[str, dict[int, int]],
    mineru_ak: dict[int, int],
) -> tuple[dict[int, int], list[dict[str, Any]]]:
    """Merge spatial PyMuPDF Answer Key with MinerU Answer Key.
    Returns (resolved_ak, mismatches)."""
    # Prefer conceptual / primary section if present, else merge all
    primary: dict[int, int] = {}
    if "conceptual" in parser_aks and parser_aks["conceptual"]:
        primary = {int(k): int(v) for k, v in parser_aks["conceptual"].items() if v in (0, 1, 2, 3)}
    else:
        for _sec, mapping in parser_aks.items():
            for k, v in (mapping or {}).items():
                if v in (0, 1, 2, 3) and int(k) not in primary:
                    primary[int(k)] = int(v)

    # Convert 1-based answers from v4_parser (1..4) -> 0-based (0..3) if needed
    all_vals = list(primary.values())
    if all_vals and min(all_vals) >= 1 and max(all_vals) <= 4 and 0 not in all_vals:
        primary = {k: v - 1 for k, v in primary.items()}

    resolved: dict[int, int] = {}
    mismatches: list[dict[str, Any]] = []
    all_qnums = sorted(set(primary.keys()) | set(mineru_ak.keys()))
    for qn in all_qnums:
        p_val = primary.get(qn)
        m_val = mineru_ak.get(qn)
        if p_val in (0, 1, 2, 3) and m_val in (0, 1, 2, 3):
            if p_val == m_val:
                resolved[qn] = p_val
            else:
                resolved[qn] = p_val
                mismatches.append({"q": qn, "parser_ak": p_val, "mineru_ak": m_val})
        elif p_val in (0, 1, 2, 3):
            resolved[qn] = p_val
        elif m_val in (0, 1, 2, 3):
            resolved[qn] = m_val
    return resolved, mismatches


def merge_v4_parser_with_mineru(
    pdf_path: Path,
    raw_cl: Any,
    chapter_title: str,
    mineru_ak: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Run v4_parser + v4_detector on `pdf_path` and enrich each question using
    MinerU's `content_list.json` formulas, HTML tables, and images matched by bbox.

    Returns dict with keys:
      qs, ak, ak_mismatches, stats, flagged_qs
    """
    import fitz

    doc = fitz.open(pdf_path)
    mineru_by_page: dict[int, list[tuple[tuple[float, float, float, float], dict[str, Any]]]] = {}
    stats = {
        "total_qs": 0,
        "latex_enriched": 0,
        "tables_attached": 0,
        "images_attached": 0,
        "math_tier_qs": 0,
        "diagram_tier_qs": 0,
    }
    flagged_qs: list[int] = []
    draft_qs: list[dict[str, Any]] = []

    try:
        page_sizes = {i + 1: (p.rect.width, p.rect.height) for i, p in enumerate(doc)}
        if isinstance(raw_cl, list):
            for blk in raw_cl:
                if not isinstance(blk, dict):
                    continue
                pidx = blk.get("page_idx")
                if not isinstance(pidx, int):
                    continue
                pnum = pidx + 1
                pw, ph = page_sizes.get(pnum, (595.0, 842.0))
                b_rect = _norm_mineru_bbox_to_pt(blk.get("bbox"), pw, ph)
                if b_rect is None:
                    continue
                mineru_by_page.setdefault(pnum, []).append((b_rect, blk))

        parser_aks = parse_answer_keys(doc)
        resolved_ak, ak_mismatches = _pick_best_ak(parser_aks, mineru_ak or {})

        curr_topic = chapter_title.strip() or "General"
        curr_exercise = "conceptual"
        seen_qnums: set[int] = set()

        for p_idx, page in enumerate(doc):
            pnum = p_idx + 1
            page_txt = page.get_text() or ""
            if ANSWER_KEY_RE.search(page_txt):
                # Do not parse Answer Key pages as questions
                continue

            blocks = get_text_blocks(page)
            detected_topic = detect_topic_title(blocks, page.rect.width)
            if detected_topic:
                curr_topic = detected_topic

            col_div = detect_column_divider(page)
            q_blocks, curr_exercise = extract_question_blocks_from_page(
                page, pnum, col_div, curr_exercise
            )
            page_mineru = mineru_by_page.get(pnum, [])

            for qb in q_blocks:
                qn = int(qb.num)
                if qn <= 0 or qn in seen_qnums:
                    continue
                seen_qnums.add(qn)

                raw_text = "\n".join(qb.block_texts).strip()
                # Primary option split from v4_parser; fallback to v3_draft splitter
                try:
                    stem, opts = extract_options_from_block_text(raw_text)
                except Exception:
                    stem, opts = _split_question_and_options(raw_text)
                if len([o for o in opts if str(o).strip()]) < 2:
                    s2, o2 = _split_question_and_options(raw_text)
                    if len([o for o in o2 if str(o).strip()]) > len([o for o in opts if str(o).strip()]):
                        stem, opts = s2, o2
                while len(opts) < 4:
                    opts.append("")
                opts = [str(x).strip() for x in opts[:4]]
                stem = re.sub(rf"^\s*(?:Q\.?\s*)?{qn}\s*[.)]\s*", "", str(stem or "").strip(), count=1).strip()

                cls = classify_question(stem, opts, page=page, bbox_pt=qb.bbox_pt)
                tier = cls.get("tier", "text")
                if tier == "math_formula":
                    stats["math_tier_qs"] += 1
                elif tier == "diagram_visual":
                    stats["diagram_tier_qs"] += 1

                # Match MinerU blocks strictly inside this question's PDF bbox
                q_rect = (
                    float(qb.bbox_pt[0]),
                    float(qb.bbox_pt[1]),
                    float(qb.bbox_pt[2]),
                    float(qb.bbox_pt[3]),
                )
                matched = _match_mineru_blocks_to_q(q_rect, page_mineru)
                mineru_texts: list[str] = []
                mineru_tables: list[str] = []
                mineru_imgs: list[str] = []

                for mblk in matched:
                    btype = str(mblk.get("type") or "").lower()
                    if btype in ("text", "equation"):
                        t_val = str(mblk.get("text") or "").strip()
                        if t_val:
                            mineru_texts.append(t_val)
                    elif btype == "table":
                        h_val = str(mblk.get("table_body") or mblk.get("html") or "").strip()
                        if h_val:
                            mineru_tables.append(h_val)
                    elif btype in ("image", "chart", "figure"):
                        ip = str(mblk.get("img_path") or "").strip()
                        if ip:
                            norm_ip = ip if ip.startswith("images/") else f"images/{Path(ip).name}"
                            if norm_ip not in mineru_imgs:
                                mineru_imgs.append(norm_ip)

                # Enrich formula/LaTeX from MinerU ONLY when question has formulas or broken options
                m_combined = "\n".join(mineru_texts).strip()
                m_combined = re.sub(rf"^\s*(?:Q\.?\s*)?{qn}\s*[.)]\s*", "", m_combined, count=1).strip()
                if m_combined and (tier == "math_formula" or _contains_latex(m_combined) or len([o for o in opts if o]) < 4):
                    m_stem, m_opts = _split_question_and_options(m_combined)
                    if m_stem and (_contains_latex(m_stem) or tier == "math_formula"):
                        stem = m_stem
                        stats["latex_enriched"] += 1
                    if len([o for o in m_opts if str(o).strip()]) == 4 and (
                        tier == "math_formula" or any(_contains_latex(o) for o in m_opts) or len([o for o in opts if o]) < 4
                    ):
                        opts = [str(o).strip() for o in m_opts[:4]]

                if mineru_tables:
                    tbl_joined = "\n".join(mineru_tables)
                    if "<table" not in stem.lower():
                        stem = f"{stem}\n{tbl_joined}".strip()
                    stats["tables_attached"] += len(mineru_tables)

                if mineru_imgs:
                    stats["images_attached"] += len(mineru_imgs)

                # Flag any question that still looks incomplete or ambiguous
                empty_opts = sum(1 for o in opts if not o.strip())
                if not stem.strip() or empty_opts > 0 or (tier == "diagram_visual" and not mineru_imgs) or qn not in resolved_ak:
                    flagged_qs.append(qn)

                draft_qs.append(
                    {
                        "n": qn,
                        "t": curr_topic,
                        "q": stem,
                        "o": opts,
                        "a": resolved_ak.get(qn),
                        "image_url": mineru_imgs[0] if mineru_imgs else None,
                        "images": mineru_imgs if len(mineru_imgs) > 1 else None,
                        "page": pnum,
                        "tier": tier,
                        "tag": qb.tag or None,
                    }
                )
    finally:
        doc.close()

    draft_qs.sort(key=lambda x: int(x.get("n") or 0))
    stats["total_qs"] = len(draft_qs)
    return {
        "qs": draft_qs,
        "ak": resolved_ak,
        "ak_mismatches": ak_mismatches,
        "flagged_qs": sorted(set(flagged_qs)),
        "stats": stats,
    }
