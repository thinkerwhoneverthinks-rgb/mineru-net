"""End-to-end AI v2 pipeline: MinerU draft -> 3-page AI batches -> 300 DPI crop -> SVG -> HTML/ZIP."""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable

import fitz  # PyMuPDF

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ai_v2.extractor import PartialExtractionError, extract_pdf_in_batches
from ai_v2.prompt_templates import build_ai_chat_prompt, build_partial_progress_payload, build_v3_check_prompt
from ai_v2.v3_draft import (
    apply_v3_patches,
    build_draft_payload,
    collect_topics,
    draft_to_quizzy_json,
    parse_mineru_to_draft,
)
from ai_v2.router import GeminiRouter, create_router
from ai_v2.sol_ak_parser import (
    merge_ak_and_solutions_into_quizzy,
    parse_answer_key_from_image,
    parse_answer_key_from_mineru,
    parse_solutions_from_mineru,
)
from ai_v2.svg_gen import generate_svgs_for_items
from render_custom_test_html import quizzy_json_to_custom_test_data, write_custom_test_html
from render_quizzy_html import write_question_cafe_html
from telegram_bot.constants import load_dotenv_light

UUID_NS = uuid.UUID("7f3d5f1c-5b9a-4e28-9f1d-08c6f2f0d921")
VISUAL_REF_RE = re.compile(
    r"\b(shown in (?:the )?(?:figure|fig\.?|diagram|graph|picture|image)|"
    r"given (?:figure|fig\.?|diagram|graph|structure)|"
    r"following (?:figure|fig\.?|diagram|graph|structure)|"
    r"adjacent (?:figure|fig\.?|diagram|graph)|"
    r"in (?:the )?above (?:figure|fig\.?|diagram|graph)|"
    r"shown below)\b",
    re.IGNORECASE,
)
TABLE_REF_RE = re.compile(
    r"\b(truth table|match (?:the )?(?:column|list)|column\s*[-–]?\s*i\b|list\s*[-–]?\s*i\b|"
    r"true\s*\(t\).{0,20}false\s*\(f\)|table\s+(?:shown|below|given))\b",
    re.IGNORECASE,
)


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "item").lower()).strip("-")
    return s or "item"


def _crop_box_2d_300dpi(
    doc: fitz.Document,
    page_1idx: int,
    box_2d_1000: list[float],
    out_path: Path,
    pad: float = 6.0,
) -> bool:
    """Crop Gemini-native [ymin, xmin, ymax, xmax] (0..1000 space) at 300 DPI."""
    if page_1idx < 1 or page_1idx > len(doc):
        return False
    page = doc[page_1idx - 1]
    w = float(page.rect.width) or 1.0
    h = float(page.rect.height) or 1.0
    y0, x0, y1, x1 = box_2d_1000
    x0 = max(0.0, x0 - pad)
    y0 = max(0.0, y0 - pad)
    x1 = min(1000.0, x1 + pad)
    y1 = min(1000.0, y1 + pad)
    rect = fitz.Rect(x0 / 1000.0 * w, y0 / 1000.0 * h, x1 / 1000.0 * w, y1 / 1000.0 * h)
    if rect.width < 4 or rect.height < 4:
        return False
    page.get_pixmap(clip=rect, dpi=300).save(str(out_path))
    return True


def _save_visual_item_300dpi(doc: fitz.Document, item: dict[str, Any], out_path: Path) -> bool:
    """Prefer MinerU's actual cropped image / exact bbox, else crop Gemini box_2d at 300 DPI."""
    # 1. If MinerU provided a real cropped image file, copy it directly (pixel-accurate!)
    img_path_str = str(item.get("img_path") or "").strip()
    if img_path_str:
        src = Path(img_path_str)
        if src.is_file():
            try:
                from PIL import Image

                with Image.open(src) as im:
                    im.save(str(out_path), format="PNG")
                return True
            except Exception:
                pass
    # 2. Gemini-native box_2d [ymin, xmin, ymax, xmax]
    box_2d = item.get("box_2d")
    if isinstance(box_2d, list) and len(box_2d) == 4:
        return _crop_box_2d_300dpi(doc, int(item["p"]), box_2d, out_path)
    # 3. Legacy fallback b [x0, y0, x1, y1]
    b = item.get("b")
    if isinstance(b, list) and len(b) == 4:
        x0, y0, x1, y1 = b
        return _crop_box_2d_300dpi(doc, int(item["p"]), [y0, x0, y1, x1], out_path)
    return False


def _crop_looks_suspicious(img_path: Path) -> bool:
    """Detect transposed/sliver crops (e.g. tall strips of body text from swapped X/Y coords)."""
    if not img_path.is_file():
        return True
    try:
        from PIL import Image

        with Image.open(img_path) as im:
            w, h = im.size
    except Exception:
        return True
    if w < 24 or h < 24:
        return True
    if (h / max(1, w)) > 2.3:
        return True
    if (w / max(1, h)) > 6.0:
        return True
    return False


def _rebox_suspicious_crop(
    doc: fitz.Document,
    router: GeminiRouter,
    page_1idx: int,
    q_text: str,
    desc: str,
    out_path: Path,
    tmp_dir: Path,
) -> bool:
    """Re-locate a suspicious figure on its single PDF page using Gemini-native box_2d."""
    if page_1idx < 1 or page_1idx > len(doc):
        return False
    tmp_dir.mkdir(parents=True, exist_ok=True)
    page_png = tmp_dir / f"rebox_p{page_1idx:02d}.png"
    try:
        if not page_png.is_file():
            doc[page_1idx - 1].get_pixmap(dpi=160).save(str(page_png))
        prompt = (
            "Locate the EXACT diagram/figure/circuit/graph/truth-table on this SINGLE PDF page for:\n"
            f"Question: {q_text[:280]}\n"
            f"Figure description: {desc}\n\n"
            "Return STRICT JSON with Gemini-native `box_2d`: `[ymin, xmin, ymax, xmax]` in 0..1000 space "
            "(TOP, LEFT, BOTTOM, RIGHT — Y FIRST!). Cover the COMPLETE figure + its labels without adjacent question text.\n"
            '{"box_2d": [ymin, xmin, ymax, xmax]}'
        )
        raw = router.generate_json(prompt, [page_png], tier="strong", label=f"rebox_p{page_1idx}", max_tokens=256)
        bb = raw.get("box_2d")
        if isinstance(bb, list) and len(bb) == 4:
            y0, x0, y1, x1 = [float(v) for v in bb]
            if x1 > x0 and y1 > y0:
                return _crop_box_2d_300dpi(doc, page_1idx, [y0, x0, y1, x1], out_path, pad=8.0)
    except Exception:
        return False
    return False


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins}m {secs}s"
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"


def _fmt_qlist(qnums: list[int], limit: int = 25) -> str:
    if not qnums:
        return "-"
    s = sorted(set(qnums))
    shown = ", ".join(str(n) for n in s[:limit])
    return f"{shown} (+{len(s) - limit} more)" if len(s) > limit else shown


def _verify_and_fix_with_strong_ai(
    pdf_path: Path,
    ordered_qs: list[dict[str, Any]],
    ak_map: dict[int, int],
    router: GeminiRouter,
    work_dir: Path,
    pages_scanned: int,
    emit: Callable[[str], None],
) -> tuple[list[dict[str, Any]], dict[int, int], int, dict[str, str]]:
    """High-accuracy strong-tier pass: fixes gaps and returns 4-point confirmation checks."""
    checks: dict[str, str] = {
        "options_match": "OK",
        "images_right_place": "OK",
        "required_media_present": "OK",
        "no_misplaced_images": "OK",
        "tables_ok": "OK",
        "opt_table_last": "OK",
    }
    if not ordered_qs:
        return ordered_qs, ak_map, 0, checks

    q_by_num = {int(q["n"]): q for q in ordered_qs}
    max_q = max(q_by_num)
    missing_qs = sorted(set(range(1, max_q + 1)) - set(q_by_num))
    bad_opts = [
        int(q["n"])
        for q in ordered_qs
        if not q.get("oi") and (len(q.get("o") or []) != 4 or any(not str(x).strip() for x in (q.get("o") or [])))
    ]
    missing_ak = [int(q["n"]) for q in ordered_qs if ak_map.get(int(q["n"]), q.get("a")) not in (0, 1, 2, 3)]

    # Check topic non-contiguity or numbering gaps
    topic_ranges: list[tuple[str, int, int, int]] = []
    buckets: dict[str, list[int]] = {}
    for q in ordered_qs:
        buckets.setdefault(str(q.get("t") or "").strip(), []).append(int(q["n"]))
    non_contig = [tn for tn, qns in buckets.items() if max(qns) - min(qns) + 1 != len(set(qns))]
    for tn, qns in buckets.items():
        topic_ranges.append((tn, min(qns), max(qns), len(qns)))

    # Compact visual summary so strong AI can verify placement, required media, and misplacements
    visual_map = [
        {
            "n": int(q["n"]),
            "si": len(q.get("si") or []),
            "si_k": [str(it.get("k") or "crop") for it in (q.get("si") or [])],
            "oi": sum(1 for x in (q.get("oi") or []) if x) if q.get("oi") else 0,
            "q": str(q.get("q") or "")[:90],
        }
        for q in ordered_qs
        if (q.get("si") or q.get("oi") or VISUAL_REF_RE.search(str(q.get("q") or "")))
    ]
    needs_fix = bool(missing_qs or bad_opts or missing_ak or non_contig)

    emit(
        "🔎 [AI v2] Running strong Gemini verification & 4-point audit"
        + (
            f" (missQ={len(missing_qs)}, badOpt={len(bad_opts)}, missAK={len(missing_ak)}, topicIssue={len(non_contig)})..."
            if needs_fix
            else "..."
        )
    )

    tmp_dir = work_dir / "_verify_pngs"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pngs: list[Path] = []
    doc = fitz.open(pdf_path)
    fixes = 0
    try:
        # Low-RAM cap for Render Free (512 MB): at most 6 pages at 100 DPI (prevents OOM/silent kills)
        max_verify_pages = max(1, min(6, int(os.environ.get("AI_V2_VERIFY_MAX_PAGES", "6") or "6")))
        verify_dpi = max(72, min(110, int(os.environ.get("AI_V2_VERIFY_DPI", "100") or "100")))
        p_end = min(len(doc), pages_scanned)
        if p_end <= max_verify_pages:
            v_pages = list(range(1, p_end + 1))
        else:
            step = (p_end - 1) / float(max_verify_pages - 1)
            v_pages = sorted({max(1, min(p_end, int(round(1 + i * step)))) for i in range(max_verify_pages)})
        for p1 in v_pages:
            out_p = tmp_dir / f"v_p{p1:02d}.png"
            doc[p1 - 1].get_pixmap(dpi=verify_dpi).save(str(out_p))
            pngs.append(out_p)
    finally:
        doc.close()
        gc.collect()

    try:
        prompt = (
            "HIGH-ACCURACY VERIFICATION, REPAIR & 4-POINT AUDIT PASS.\n"
            f"Current extracted questions: {len(ordered_qs)} (1..{max_q}).\n"
            f"Missing Q#: {missing_qs}\n"
            f"Questions with missing/blank options: {bad_opts}\n"
            f"Questions missing answer key: {missing_ak}\n"
            f"Current topic summary (topic, min_q, max_q, count): {json.dumps(topic_ranges, ensure_ascii=False)}\n"
            f"Non-contiguous topics: {non_contig}\n"
            f"Attached visual map (n, si count, si kinds, oi count, q snippet): {json.dumps(visual_map, ensure_ascii=False)}\n\n"
            "Inspect the attached PDF page(s) carefully and return STRICT JSON:\n"
            "1. `insert_or_fix_qs`: complete objects for every missing Q# or bad-option Q# using exact printed text, 4 options, exact topic, and exact `si`/`oi` using Gemini-native `box_2d` `[ymin, xmin, ymax, xmax]` (0..1000, Y FIRST, `p` 1-based, `k`: `svg` or `crop`).\n"
            "2. `ak`: answer key mapping for every missing AK Q# (`a/1→0, b/2→1, c/3→2, d/4→3`).\n"
            "3. `topic_ranges`: ONLY if any topic is missing/merged/non-contiguous, provide the exact printed topic ranges covering 1..max_q cleanly: `[{\"t\": \"<exact printed heading>\", \"s\": 1, \"e\": 10}]`.\n"
            "4. `checks`: confirm each of these 4 items using \"OK\" if completely accurate, or a short issue note listing offending Q#s:\n"
            "   - `options_match`: all 4 options match printed PDF text/order correctly\n"
            "   - `images_right_place`: every image/SVG is inside its exact question or option slot\n"
            "   - `required_media_present`: every question that needs an image or SVG has one\n"
            "   - `no_misplaced_images`: no image is misplaced/attached to a wrong question\n"
            "   - `tables_ok`: all stem tables, option-matrix tables (like T/F rows), and per-option truth tables are converted to HTML `<table>`\n\n"
            "Return STRICT JSON ONLY:\n"
            '{"insert_or_fix_qs": [], "ak": {}, "topic_ranges": [], '
            '"checks": {"options_match": "OK", "images_right_place": "OK", "required_media_present": "OK", "no_misplaced_images": "OK", "tables_ok": "OK"}}'
        )
        raw = router.generate_json(prompt, pngs, tier="strong", label="verify_and_fix", max_tokens=8192)
    except Exception as exc:
        emit(f"⚠️ Strong verify pass skipped: {exc}")
        return ordered_qs, ak_map, 0, checks
    finally:
        for p in pngs:
            try:
                p.unlink()
            except OSError:
                pass
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    from ai_v2.extractor import _sanitize_batch

    san = _sanitize_batch({"last_t": ordered_qs[-1]["t"], "qs": raw.get("insert_or_fix_qs") or [], "ak": raw.get("ak") or {}}, ordered_qs[-1]["t"])
    for fix_q in san["qs"]:
        qn = int(fix_q["n"])
        if qn in missing_qs or qn in bad_opts or qn not in q_by_num:
            q_by_num[qn] = fix_q
            fixes += 1
    for k, v in san["ak"].items():
        if k not in ak_map:
            ak_map[k] = v
            fixes += 1

    t_ranges = raw.get("topic_ranges") or []
    if isinstance(t_ranges, list) and t_ranges:
        parsed_tr: list[tuple[int, int, str]] = []
        for tr in t_ranges:
            if not isinstance(tr, dict):
                continue
            tn = str(tr.get("t") or "").strip()
            sq, eq = tr.get("s"), tr.get("e")
            if tn and isinstance(sq, int) and isinstance(eq, int) and eq >= sq and not tn.startswith("|"):
                parsed_tr.append((sq, eq, tn))
        if parsed_tr:
            for qn, q in q_by_num.items():
                for sq, eq, tn in parsed_tr:
                    if sq <= qn <= eq:
                        if q.get("t") != tn:
                            q["t"] = tn
                            fixes += 1
                        break

    raw_checks = raw.get("checks") or {}
    if isinstance(raw_checks, dict):
        for ck in ("options_match", "images_right_place", "required_media_present", "no_misplaced_images", "tables_ok"):
            val = str(raw_checks.get(ck) or "").strip()
            if val:
                checks[ck] = val

    return [q_by_num[k] for k in sorted(q_by_num)], ak_map, fixes, checks


def _run_local_quality_checks(
    quizzy_json: dict[str, Any],
    out_dir: Path,
    ai_checks: dict[str, str],
) -> tuple[dict[str, str], list[int], list[int]]:
    """Combine deterministic local checks with strong-AI audit checks.

    Returns (final_checks, stem_table_qnums, opt_table_qnums).
    """
    import hashlib

    final = dict(ai_checks)
    bad_opts: list[int] = []
    missing_media: list[int] = []
    missing_tables: list[int] = []
    opt_table_not_last: list[int] = []
    dup_img_qs: list[int] = []
    stem_table_qnums: list[int] = []
    opt_table_qnums: list[int] = []
    hash_to_q: dict[str, int] = {}

    for ch in quizzy_json.get("chapters") or []:
        for t in ch.get("topics") or []:
            for q in t.get("questions") or []:
                qn = int(q.get("originalNumber") or 0)
                opts = q.get("options") or []
                opt_imgs = q.get("optionImages") or []
                stem_txt = str(q.get("question") or "")
                has_stem_tbl = "<table" in stem_txt.lower()
                has_opt_tbl = any("<table" in str(o or "").lower() for o in opts)
                if has_stem_tbl:
                    stem_table_qnums.append(qn)
                    # Verify option-matrix table (<th>Option</th>) is at the VERY END of question text
                    low_st = stem_txt.lower()
                    opt_tbl_pos = low_st.rfind("<table")
                    if opt_tbl_pos != -1 and "<th>option</th>" in low_st[opt_tbl_pos:]:
                        end_tbl = low_st.find("</table>", opt_tbl_pos)
                        if end_tbl != -1:
                            trailing = re.sub(r"<[^>]+>|\s+", "", stem_txt[end_tbl + 8 :])
                            if trailing:
                                opt_table_not_last.append(qn)
                if has_opt_tbl:
                    opt_table_qnums.append(qn)
                if len(opts) != 4:
                    bad_opts.append(qn)
                else:
                    for oi_idx, opt_txt in enumerate(opts):
                        has_oi = oi_idx < len(opt_imgs) and bool(opt_imgs[oi_idx])
                        if not str(opt_txt or "").strip() and not has_oi:
                            bad_opts.append(qn)
                            break

                stem_imgs = ([q["image_url"]] if q.get("image_url") else []) + list(q.get("images") or [])
                all_refs = stem_imgs + [x for x in opt_imgs if x]
                if not all_refs and VISUAL_REF_RE.search(stem_txt):
                    missing_media.append(qn)
                if not has_stem_tbl and not has_opt_tbl and not opt_imgs and TABLE_REF_RE.search(stem_txt):
                    missing_tables.append(qn)

                # Check duplicate identical image content reused across DIFFERENT questions
                # and suspicious aspect ratios (e.g. tall text strips from bad bboxes)
                for ref in all_refs:
                    s = str(ref or "").strip()
                    if not s:
                        continue
                    digest = ""
                    if s.startswith("data:"):
                        digest = hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]
                    else:
                        fp = out_dir / s
                        if fp.is_file():
                            digest = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]
                            if _crop_looks_suspicious(fp):
                                cur_pl = final.get("images_right_place", "OK")
                                note = f"Bad crop ratio Q#: {qn}"
                                final["images_right_place"] = note if cur_pl.upper() == "OK" else f"{cur_pl}; Q#{qn}"
                    if digest:
                        prev_q = hash_to_q.get(digest)
                        if prev_q is not None and prev_q != qn:
                            dup_img_qs.append(qn)
                        else:
                            hash_to_q[digest] = qn

    def _merge(key: str, local_bad: list[int], label: str) -> None:
        if local_bad:
            local_note = f"{label}: {_fmt_qlist(local_bad, 10)}"
            cur = final.get(key, "OK")
            final[key] = local_note if cur.upper() == "OK" else f"{local_note}; {cur}"

    _merge("options_match", bad_opts, "Issue Q#")
    _merge("required_media_present", missing_media, "Missing Q#")
    _merge("no_misplaced_images", dup_img_qs, "Dup img Q#")
    _merge("tables_ok", missing_tables, "No table Q#")
    _merge("opt_table_last", opt_table_not_last, "Trailing txt Q#")
    return final, sorted(set(stem_table_qnums)), sorted(set(opt_table_qnums))


def _build_rich_table_html(
    chapter_title: str,
    elapsed_text: str,
    total_q: int,
    missing_qs: list[int],
    missing_ak: list[int],
    topic_count: int,
    svg_qnums: list[int],
    crop_qnums: list[int],
    table_qnums: list[int],
    opt_table_qnums: list[int],
    checks: dict[str, str],
    usage_line: str,
) -> str:
    import html as _html

    def _c_status(val: str) -> tuple[str, str]:
        s = (val or "OK").strip()
        if s.upper() == "OK":
            return "OK", "Confirmed"
        return "CHECK", (s[:38] + "…" if len(s) > 39 else s)

    q_status = "OK" if not missing_qs else f"MISS {len(missing_qs)}"
    rows = [
        ("Total Questions", str(total_q), q_status),
        ("Total Topics", str(topic_count), "OK"),
        ("SVG Qs", str(len(svg_qnums)), _fmt_qlist(svg_qnums)),
        ("Real Image Qs", str(len(crop_qnums)), _fmt_qlist(crop_qnums)),
        ("Table Qs (Stem)", str(len(table_qnums)), _fmt_qlist(table_qnums)),
        ("Table Qs (Options)", str(len(opt_table_qnums)), _fmt_qlist(opt_table_qnums)),
    ]
    if missing_qs:
        rows.append(("Missing Q#", str(len(missing_qs)), _fmt_qlist(missing_qs)))
    if missing_ak:
        rows.append(("Missing AK", str(len(missing_ak)), _fmt_qlist(missing_ak)))

    for label, key in (
        ("Options Match", "options_match"),
        ("Images Right Place", "images_right_place"),
        ("Req. Image & SVG", "required_media_present"),
        ("No Misplaced Img", "no_misplaced_images"),
        ("Tables Converted", "tables_ok"),
        ("Opt. Table Last", "opt_table_last"),
    ):
        st, detail = _c_status(checks.get(key, "OK"))
        rows.append((label, st, detail))

    w1 = max(len("Metric"), *(len(r[0]) for r in rows))
    w2 = max(len("Status"), *(len(r[1]) for r in rows))
    w3 = max(len("Details / Q#"), *(len(r[2]) for r in rows))
    sep = f"+-{'-' * w1}-+-{'-' * w2}-+-{'-' * w3}-+"
    lines = [
        sep,
        f"| {'Metric':<{w1}} | {'Status':>{w2}} | {'Details / Q#':<{w3}} |",
        sep,
    ]
    for m, c, d in rows:
        lines.append(f"| {m:<{w1}} | {c:>{w2}} | {d:<{w3}} |")
    lines.append(sep)
    header = f"<b>✅ {_html.escape(chapter_title)}</b> (Gemini · {_html.escape(elapsed_text)})"
    footer = f"<i>{_html.escape(usage_line)}</i>"
    return f"{header}\n<pre>{_html.escape(chr(10).join(lines))}</pre>\n{footer}"


def _build_zip(out_dir: Path, slug: str) -> Path:
    zip_path = out_dir.parent / f"{slug}.zip"
    if zip_path.is_file():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in (f"{slug}.json", f"{slug}.html"):
            fp = out_dir / fname
            if fp.is_file():
                zf.write(fp, arcname=fname)
        imgs_dir = out_dir / "images"
        if imgs_dir.is_dir():
            for img in sorted(imgs_dir.iterdir()):
                if img.is_file():
                    zf.write(img, arcname=f"images/{img.name}")
    return zip_path


def _run_mineru_pdf(pdf_path: Path, ocr_root: Path, emit: Callable[[str], None], label: str) -> Path | None:
    ocr_dir = ocr_root / pdf_path.stem
    if list(ocr_dir.glob("*_content_list.json")):
        return ocr_dir
    emit(f"⏳ Running MinerU on {label}: `{pdf_path.name}`...")
    parse_cmd = [
        sys.executable,
        str(ROOT_DIR / "parse_mineru.py"),
        str(pdf_path),
        "--model-version",
        "vlm",
        "--ocr",
        "true",
        "--output-dir",
        str(ocr_root),
        "--optimize-dpi",
        "0",
        "--per-file",
        "--prefer-chunks",
        "--chunk-max-pages",
        "1",
    ]
    proc = subprocess.run(parse_cmd, cwd=str(ROOT_DIR), check=False)
    if proc.returncode != 0:
        emit(f"⚠️ MinerU failed on {label} (`{pdf_path.name}`).")
        return None
    return ocr_dir if list(ocr_dir.glob("*_content_list.json")) else None


def run_ai_v2_pipeline(
    pdf_path: Path,
    work_dir: Path,
    chapter_title: str,
    on_status: Callable[[str], None] | None = None,
    pages_per_batch: int = 3,
    crop_dpi: int = 300,
    cropper_key: str = "none",
    api_keys: list[str] | str | None = None,
    allow_env_keys: bool = True,
    quota_file: Path | None = None,
    selected_models: list[str] | None = None,
    output_mode: str = "quizzy",
    ak_pdf_path: Path | None = None,
    sol_pdf_path: Path | None = None,
    provider: str = "auto",
    openrouter_api_keys: list[str] | str | None = None,
    selected_openrouter_models: list[str] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    load_dotenv_light(ROOT_DIR / ".env")
    os.environ.setdefault("SKIP_RAPIDOCR", "1")

    pdf_path = pdf_path.resolve()
    ocr_root = work_dir / "ocr"
    out_dir = work_dir / "quizzy"
    imgs_dir = out_dir / "images"
    svg_tmp_dir = work_dir / "_svg_crops"
    ocr_root.mkdir(parents=True, exist_ok=True)
    imgs_dir.mkdir(parents=True, exist_ok=True)
    svg_tmp_dir.mkdir(parents=True, exist_ok=True)

    def emit(msg: str) -> None:
        print(msg, flush=True)
        if on_status:
            try:
                on_status(msg)
            except Exception:
                pass

    # Step 1: MinerU VLM draft (text + layout aid)
    emit(f"⏳ [AI v2] Step 1/4: Running MinerU draft on `{pdf_path.name}`...")
    ocr_dir = ocr_root / pdf_path.stem
    if not list(ocr_dir.glob("*_content_list.json")):
        parse_cmd = [
            sys.executable,
            str(ROOT_DIR / "parse_mineru.py"),
            str(pdf_path),
            "--model-version",
            "vlm",
            "--ocr",
            "true",
            "--output-dir",
            str(ocr_root),
            "--optimize-dpi",
            "0",
            "--per-file",
            "--prefer-chunks",
            "--chunk-max-pages",
            "1",
        ]
        proc = subprocess.run(parse_cmd, cwd=str(ROOT_DIR), check=False)
        if proc.returncode != 0:
            emit("⚠️ MinerU draft failed; continuing with pure Vision AI extraction from PDF pages.")
    if not list(ocr_dir.glob("*_content_list.json")):
        ocr_dir = None  # type: ignore[assignment]

    initial_quota: dict[str, Any] | None = None
    if quota_file is not None and quota_file.is_file():
        try:
            initial_quota = json.loads(quota_file.read_text(encoding="utf-8"))
        except Exception:
            initial_quota = None

    def _flush_quota(state: dict[str, Any] | None = None) -> None:
        if quota_file is not None:
            try:
                quota_file.parent.mkdir(parents=True, exist_ok=True)
                payload = state if state is not None else router.export_quota_state()
                quota_file.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
            except OSError:
                pass

    # Step 2: 3-page batched AI extraction with Gemini / OpenRouter :free routing
    router = create_router(
        provider=provider,
        pace_seconds=float(os.environ.get("AI_V2_PACE_SECONDS", "3")),
        on_status=emit,
        api_keys=api_keys,
        openrouter_api_keys=openrouter_api_keys,
        allow_env_keys=allow_env_keys,
        quota_state=initial_quota,
        selected_models=selected_models,
        selected_openrouter_models=selected_openrouter_models,
    )
    if not router.has_any_provider():
        raise RuntimeError(
            "No AI API key available! Set Gemini with /apikey <KEY> or OpenRouter with /orkey <KEY>."
        )

    is_partial = False
    partial_error = ""
    partial_files: list[str] = []
    partial_items: list[dict[str, str]] = []
    partial_last_page = 0
    partial_remaining: list[int] = []
    total_q_pages = 0
    verify_fixes = 0
    ai_checks: dict[str, str] = {
        "options_match": "OK",
        "images_right_place": "OK",
        "required_media_present": "OK",
        "no_misplaced_images": "OK",
        "tables_ok": "OK",
        "opt_table_last": "OK",
    }

    try:
        ordered_qs, ak_map, pages_scanned = extract_pdf_in_batches(
            pdf_path=pdf_path,
            ocr_dir=ocr_dir,
            chapter_title=chapter_title,
            router=router,
            work_dir=work_dir,
            pages_per_batch=int(os.environ.get("AI_V2_PAGES_PER_BATCH", str(pages_per_batch))),
            on_status=emit,
        )
        total_q_pages = pages_scanned

        # Step 2b: Strong-tier accuracy verification, auto-fix & 4-point audit pass (low-RAM capped)
        ordered_qs, ak_map, verify_fixes, ai_checks = _verify_and_fix_with_strong_ai(
            pdf_path=pdf_path,
            ordered_qs=ordered_qs,
            ak_map=ak_map,
            router=router,
            work_dir=work_dir,
            pages_scanned=pages_scanned,
            emit=emit,
        )
    except PartialExtractionError as pe:
        is_partial = True
        partial_error = str(pe)
        ordered_qs = pe.ordered_qs
        ak_map = pe.ak_map
        partial_last_page = pe.last_page_done
        total_q_pages = pe.total_pages
        partial_remaining = pe.remaining_pages
        pages_scanned = max(1, pe.last_page_done)
        _flush_quota()
        emit(
            f"⚠️ Stopped after page {partial_last_page}/{total_q_pages} ({len(ordered_qs)} Qs saved). "
            "Packaging partial progress + AI chat resume prompt..."
        )
        p_slug = slugify(chapter_title)
        raw_cl, raw_md = _load_mineru_data(ocr_dir)
        bundle_zip_p = out_dir / f"{p_slug}_mineru_bundle.zip"
        has_bundle = _build_mineru_bundle_zip(ocr_dir, bundle_zip_p, p_slug)

        partial_items: list[dict[str, str]] = []
        if has_bundle:
            partial_items.append(
                {
                    "path": str(bundle_zip_p),
                    "caption": f"🗄️ Bundle ZIP (keep for /build): {bundle_zip_p.name}",
                }
            )
            partial_files.append(str(bundle_zip_p))

        resume_prompt = build_ai_chat_prompt(
            chapter_title=chapter_title,
            output_mode=output_mode,
            partial_info={
                "last_page_done": partial_last_page,
                "total_pages": total_q_pages,
                "remaining_pages": partial_remaining,
                "questions_done": len(ordered_qs),
            },
        )
        partial_json_p = out_dir / f"{p_slug}_partial_progress.json"
        partial_payload = build_partial_progress_payload(
            chapter_title=chapter_title,
            ordered_qs=ordered_qs,
            ak_map=ak_map,
            last_page_done=partial_last_page,
            total_pages=total_q_pages,
            remaining_pages=partial_remaining,
            output_mode=output_mode,
            error_reason=partial_error,
            instructions=resume_prompt,
            mineru_content_list=raw_cl,
            mineru_markdown=raw_md,
        )
        partial_json_p.write_text(json.dumps(partial_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        chunk_pages_size = 6
        rem_sorted = sorted({int(p) for p in (partial_remaining or []) if int(p) > 0})
        if len(rem_sorted) > chunk_pages_size and pdf_path.is_file():
            chunks_meta = _build_pdf_json_chunks(
                pdf_path=pdf_path,
                export_dir=out_dir / "chunks",
                slug=p_slug,
                chapter_title=chapter_title,
                output_mode=output_mode,
                page_numbers=rem_sorted,
                total_pages=total_q_pages or len(rem_sorted),
                raw_cl=raw_cl,
                raw_md=raw_md,
                chunk_size=chunk_pages_size,
                partial_qs=ordered_qs,
                partial_ak=ak_map,
                partial_info={
                    "last_page_done": partial_last_page,
                    "total_pages": total_q_pages,
                    "remaining_pages": rem_sorted,
                    "questions_done": len(ordered_qs),
                },
            )
            for cm in chunks_meta:
                partial_items.append(
                    {
                        "path": cm["pdf_path"],
                        "caption": f"📤 Chunk {cm['index']}/{cm['total']} (pages {cm['pages_label']}) — PDF",
                    }
                )
                partial_items.append(
                    {
                        "path": cm["json_path"],
                        "caption": f"📤 Chunk {cm['index']}/{cm['total']} (pages {cm['pages_label']}) — JSON (with prompt + MinerU)",
                    }
                )
                partial_files.extend([cm["pdf_path"], cm["json_path"]])
        else:
            partial_items.append(
                {
                    "path": str(partial_json_p),
                    "caption": f"📤 Upload to Gemini (with your PDF): {partial_json_p.name}",
                }
            )
            partial_files.append(str(partial_json_p))
    except Exception:
        _flush_quota()
        raise

    # Step 3: Prefer MinerU real crops; else 300-DPI crop of Gemini-native box_2d + sanity re-box guard
    emit(f"✂️ [AI v2] Step 3/4: Cropping figures (MinerU-first, {crop_dpi} DPI fallback + sanity check)...")
    svg_tasks: list[dict[str, Any]] = []
    crop_count = 0
    reboxed_count = 0
    rebox_tmp = work_dir / "_rebox_pngs"
    doc = fitz.open(pdf_path)
    try:
        for q in ordered_qs:
            qn = int(q["n"])
            resolved_si: list[str] = []
            for idx, item in enumerate(q.get("si") or []):
                fname = f"q{qn:03d}_s{idx}.png"
                dest = imgs_dir / fname
                if _save_visual_item_300dpi(doc, item, dest):
                    if _crop_looks_suspicious(dest) and not item.get("img_path"):
                        if _rebox_suspicious_crop(doc, router, int(item["p"]), q["q"], str(item.get("d") or "figure"), dest, rebox_tmp):
                            reboxed_count += 1
                    crop_count += 1
                    rel = f"images/{fname}"
                    resolved_si.append(rel)
                    if item.get("k") == "svg":
                        svg_tasks.append({"id": f"q{qn:03d}_s{idx}", "png_path": dest, "context": item.get("d") or q["q"][:80]})
            q["_resolved_si"] = resolved_si

            resolved_oi: list[str | None] | None = None
            if q.get("oi"):
                resolved_oi = []
                for oi_idx, item in enumerate(q["oi"]):
                    if not item:
                        resolved_oi.append(None)
                        continue
                    fname = f"q{qn:03d}_o{oi_idx}.png"
                    dest = imgs_dir / fname
                    if _save_visual_item_300dpi(doc, item, dest):
                        if _crop_looks_suspicious(dest) and not item.get("img_path"):
                            if _rebox_suspicious_crop(doc, router, int(item["p"]), q["q"], str(item.get("d") or f"Q.{qn} option {chr(97+oi_idx)}"), dest, rebox_tmp):
                                reboxed_count += 1
                        crop_count += 1
                        resolved_oi.append(f"images/{fname}")
                        if item.get("k") == "svg":
                            svg_tasks.append({"id": f"q{qn:03d}_o{oi_idx}", "png_path": dest, "context": item.get("d") or f"Q.{qn} option {chr(97+oi_idx)}"})
                    else:
                        resolved_oi.append(None)
                if not any(resolved_oi):
                    resolved_oi = None
            q["_resolved_oi"] = resolved_oi
    finally:
        doc.close()
        shutil.rmtree(rebox_tmp, ignore_errors=True)
    # Flush quota after Step 3 so AI call counts from Step 2 are persisted
    # even if Step 4 or later steps fail.
    _flush_quota()
    if reboxed_count:
        emit(f"🔁 Re-cropped {reboxed_count} suspicious image(s) using single-page Gemini box_2d.")

    # Step 4: Separate SVG pass (ONLY for k='svg' items; falls back to 300-DPI PNG on error!)
    svg_uris: dict[str, str] = {}
    svg_ok = 0
    svg_fallback = 0
    enable_svg = os.environ.get("AI_V2_ENABLE_SVG", "1").strip().lower() not in ("0", "false", "no")
    try:
        if enable_svg and svg_tasks:
            emit(f"🎨 [AI v2] Step 4/4: Converting {len(svg_tasks)} diagram(s)/graph(s) to vector SVG...")
            svg_uris, svg_ok, svg_fallback = generate_svgs_for_items(router, svg_tasks, batch_size=4)
    finally:
        _flush_quota()
    shutil.rmtree(svg_tmp_dir, ignore_errors=True)

    # Assemble standard QUIZZY JSON from compact schema
    topic_order: list[str] = []
    topic_buckets: dict[str, list[dict[str, Any]]] = {}
    missing_ak: list[int] = []
    diagram_qs = 0
    total_visuals = 0
    svg_qnums_set: set[int] = set()
    crop_qnums_set: set[int] = set()

    for q in ordered_qs:
        qn = int(q["n"])
        tname = str(q.get("t") or chapter_title).strip()
        correct = ak_map.get(qn, q.get("a"))
        if correct not in (0, 1, 2, 3):
            missing_ak.append(qn)

        final_si: list[str] = []
        for idx, rel in enumerate(q.get("_resolved_si") or []):
            tid = f"q{qn:03d}_s{idx}"
            if tid in svg_uris:
                final_si.append(svg_uris[tid])
                svg_qnums_set.add(qn)
                try:
                    (out_dir / rel).unlink()
                except OSError:
                    pass
            else:
                final_si.append(rel)
                crop_qnums_set.add(qn)

        final_oi: list[str | None] | None = None
        if q.get("_resolved_oi"):
            final_oi = []
            for oi_idx, rel in enumerate(q["_resolved_oi"]):
                if not rel:
                    final_oi.append(None)
                    continue
                tid = f"q{qn:03d}_o{oi_idx}"
                if tid in svg_uris:
                    final_oi.append(svg_uris[tid])
                    svg_qnums_set.add(qn)
                    try:
                        (out_dir / rel).unlink()
                    except OSError:
                        pass
                else:
                    final_oi.append(rel)
                    crop_qnums_set.add(qn)

        n_vis = len(final_si) + (sum(1 for x in final_oi if x) if final_oi else 0)
        if n_vis > 0:
            diagram_qs += 1
            total_visuals += n_vis

        q_obj: dict[str, Any] = {
            "id": str(uuid.uuid5(UUID_NS, f"{chapter_title}::{qn}::{q['q'][:80]}")),
            "originalNumber": qn,
            "originalOrder": qn,
            "type": "mcq",
            "chapter": chapter_title,
            "category": chapter_title,
            "topic": tname,
            "subtopic": tname,
            "sub_category": tname,
            "exam_name": None,
            "question": q["q"],
            "image_url": final_si[0] if len(final_si) == 1 else None,
            "images": final_si if len(final_si) > 1 else None,
            "options": q["o"],
            "correct": correct,
            "answer": None,
            "explanation": "",
        }
        if final_oi:
            q_obj["optionImages"] = final_oi

        if tname not in topic_buckets:
            topic_order.append(tname)
            topic_buckets[tname] = []
        topic_buckets[tname].append(q_obj)

    slug = slugify(chapter_title)
    quizzy_json: dict[str, Any] = {
        "id": slug,
        "name": chapter_title,
        "displayName": chapter_title,
        "description": f"{chapter_title} · {len(ordered_qs)} Questions",
        "chapters": [
            {
                "id": slug,
                "name": chapter_title,
                "topics": [{"topic": tn, "questions": topic_buckets[tn]} for tn in topic_order],
            }
        ],
    }

    # Optional old/new Allen full-crop pass for questions that STILL have >1 real raster image
    full_cropped_qnums: list[int] = []
    if cropper_key in ("old_allen", "new_allen"):
        from ai_v2.allen_crop import apply_allen_full_crops_v2

        emit(f"✂️ [AI v2] Checking >1 real-image questions with {cropper_key}...")
        full_cropped_qnums = apply_allen_full_crops_v2(
            pdf_path=pdf_path,
            cropper_key=cropper_key,
            quizzy_json=quizzy_json,
            out_dir=out_dir,
        )
        if full_cropped_qnums:
            crop_qnums_set.update(full_cropped_qnums)
            svg_qnums_set.difference_update(full_cropped_qnums)

    # Merge optional separate Answer Key PDF and/or Solutions PDF
    ak_from_ak_pdf: dict[int, int] = {}
    ak_from_sol_pdf: dict[int, int] = {}
    sol_text_map: dict[int, str] = {}
    sol_img_map: dict[int, str] = {}
    if ak_pdf_path is not None and ak_pdf_path.is_file():
        if ak_pdf_path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            emit(f"🔑 Reading Answer Key image `{ak_pdf_path.name}` with Gemini Vision...")
            ak_from_ak_pdf = parse_answer_key_from_image(ak_pdf_path.resolve(), router)
            emit(f"🔑 Parsed {len(ak_from_ak_pdf)} answer(s) from Answer Key image.")
        else:
            ak_ocr = _run_mineru_pdf(ak_pdf_path.resolve(), ocr_root / "ak", emit, "Answer Key PDF")
            ak_from_ak_pdf = parse_answer_key_from_mineru(ak_ocr)
            emit(f"🔑 Parsed {len(ak_from_ak_pdf)} answer(s) from Answer Key PDF.")
    if sol_pdf_path is not None and sol_pdf_path.is_file():
        sol_ocr = _run_mineru_pdf(sol_pdf_path.resolve(), ocr_root / "sol", emit, "Solutions PDF")
        ak_from_sol_pdf, sol_text_map, sol_img_map = parse_solutions_from_mineru(sol_ocr)
        emit(
            f"💡 Parsed {len(sol_text_map)} solution(s) + {len(ak_from_sol_pdf)} answer(s) "
            "from Solutions PDF (supports table & inline `1] a` format)."
        )
    if ak_from_ak_pdf or ak_from_sol_pdf or sol_text_map or sol_img_map:
        ans_app, sol_app = merge_ak_and_solutions_into_quizzy(
            quizzy_json,
            ak_from_ak_pdf=ak_from_ak_pdf,
            ak_from_sol_pdf=ak_from_sol_pdf,
            sol_text_map=sol_text_map,
            sol_img_map=sol_img_map,
            out_dir=out_dir,
        )
        # Recompute missing_ak after merging AK/Solutions PDFs
        missing_ak = [
            int(q.get("originalNumber") or 0)
            for ch in quizzy_json.get("chapters") or []
            for t in ch.get("topics") or []
            for q in t.get("questions") or []
            if q.get("correct") not in (0, 1, 2, 3)
        ]
        emit(f"🔗 Merged {ans_app} answer key(s) & {sol_app} solution(s) into questions.")

    json_path = out_dir / f"{slug}.json"
    html_path = out_dir / f"{slug}.html"
    if (output_mode or "").lower() == "test":
        final_json_obj = quizzy_json_to_custom_test_data(quizzy_json, test_name=chapter_title)
        json_path.write_text(json.dumps(final_json_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        write_custom_test_html(final_json_obj, html_path, asset_base_dir=out_dir, embed_images=True)
    else:
        json_path.write_text(json.dumps(quizzy_json, ensure_ascii=False, indent=2), encoding="utf-8")
        write_question_cafe_html(quizzy_json, html_path, asset_base_dir=out_dir, embed_images=True)
    zip_path = _build_zip(out_dir, slug)

    qnums = [int(q["n"]) for q in ordered_qs]
    missing_q_nums = sorted(set(range(1, max(qnums) + 1)) - set(qnums)) if qnums else []
    elapsed_s = time.time() - t0
    gc.collect()

    final_checks, table_qnums, opt_table_qnums = _run_local_quality_checks(quizzy_json, out_dir, ai_checks)

    svg_qnums = sorted(svg_qnums_set)
    crop_qnums = sorted(crop_qnums_set)
    summary_html = _build_rich_table_html(
        chapter_title=chapter_title,
        elapsed_text=_format_elapsed(elapsed_s),
        total_q=len(ordered_qs),
        missing_qs=missing_q_nums,
        missing_ak=missing_ak,
        topic_count=len(topic_order),
        svg_qnums=svg_qnums,
        crop_qnums=crop_qnums,
        table_qnums=table_qnums,
        opt_table_qnums=opt_table_qnums,
        checks=final_checks,
        usage_line=router.format_usage_line() + (f" | auto-fixes: {verify_fixes}" if verify_fixes else ""),
    )

    return {
        "ok": True,
        "partial": is_partial,
        "partial_error": partial_error[:400] if is_partial else "",
        "partial_last_page": partial_last_page,
        "total_pages": total_q_pages,
        "partial_remaining": partial_remaining,
        "partial_files": partial_files,
        "partial_items": partial_items,
        "pdf_name": pdf_path.name,
        "chapter": chapter_title,
        "slug": slug,
        "mode": "test_v2" if (output_mode or "").lower() == "test" else "gemini_v2",
        "elapsed_seconds": round(elapsed_s, 1),
        "elapsed_text": _format_elapsed(elapsed_s),
        "total_questions": len(ordered_qs),
        "topics": topic_order,
        "svg_qnums": svg_qnums,
        "crop_qnums": crop_qnums,
        "table_qnums": table_qnums,
        "opt_table_qnums": opt_table_qnums,
        "missing_q_nums": missing_q_nums,
        "missing_ak": missing_ak,
        "checks": final_checks,
        "verify_fixes": verify_fixes,
        "html_path": str(html_path),
        "json_path": str(json_path),
        "zip_path": str(zip_path),
        "quota_text": router.format_usage_line(),
        "compact_summary_html": summary_html,
        "compact_summary": (
            f"{'⚠️ PARTIAL' if is_partial else '✅'} {chapter_title} | Qs: {len(ordered_qs)} | Topics: {len(topic_order)} | "
            f"SVG Qs: {len(svg_qnums)} | Real Image Qs: {len(crop_qnums)} | "
            f"Tables: {len(table_qnums)} stem / {len(opt_table_qnums)} opt | "
            f"Opts: {final_checks['options_match']} | Place: {final_checks['images_right_place']} | "
            f"ReqMedia: {final_checks['required_media_present']} | NoMisplaced: {final_checks['no_misplaced_images']} | "
            f"TablesOK: {final_checks['tables_ok']}"
        ),
    }


def _load_mineru_data(ocr_dir: Path | None) -> tuple[Any | None, str | None]:
    """Load raw MinerU content_list JSON and markdown text from ocr_dir."""
    if ocr_dir is None or not ocr_dir.is_dir():
        return None, None
    raw_cl: Any | None = None
    raw_md: str | None = None
    cl_files = sorted(ocr_dir.glob("*_content_list.json"))
    if cl_files:
        try:
            raw_cl = json.loads(cl_files[0].read_text(encoding="utf-8"))
        except Exception:
            raw_cl = cl_files[0].read_text(encoding="utf-8", errors="ignore")
    md_files = sorted(ocr_dir.glob("*.md"))
    if md_files:
        raw_md = md_files[0].read_text(encoding="utf-8", errors="ignore")
    return raw_cl, raw_md


def _build_mineru_bundle_zip(
    ocr_dir: Path | None,
    dst_zip: Path,
    slug: str,
    include_pdf: Path | None = None,
) -> bool:
    """Create ONE zip holding MinerU images + .md + raw content_list.json (+ optional source PDF for P7).
    `/build` extracts images/* from this zip automatically and ignores .md/.json/.pdf."""
    if ocr_dir is None or not ocr_dir.is_dir():
        return False
    added = 0
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        cl_files = sorted(ocr_dir.glob("*_content_list.json"))
        if cl_files:
            zf.write(cl_files[0], arcname=f"{slug}_content_list.json")
            added += 1
        md_files = sorted(ocr_dir.glob("*.md"))
        if md_files:
            zf.write(md_files[0], arcname=f"{slug}_mineru.md")
            added += 1
        imgs_dir = ocr_dir / "images"
        if imgs_dir.is_dir():
            for img in sorted(imgs_dir.iterdir()):
                if img.is_file():
                    zf.write(img, arcname=f"images/{img.name}")
                    added += 1
        if include_pdf is not None and include_pdf.is_file():
            zf.write(include_pdf, arcname=f"{slug}.pdf")
            added += 1
    if added == 0:
        try:
            dst_zip.unlink()
        except OSError:
            pass
        return False
    return True


def _filter_mineru_for_pages(raw_cl: Any | None, page_numbers_1based: list[int]) -> Any | None:
    """Keep only MinerU content_list blocks matching the given 1-based PDF pages."""
    if not isinstance(raw_cl, list):
        return raw_cl
    allowed_0based = {p - 1 for p in page_numbers_1based}
    return [b for b in raw_cl if isinstance(b, dict) and b.get("page_idx") in allowed_0based]


def _format_page_range_label(page_numbers: list[int]) -> str:
    if not page_numbers:
        return "?"
    if len(page_numbers) == 1:
        return str(page_numbers[0])
    if page_numbers == list(range(page_numbers[0], page_numbers[-1] + 1)):
        return f"{page_numbers[0]}-{page_numbers[-1]}"
    return ",".join(str(p) for p in page_numbers)


def _build_pdf_json_chunks(
    pdf_path: Path,
    export_dir: Path,
    slug: str,
    chapter_title: str,
    output_mode: str,
    page_numbers: list[int],
    total_pages: int,
    raw_cl: Any | None,
    raw_md: str | None,
    chunk_size: int = 6,
    partial_qs: list[dict[str, Any]] | None = None,
    partial_ak: dict[int, int] | None = None,
    partial_info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Split selected 1-based PDF pages into `chunk_size`-page PDF + JSON pairs,
    each JSON containing tailored instructions + matching MinerU draft blocks."""
    export_dir.mkdir(parents=True, exist_ok=True)
    groups = [page_numbers[i : i + chunk_size] for i in range(0, len(page_numbers), chunk_size)]
    total_chunks = len(groups)
    out_chunks: list[dict[str, Any]] = []

    with fitz.open(pdf_path) as src_doc:
        src_len = len(src_doc)
        for idx, pages in enumerate(groups, start=1):
            label = _format_page_range_label(pages)
            pdf_out = export_dir / f"chunk_{idx}_of_{total_chunks}_{slug}.pdf"
            json_out = export_dir / f"chunk_{idx}_of_{total_chunks}_{slug}.json"

            chunk_doc = fitz.open()
            try:
                for p1 in pages:
                    p0 = p1 - 1
                    if 0 <= p0 < src_len:
                        chunk_doc.insert_pdf(src_doc, from_page=p0, to_page=p0)
                chunk_doc.save(str(pdf_out), deflate=True)
            finally:
                chunk_doc.close()

            chunk_info = {
                "chunk_index": idx,
                "total_chunks": total_chunks,
                "page_range": label,
                "total_pages": total_pages,
            }
            prompt_txt = build_ai_chat_prompt(
                chapter_title=chapter_title,
                output_mode=output_mode,
                partial_info=partial_info if idx == 1 else None,
                chunk_info=chunk_info,
            )
            filtered_cl = _filter_mineru_for_pages(raw_cl, pages)
            payload: dict[str, Any] = {
                "instructions": prompt_txt,
                "chunk_info": chunk_info,
                "chapter": chapter_title,
                "output_mode": output_mode,
            }
            if idx == 1 and partial_qs is not None:
                payload["qs"] = partial_qs
                payload["ak"] = {str(k): int(v) for k, v in sorted((partial_ak or {}).items())}
            if filtered_cl is not None:
                payload["mineru_content_list"] = filtered_cl
            elif raw_md:
                payload["mineru_markdown"] = raw_md
            json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

            out_chunks.append(
                {
                    "index": idx,
                    "total": total_chunks,
                    "pages_label": label,
                    "pdf_path": str(pdf_out),
                    "json_path": str(json_out),
                }
            )
    return out_chunks


def run_mineru_only_pipeline(
    pdf_path: Path,
    work_dir: Path,
    chapter_title: str,
    on_status: Callable[[str], None] | None = None,
    output_mode: str = "quizzy",
) -> dict[str, Any]:
    """Run ONLY MinerU on the PDF and return its `.json`, `.md`, images zip, and ready AI chat prompt."""
    t0 = time.time()
    load_dotenv_light(ROOT_DIR / ".env")
    os.environ.setdefault("SKIP_RAPIDOCR", "1")
    pdf_path = pdf_path.resolve()
    ocr_root = work_dir / "ocr"
    export_dir = work_dir / "mnet_export"
    ocr_root.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    def emit(msg: str) -> None:
        print(msg, flush=True)
        if on_status:
            try:
                on_status(msg)
            except Exception:
                pass

    emit(f"⏳ [MinerU Only] Extracting `{pdf_path.name}` with MinerU...")
    ocr_dir = ocr_root / pdf_path.stem
    parse_cmd = [
        sys.executable,
        str(ROOT_DIR / "parse_mineru.py"),
        str(pdf_path),
        "--model-version",
        "vlm",
        "--ocr",
        "true",
        "--output-dir",
        str(ocr_root),
        "--optimize-dpi",
        "0",
        "--per-file",
        "--prefer-chunks",
        "--chunk-max-pages",
        "1",
    ]
    proc = subprocess.run(parse_cmd, cwd=str(ROOT_DIR), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"MinerU failed with exit code {proc.returncode}")

    slug = slugify(chapter_title)
    files_to_send: list[str] = []
    send_items: list[dict[str, str]] = []

    raw_cl, raw_md = _load_mineru_data(ocr_dir)
    bundle_zip_p = export_dir / f"{slug}_mineru_bundle.zip"
    has_bundle = _build_mineru_bundle_zip(ocr_dir, bundle_zip_p, slug)
    if has_bundle:
        send_items.append(
            {
                "path": str(bundle_zip_p),
                "caption": f"🗄️ Bundle ZIP (keep for /build): {bundle_zip_p.name}",
            }
        )
        files_to_send.append(str(bundle_zip_p))

    total_pages = 0
    try:
        with fitz.open(pdf_path) as _doc:
            total_pages = len(_doc)
    except Exception:
        total_pages = 0

    chunk_size = 6
    if total_pages > chunk_size:
        chunks_meta = _build_pdf_json_chunks(
            pdf_path=pdf_path,
            export_dir=export_dir / "chunks",
            slug=slug,
            chapter_title=chapter_title,
            output_mode=output_mode,
            page_numbers=list(range(1, total_pages + 1)),
            total_pages=total_pages,
            raw_cl=raw_cl,
            raw_md=raw_md,
            chunk_size=chunk_size,
        )
        for cm in chunks_meta:
            send_items.append(
                {
                    "path": cm["pdf_path"],
                    "caption": f"📤 Chunk {cm['index']}/{cm['total']} (pages {cm['pages_label']}) — PDF",
                }
            )
            send_items.append(
                {
                    "path": cm["json_path"],
                    "caption": f"📤 Chunk {cm['index']}/{cm['total']} (pages {cm['pages_label']}) — JSON (with prompt + MinerU)",
                }
            )
            files_to_send.extend([cm["pdf_path"], cm["json_path"]])
        summary_msg = (
            f"📦 MinerU Complete: {chapter_title} ({_format_elapsed(time.time() - t0)}, {total_pages} pages)\n"
            f"Split into {len(chunks_meta)} chunk(s) of up to {chunk_size} pages so Gemini won't truncate!\n\n"
            "• Keep `*_mineru_bundle.zip` for `/build` later (do NOT upload it to Gemini).\n"
            "• Upload each chunk pair (PDF + matching JSON) to Gemini chat one chunk at a time.\n"
            "• When done, send the final merged `.json` back here with `/build`!"
        )
    else:
        ai_prompt = build_ai_chat_prompt(chapter_title=chapter_title, output_mode=output_mode)
        dst_cl = export_dir / f"{slug}_mineru.json"
        wrapped_mineru: dict[str, Any] = {
            "instructions": ai_prompt,
            "chapter": chapter_title,
            "output_mode": output_mode,
        }
        if raw_cl is not None:
            wrapped_mineru["mineru_content_list"] = raw_cl
        elif raw_md:
            wrapped_mineru["mineru_markdown"] = raw_md
        dst_cl.write_text(json.dumps(wrapped_mineru, ensure_ascii=False, indent=2), encoding="utf-8")
        send_items.append(
            {
                "path": str(dst_cl),
                "caption": f"📤 Upload to Gemini (with your PDF): {dst_cl.name}",
            }
        )
        files_to_send.append(str(dst_cl))
        summary_msg = (
            f"📦 MinerU Complete: {chapter_title} ({_format_elapsed(time.time() - t0)})\n"
            f"• Keep `{bundle_zip_p.name}` for `/build` later (do NOT upload it to Gemini).\n"
            f"• Upload just 2 files to Gemini chat: your PDF + `{dst_cl.name}` (prompt + MinerU are already inside!).\n"
            "• Then send the final `.json` back here with `/build`!"
        )

    elapsed_s = time.time() - t0
    return {
        "ok": True,
        "mode": "mineru_only",
        "output_mode": output_mode,
        "chapter": chapter_title,
        "slug": slug,
        "elapsed_seconds": round(elapsed_s, 1),
        "elapsed_text": _format_elapsed(elapsed_s),
        "files_to_send": files_to_send,
        "send_items": send_items,
        "compact_summary": summary_msg,
    }


def build_from_json_pipeline(
    json_path: Path,
    work_dir: Path,
    chapter_title: str | None = None,
    output_mode: str = "quizzy",
    images_zip_path: Path | None = None,
) -> dict[str, Any]:
    """Build standalone HTML + ZIP + 4-point summary table directly from an uploaded JSON file."""
    t0 = time.time()
    out_dir = work_dir / "quizzy"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Extract any supplied MinerU images zip safely into out_dir/images/
    extracted_imgs = 0
    if images_zip_path is not None and images_zip_path.is_file():
        imgs_dest = out_dir / "images"
        imgs_dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(images_zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                fname = Path(info.filename).name
                if not fname or Path(fname).suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif"):
                    continue
                (imgs_dest / fname).write_bytes(zf.read(info.filename))
                extracted_imgs += 1

    raw_text = json_path.read_text(encoding="utf-8", errors="ignore").strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw_text, re.DOTALL | re.IGNORECASE)
    if m:
        raw_text = m.group(1).strip()
    payload = json.loads(raw_text)

    custom_test_ready = None
    if isinstance(payload, dict) and isinstance(payload.get("qs"), list) and "chapters" not in payload and "sections" not in payload:
        title = (chapter_title or payload.get("chapter") or json_path.stem).strip()
        ak_map = {int(k): int(v) for k, v in (payload.get("ak") or {}).items() if str(k).isdigit() and v in (0, 1, 2, 3)}
        topic_order: list[str] = []
        topic_buckets: dict[str, list[dict[str, Any]]] = {}
        for q in payload["qs"]:
            if not isinstance(q, dict):
                continue
            qn = int(q.get("n") or q.get("originalNumber") or 0)
            tname = str(q.get("t") or q.get("topic") or title).strip()
            opts = list(q.get("o") or q.get("options") or ["A", "B", "C", "D"])
            while len(opts) < 4:
                opts.append("")
            corr = ak_map.get(qn, q.get("a", q.get("correct")))
            q_obj = {
                "id": str(uuid.uuid5(UUID_NS, f"{title}::{qn}")),
                "originalNumber": qn,
                "originalOrder": qn,
                "type": "mcq",
                "chapter": title,
                "category": title,
                "topic": tname,
                "subtopic": tname,
                "sub_category": tname,
                "exam_name": None,
                "question": str(q.get("q") or q.get("question") or ""),
                "image_url": q.get("image_url"),
                "images": q.get("images"),
                "options": opts[:4],
                "correct": corr if corr in (0, 1, 2, 3) else None,
                "answer": None,
                "explanation": str(q.get("explanation") or ""),
            }
            if tname not in topic_buckets:
                topic_order.append(tname)
                topic_buckets[tname] = []
            topic_buckets[tname].append(q_obj)
        quizzy_json = {
            "id": slugify(title),
            "name": title,
            "displayName": title,
            "description": f"{title} · {sum(len(v) for v in topic_buckets.values())} Questions",
            "chapters": [{"id": slugify(title), "name": title, "topics": [{"topic": tn, "questions": topic_buckets[tn]} for tn in topic_order]}],
        }
    elif isinstance(payload, dict) and isinstance(payload.get("sections"), list):
        title = (chapter_title or payload.get("displayName") or payload.get("name") or json_path.stem).strip()
        output_mode = "test"
        custom_test_ready = payload
        quizzy_json = {
            "id": slugify(title),
            "name": title,
            "displayName": title,
            "chapters": [
                {
                    "id": slugify(s.get("name") or title),
                    "name": s.get("name") or title,
                    "topics": [
                        {
                            "topic": s.get("name") or title,
                            "questions": [
                                {
                                    "originalNumber": q.get("question_number") or i + 1,
                                    "question": q.get("question") or "",
                                    "options": q.get("options") or [],
                                    "correct": q.get("correct"),
                                    "image_url": q.get("image_url"),
                                    "images": q.get("images"),
                                    "optionImages": q.get("optionImages"),
                                }
                                for i, q in enumerate(s.get("questions") or [])
                            ],
                        }
                    ],
                }
                for s in payload.get("sections") or []
            ],
        }
    else:
        title = (chapter_title or payload.get("displayName") or payload.get("name") or json_path.stem).strip()
        payload["id"] = slugify(title)
        payload["name"] = title
        payload["displayName"] = title
        quizzy_json = payload

    slug = slugify(title)
    out_json_p = out_dir / f"{slug}.json"
    out_html_p = out_dir / f"{slug}.html"
    if (output_mode or "").lower() == "test":
        final_obj = quizzy_json_to_custom_test_data(custom_test_ready or quizzy_json, test_name=title)
        out_json_p.write_text(json.dumps(final_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        write_custom_test_html(final_obj, out_html_p, asset_base_dir=out_dir, embed_images=True)
    else:
        out_json_p.write_text(json.dumps(quizzy_json, ensure_ascii=False, indent=2), encoding="utf-8")
        write_question_cafe_html(quizzy_json, out_html_p, asset_base_dir=out_dir, embed_images=True)
    zip_path = _build_zip(out_dir, slug)

    all_qs = [
        q
        for ch in quizzy_json.get("chapters") or []
        for t in ch.get("topics") or []
        for q in t.get("questions") or []
    ]
    qnums = [int(q.get("originalNumber") or 0) for q in all_qs if int(q.get("originalNumber") or 0) > 0]
    missing_q = sorted(set(range(1, max(qnums) + 1)) - set(qnums)) if qnums else []
    missing_ak = [int(q.get("originalNumber") or 0) for q in all_qs if q.get("correct") not in (0, 1, 2, 3)]
    topic_count = sum(len(ch.get("topics") or []) for ch in quizzy_json.get("chapters") or [])
    checks, st_t, opt_t = _run_local_quality_checks(
        quizzy_json,
        out_dir,
        {
            "options_match": "OK",
            "images_right_place": "OK",
            "required_media_present": "OK",
            "no_misplaced_images": "OK",
            "tables_ok": "OK",
            "opt_table_last": "OK",
        },
    )
    svg_qs = sorted(
        {
            int(q.get("originalNumber") or 0)
            for q in all_qs
            if any(str(x or "").startswith("data:image/svg+xml") for x in ([q.get("image_url")] + list(q.get("images") or []) + list(q.get("optionImages") or [])))
        }
    )
    crop_qs = sorted(
        {
            int(q.get("originalNumber") or 0)
            for q in all_qs
            if any(str(x or "").strip() and not str(x or "").startswith("data:image/svg+xml") for x in ([q.get("image_url")] + list(q.get("images") or []) + list(q.get("optionImages") or [])))
        }
    )
    elapsed_s = time.time() - t0
    summary_html = _build_rich_table_html(
        chapter_title=title,
        elapsed_text=_format_elapsed(elapsed_s),
        total_q=len(all_qs),
        missing_qs=missing_q,
        missing_ak=missing_ak,
        topic_count=topic_count,
        svg_qnums=svg_qs,
        crop_qnums=crop_qs,
        table_qnums=st_t,
        opt_table_qnums=opt_t,
        checks=checks,
        usage_line=(
            f"Built from uploaded JSON (0 AI calls!)"
            + (f" | paired {extracted_imgs} image(s) from zip" if extracted_imgs else "")
        ),
    )
    return {
        "ok": True,
        "mode": "build_json",
        "output_mode": output_mode,
        "chapter": title,
        "slug": slug,
        "html_path": str(out_html_p),
        "json_path": str(out_json_p),
        "zip_path": str(zip_path),
        "compact_summary_html": summary_html,
        "compact_summary": f"✅ Built {title} from JSON ({len(all_qs)} Qs)",
    }


def run_v3_mineru_draft_pipeline(
    pdf_path: Path,
    work_dir: Path,
    chapter_title: str,
    on_status: Callable[[str], None] | None = None,
    output_mode: str = "quizzy",
    chunk_size: int = 6,
    use_api: bool = False,
    provider: str = "auto",
    api_keys: list[str] | str | None = None,
    openrouter_api_keys: list[str] | str | None = None,
    allow_env_keys: bool = True,
    selected_models: list[str] | None = None,
    selected_openrouter_models: list[str] | None = None,
) -> dict[str, Any]:
    """P2 / v3 (Check): run MinerU -> Python draft JSON (0 AI calls) ->
    either auto-run 6-page patch-diff API checks (`use_api=True`, ~2-3 calls/PDF)
    or export 1 bundle ZIP + sequential 6-page PDF+JSON pairs for Chat mode."""
    t0 = time.time()
    load_dotenv_light(ROOT_DIR / ".env")
    os.environ.setdefault("SKIP_RAPIDOCR", "1")
    pdf_path = pdf_path.resolve()
    ocr_root = work_dir / "ocr"
    export_dir = work_dir / "v3_export"
    ocr_root.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    def emit(msg: str) -> None:
        print(msg, flush=True)
        if on_status:
            try:
                on_status(msg)
            except Exception:
                pass

    emit(f"⏳ [v3 Check] Running MinerU on `{pdf_path.name}`...")
    ocr_dir = ocr_root / pdf_path.stem
    parse_cmd = [
        sys.executable,
        str(ROOT_DIR / "parse_mineru.py"),
        str(pdf_path),
        "--model-version",
        "vlm",
        "--ocr",
        "true",
        "--output-dir",
        str(ocr_root),
        "--optimize-dpi",
        "0",
        "--per-file",
        "--prefer-chunks",
        "--chunk-max-pages",
        "1",
    ]
    proc = subprocess.run(parse_cmd, cwd=str(ROOT_DIR), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"MinerU failed with exit code {proc.returncode}")

    emit("🧠 [v3 Check] Converting MinerU output to draft Quizzy JSON (0 AI calls)...")
    raw_cl, raw_md = _load_mineru_data(ocr_dir)
    ak_map = parse_answer_key_from_mineru(ocr_dir) if ocr_dir.is_dir() else {}
    draft_qs = parse_mineru_to_draft(raw_cl, chapter_title=chapter_title, ak_map=ak_map)
    all_topics = collect_topics(draft_qs)

    slug = slugify(chapter_title)
    bundle_zip_p = export_dir / f"{slug}_mineru_bundle.zip"
    has_bundle = _build_mineru_bundle_zip(ocr_dir, bundle_zip_p, slug)

    # Save full draft JSON (no prompt wrapper needed, also kept for patching)
    full_draft_p = export_dir / f"{slug}_v3_draft_full.json"
    full_draft_payload = build_draft_payload(
        chapter_title=chapter_title,
        qs=draft_qs,
        ak_map=ak_map,
        instructions="",
        output_mode=output_mode,
    )
    full_draft_p.write_text(json.dumps(full_draft_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # P2 API mode: run 1 compact patch-diff API call per 6-page chunk (~2-3 calls/PDF)
    if use_api:
        router = create_router(
            provider=provider,
            pace_seconds=float(os.environ.get("AI_V2_PACE_SECONDS", "3")),
            on_status=emit,
            api_keys=api_keys,
            openrouter_api_keys=openrouter_api_keys,
            allow_env_keys=allow_env_keys,
            selected_models=selected_models,
            selected_openrouter_models=selected_openrouter_models,
        )
        if router.has_any_provider():
            total_pages_api = 0
            try:
                with fitz.open(pdf_path) as _doc:
                    total_pages_api = len(_doc)
            except Exception:
                total_pages_api = 0
            all_pages = list(range(1, max(total_pages_api, 1) + 1))
            groups = [all_pages[i : i + chunk_size] for i in range(0, len(all_pages), chunk_size)]
            collected_patches: list[dict[str, Any]] = []
            api_png_dir = work_dir / "_p2_api_pngs"
            api_png_dir.mkdir(parents=True, exist_ok=True)
            failed_from_idx: int | None = None
            failed_err = ""

            for idx, pages in enumerate(groups, start=1):
                label = _format_page_range_label(pages)
                page_set = set(pages)
                chunk_qs = [q for q in draft_qs if int(q.get("page") or 0) in page_set] or (
                    draft_qs if len(groups) == 1 else []
                )
                chunk_topics = collect_topics(chunk_qs) or all_topics
                chunk_info = {
                    "chunk_index": idx,
                    "total_chunks": len(groups),
                    "page_range": label,
                    "total_pages": total_pages_api,
                }
                chunk_ak = {k: v for k, v in ak_map.items() if any(int(q.get("n") or 0) == k for q in chunk_qs)}
                draft_snippet = build_draft_payload(
                    chapter_title=chapter_title,
                    qs=chunk_qs,
                    ak_map=chunk_ak or ak_map,
                    instructions="",
                    output_mode=output_mode,
                    chunk_info=chunk_info,
                )
                prompt_txt = (
                    build_v3_check_prompt(
                        chapter_title=chapter_title,
                        output_mode=output_mode,
                        chunk_info=chunk_info,
                        topic_count=len(chunk_topics),
                        topics=chunk_topics,
                    )
                    + "\n\n=== DRAFT JSON TO CHECK ===\n"
                    + json.dumps(draft_snippet, ensure_ascii=False)
                )
                png_paths: list[Path] = []
                try:
                    with fitz.open(pdf_path) as _doc:
                        for p1 in pages:
                            if 1 <= p1 <= len(_doc):
                                out_png = api_png_dir / f"c{idx}_p{p1}.png"
                                _doc[p1 - 1].get_pixmap(dpi=130).save(str(out_png))
                                png_paths.append(out_png)
                    emit(f"🤖 [P2 API] Checking chunk {idx}/{len(groups)} (pages {label}, {len(chunk_qs)} Qs)...")
                    raw_resp = router.generate_json(
                        prompt_txt,
                        png_paths,
                        tier="fast",
                        label=f"p2_check_c{idx}",
                        max_tokens=8192,
                    )
                    chunk_patches = raw_resp.get("patches") if isinstance(raw_resp, dict) else []
                    if isinstance(chunk_patches, list):
                        collected_patches.extend(chunk_patches)
                        emit(f"✅ [P2 API] Chunk {idx}/{len(groups)} done (+{len(chunk_patches)} patches).")
                except Exception as exc:
                    failed_from_idx = idx
                    failed_err = str(exc)[:220]
                    emit(f"⚠️ [P2 API] Chunk {idx}/{len(groups)} stopped ({failed_err}); keeping earlier patches for Chat fallback.")
                    break
                finally:
                    for pp in png_paths:
                        try:
                            pp.unlink()
                        except OSError:
                            pass

            shutil.rmtree(api_png_dir, ignore_errors=True)
            if failed_from_idx is None:
                # All chunks checked via API! Build final HTML + ZIP immediately.
                emit(f"🛠 [P2 API] Applying {len(collected_patches)} patch(es) and building final HTML...")
                build_res = apply_v3_patches_pipeline(
                    draft_json_path=full_draft_p,
                    patches=collected_patches,
                    work_dir=work_dir,
                    chapter_title=chapter_title,
                    output_mode=output_mode,
                    images_zip_path=bundle_zip_p if has_bundle else None,
                )
                build_res["mode"] = "v3_api_done"
                build_res["usage_line"] = router.format_usage_line()
                build_res["compact_summary"] = (
                    f"✅ P2 API Done: {chapter_title} ({build_res.get('audit', {}).get('applied_count', 0)} fixes applied · "
                    f"{router.format_usage_line()})"
                )
                return build_res

            # Partial API success: apply patches already completed, then fall through to Chat mode
            if collected_patches:
                upd_qs, upd_ak, _aud = apply_v3_patches(draft_qs, collected_patches, ak_map=ak_map)
                draft_qs = upd_qs
                ak_map = upd_ak
                all_topics = collect_topics(draft_qs)
                full_draft_payload = build_draft_payload(
                    chapter_title=chapter_title,
                    qs=draft_qs,
                    ak_map=ak_map,
                    instructions="",
                    output_mode=output_mode,
                )
                full_draft_p.write_text(json.dumps(full_draft_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            api_fallback_note = (
                f"⚠️ P2 API stopped at chunk {failed_from_idx}/{len(groups)} ({failed_err}).\n"
                f"Kept {len(collected_patches)} patch(es) from earlier chunk(s) — finish remaining chunk(s) in Chat mode!"
            )
        else:
            api_fallback_note = "ℹ️ No API key set — running P2 in Chat mode."
    else:
        api_fallback_note = ""

    send_items: list[dict[str, str]] = []
    if has_bundle:
        send_items.append(
            {
                "path": str(bundle_zip_p),
                "caption": f"🗄️ Bundle ZIP (keep for /build): {bundle_zip_p.name}",
            }
        )

    total_pages = 0
    try:
        with fitz.open(pdf_path) as _doc:
            total_pages = len(_doc)
    except Exception:
        total_pages = 0

    total_chunks = 1
    chunk_items: list[dict[str, Any]] = []
    if total_pages > chunk_size:
        chunks_dir = export_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        groups = [list(range(1, total_pages + 1))[i : i + chunk_size] for i in range(0, total_pages, chunk_size)]
        total_chunks = len(groups)
        with fitz.open(pdf_path) as src_doc:
            for idx, pages in enumerate(groups, start=1):
                label = _format_page_range_label(pages)
                pdf_out = chunks_dir / f"v3_chunk_{idx}_of_{total_chunks}_{slug}.pdf"
                json_out = chunks_dir / f"v3_chunk_{idx}_of_{total_chunks}_{slug}.json"

                chunk_doc = fitz.open()
                try:
                    for p1 in pages:
                        p0 = p1 - 1
                        if 0 <= p0 < len(src_doc):
                            chunk_doc.insert_pdf(src_doc, from_page=p0, to_page=p0)
                    chunk_doc.save(str(pdf_out), deflate=True)
                finally:
                    chunk_doc.close()

                page_set = set(pages)
                chunk_qs = [q for q in draft_qs if int(q.get("page") or 0) in page_set]
                chunk_topics = collect_topics(chunk_qs) or all_topics
                chunk_info = {
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "page_range": label,
                    "total_pages": total_pages,
                }
                prompt_txt = build_v3_check_prompt(
                    chapter_title=chapter_title,
                    output_mode=output_mode,
                    chunk_info=chunk_info,
                    topic_count=len(chunk_topics),
                    topics=chunk_topics,
                )
                chunk_ak = {k: v for k, v in ak_map.items() if any(int(q.get("n") or 0) == k for q in chunk_qs)}
                payload = build_draft_payload(
                    chapter_title=chapter_title,
                    qs=chunk_qs,
                    ak_map=chunk_ak or ak_map,
                    instructions=prompt_txt,
                    output_mode=output_mode,
                    chunk_info=chunk_info,
                )
                json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                c_rec = {
                    "index": idx,
                    "total": total_chunks,
                    "pages_label": label,
                    "pdf_path": str(pdf_out),
                    "json_path": str(json_out),
                    "q_count": len(chunk_qs),
                }
                chunk_items.append(c_rec)
                send_items.append(
                    {"path": str(pdf_out), "caption": f"📤 Chunk {idx}/{total_chunks} (pages {label}) — PDF"}
                )
                send_items.append(
                    {
                        "path": str(json_out),
                        "caption": f"📤 Chunk {idx}/{total_chunks} (pages {label}) — Draft JSON ({len(chunk_qs)} Qs)",
                    }
                )
        summary_msg = (
            f"🔍 P2 Draft Ready: {chapter_title} ({_format_elapsed(time.time() - t0)})\n"
            f"Parsed {len(draft_qs)} draft Qs · {len(all_topics)} topic(s) · {len(ak_map)} AK entries · {total_pages} pages.\n"
            f"Sending Chunk 1/{total_chunks} now (next chunk sends after you tap Done!)."
        )
    else:
        prompt_txt = build_v3_check_prompt(
            chapter_title=chapter_title,
            output_mode=output_mode,
            topic_count=len(all_topics),
            topics=all_topics,
        )
        draft_out_p = export_dir / f"{slug}_v3_draft.json"
        payload = build_draft_payload(
            chapter_title=chapter_title,
            qs=draft_qs,
            ak_map=ak_map,
            instructions=prompt_txt,
            output_mode=output_mode,
        )
        draft_out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        send_items.append(
            {
                "path": str(draft_out_p),
                "caption": f"📤 Upload to Gemini (with your PDF): {draft_out_p.name} ({len(draft_qs)} Qs)",
            }
        )
        summary_msg = (
            f"🔍 P2 Draft Ready: {chapter_title} ({_format_elapsed(time.time() - t0)})\n"
            f"Parsed {len(draft_qs)} draft Qs · {len(all_topics)} topic(s) · {len(ak_map)} AK entries.\n\n"
            f"1. Upload your PDF + `{draft_out_p.name}` to AI chat.\n"
            "2. Paste the 3k-char patch boxes back here one by one.\n"
            "3. Tap 🚀 Build Now when finished!"
        )

    if api_fallback_note:
        summary_msg = api_fallback_note + "\n\n" + summary_msg
    elapsed_s = time.time() - t0
    return {
        "ok": True,
        "mode": "v3_draft",
        "output_mode": output_mode,
        "chapter": chapter_title,
        "slug": slug,
        "total_pages": total_pages,
        "total_chunks": total_chunks,
        "question_count": len(draft_qs),
        "topic_count": len(all_topics),
        "topics": all_topics,
        "draft_json_path": str(full_draft_p),
        "bundle_zip_path": str(bundle_zip_p) if has_bundle else None,
        "chunk_items": chunk_items,
        "elapsed_seconds": round(elapsed_s, 1),
        "elapsed_text": _format_elapsed(elapsed_s),
        "send_items": send_items,
        "compact_summary": summary_msg,
    }


def apply_v3_patches_pipeline(
    draft_json_path: Path,
    patches: list[dict[str, Any]],
    work_dir: Path,
    chapter_title: str | None = None,
    output_mode: str = "quizzy",
    images_zip_path: Path | None = None,
) -> dict[str, Any]:
    """Apply all collected v3 patches to the draft JSON and build final HTML + ZIP + audit table."""
    t0 = time.time()
    out_dir = work_dir / "quizzy"
    out_dir.mkdir(parents=True, exist_ok=True)

    extracted_imgs = 0
    if images_zip_path is not None and images_zip_path.is_file():
        imgs_dest = out_dir / "images"
        imgs_dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(images_zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                fname = Path(info.filename).name
                if not fname or Path(fname).suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif"):
                    continue
                (imgs_dest / fname).write_bytes(zf.read(info.filename))
                extracted_imgs += 1

    raw_draft = json.loads(draft_json_path.read_text(encoding="utf-8", errors="ignore"))
    title = (chapter_title or raw_draft.get("chapter") or draft_json_path.stem).strip()
    draft_qs = list(raw_draft.get("qs") or [])
    ak_map = {int(k): int(v) for k, v in (raw_draft.get("ak") or {}).items() if str(k).isdigit() and v in (0, 1, 2, 3)}

    updated_qs, updated_ak, audit = apply_v3_patches(draft_qs, patches, ak_map=ak_map)
    quizzy_json = draft_to_quizzy_json(updated_qs, updated_ak, title)

    slug = slugify(title)
    out_json_p = out_dir / f"{slug}.json"
    out_html_p = out_dir / f"{slug}.html"
    if (output_mode or "").lower() == "test":
        final_obj = quizzy_json_to_custom_test_data(quizzy_json, test_name=title)
        out_json_p.write_text(json.dumps(final_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        write_custom_test_html(final_obj, out_html_p, asset_base_dir=out_dir, embed_images=True)
    else:
        out_json_p.write_text(json.dumps(quizzy_json, ensure_ascii=False, indent=2), encoding="utf-8")
        write_question_cafe_html(quizzy_json, out_html_p, asset_base_dir=out_dir, embed_images=True)
    zip_path = _build_zip(out_dir, slug)

    all_qs = [
        q
        for ch in quizzy_json.get("chapters") or []
        for t in ch.get("topics") or []
        for q in t.get("questions") or []
    ]
    qnums = [int(q.get("originalNumber") or 0) for q in all_qs if int(q.get("originalNumber") or 0) > 0]
    missing_q = sorted(set(range(1, max(qnums) + 1)) - set(qnums)) if qnums else []
    missing_ak = [int(q.get("originalNumber") or 0) for q in all_qs if q.get("correct") not in (0, 1, 2, 3)]
    topic_count = len(audit.get("topics") or [])
    checks, st_t, opt_t = _run_local_quality_checks(
        quizzy_json,
        out_dir,
        {
            "options_match": "OK",
            "images_right_place": "OK",
            "required_media_present": "OK",
            "no_misplaced_images": "OK",
            "tables_ok": "OK",
            "opt_table_last": "OK",
        },
    )
    svg_qs = sorted(
        {
            int(q.get("originalNumber") or 0)
            for q in all_qs
            if any(str(x or "").startswith("data:image/svg+xml") for x in ([q.get("image_url")] + list(q.get("images") or []) + list(q.get("optionImages") or [])))
        }
    )
    crop_qs = sorted(
        {
            int(q.get("originalNumber") or 0)
            for q in all_qs
            if any(str(x or "").strip() and not str(x or "").startswith("data:image/svg+xml") for x in ([q.get("image_url")] + list(q.get("images") or []) + list(q.get("optionImages") or [])))
        }
    )
    usage_line = (
        f"v3 Check: {audit['applied_count']} patch(es) applied, {audit['skipped_count']} skipped"
        + (f" | {extracted_imgs} image(s) embedded" if extracted_imgs else "")
    )
    summary_html = _build_rich_table_html(
        chapter_title=title,
        elapsed_text=_format_elapsed(time.time() - t0),
        total_q=len(all_qs),
        missing_qs=missing_q,
        missing_ak=missing_ak,
        topic_count=topic_count,
        svg_qnums=svg_qs,
        crop_qnums=crop_qs,
        table_qnums=st_t,
        opt_table_qnums=opt_t,
        checks=checks,
        usage_line=usage_line,
    )
    return {
        "ok": True,
        "mode": "v3_build",
        "output_mode": output_mode,
        "chapter": title,
        "slug": slug,
        "html_path": str(out_html_p),
        "json_path": str(out_json_p),
        "zip_path": str(zip_path),
        "audit": audit,
        "compact_summary_html": summary_html,
        "compact_summary": f"✅ Built {title} via v3 ({len(all_qs)} Qs · {topic_count} topics · {audit['applied_count']} patches)",
    }


def run_allen_mode_pipeline(
    pdf_path: Path,
    work_dir: Path,
    chapter_title: str,
    cropper_key: str = "old_allen",
    on_status: Callable[[str], None] | None = None,
    output_mode: str = "quizzy",
    max_per_pdf: int = 100,
    crop_dpi: int = 200,
) -> dict[str, Any]:
    """Zero-Gemini `/allen` mode:
    1. Run Old/New Allen cropper -> per-Q crops + spatial AK + AK images.
    2. Build 1-question-per-page batch PDFs (max 100 Qs / 100 pages per PDF, 18pt margin).
    3. Send each batch PDF to MinerU as a single batch (zero column mixing!).
    4. Cross-check Cropper AK vs MinerU AK, flag suspicious Qs, and save session data
       for red-box AK mismatch fixing + multi-select 1-PDF Fixer."""
    t0 = time.time()
    load_dotenv_light(ROOT_DIR / ".env")
    os.environ.setdefault("SKIP_RAPIDOCR", "1")
    from ai_v2.allen_mode import (
        assemble_questions_from_mineru_batches,
        build_ak_only_pdf,
        build_one_q_per_page_pdfs,
        run_allen_cropper,
    )

    def emit(msg: str) -> None:
        print(msg, flush=True)
        if on_status:
            try:
                on_status(msg)
            except Exception:
                pass

    pdf_path = pdf_path.resolve()
    if cropper_key not in ("old_allen", "new_allen"):
        cropper_key = "old_allen"
    slug = slugify(chapter_title)

    emit(f"✂️ [/allen] Cropping `{pdf_path.name}` with {cropper_key} (low-RAM {crop_dpi} DPI)...")
    crop_dir = work_dir / "allen_crops"
    crop_data = run_allen_cropper(
        pdf_path,
        cropper_key,
        crop_dir,
        fallback_topic=chapter_title,
        on_status=emit,
        crop_dpi=crop_dpi,
    )
    questions_meta = crop_data["questions"]
    cropper_ak = crop_data["cropper_ak"]
    ak_images = crop_data["ak_images"]

    emit(f"📄 [/allen] Packing {len(questions_meta)} Qs into 1-Q-per-page PDFs (max {max_per_pdf}/PDF)...")
    batches_dir = work_dir / "allen_batches"
    batches = build_one_q_per_page_pdfs(
        questions_meta,
        batches_dir,
        slug=slug,
        max_per_pdf=max_per_pdf,
        margin_pt=18.0,
        on_status=emit,
    )

    # Run MinerU once per batch PDF (NOT 1-page chunks!)
    ocr_root = work_dir / "allen_ocr"
    ocr_root.mkdir(parents=True, exist_ok=True)
    batches_with_cl: list[tuple[list[int], Any]] = []
    combined_images_dir = work_dir / "allen_images"
    combined_images_dir.mkdir(parents=True, exist_ok=True)

    for b in batches:
        bp = Path(b["pdf_path"])
        emit(
            f"⏳ [/allen] Running MinerU batch {b['batch_index']}/{b['total_batches']} "
            f"({len(b['page_to_q'])} Qs in 1 PDF)..."
        )
        cmd = [
            sys.executable,
            str(ROOT_DIR / "parse_mineru.py"),
            str(bp),
            "--model-version",
            "vlm",
            "--ocr",
            "true",
            "--output-dir",
            str(ocr_root),
            "--optimize-dpi",
            "0",
            "--per-file",
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT_DIR), check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"MinerU failed on batch {b['batch_index']} (exit {proc.returncode})")
        b_ocr_dir = ocr_root / bp.stem
        raw_cl, _raw_md = _load_mineru_data(b_ocr_dir)
        batches_with_cl.append((b["page_to_q"], raw_cl))
        imgs_sub = b_ocr_dir / "images"
        if imgs_sub.is_dir():
            for img_f in sorted(imgs_sub.iterdir()):
                if img_f.is_file():
                    shutil.copy2(img_f, combined_images_dir / img_f.name)

    # Double Answer Key check via MinerU on cropped AK image(s)
    mineru_ak: dict[int, int] = {}
    ak_pdf = build_ak_only_pdf(ak_images, batches_dir / f"{slug}_ak_only.pdf")
    if ak_pdf is not None and ak_pdf.is_file():
        emit("🔑 [/allen] Cross-checking Answer Key with MinerU...")
        ak_ocr_root = work_dir / "allen_ak_ocr"
        ak_ocr_root.mkdir(parents=True, exist_ok=True)
        ak_cmd = [
            sys.executable,
            str(ROOT_DIR / "parse_mineru.py"),
            str(ak_pdf),
            "--model-version",
            "vlm",
            "--ocr",
            "true",
            "--output-dir",
            str(ak_ocr_root),
            "--optimize-dpi",
            "0",
            "--per-file",
        ]
        proc_ak = subprocess.run(ak_cmd, cwd=str(ROOT_DIR), check=False)
        if proc_ak.returncode == 0:
            mineru_ak = parse_answer_key_from_mineru(ak_ocr_root / ak_pdf.stem)

    draft_qs, resolved_ak, ak_mismatches, flagged_qs = assemble_questions_from_mineru_batches(
        questions_meta=questions_meta,
        batches_with_cl=batches_with_cl,
        cropper_ak=cropper_ak,
        mineru_ak=mineru_ak,
        chapter_title=chapter_title,
    )

    # Build images bundle ZIP for rebuilding later
    bundle_zip_p = work_dir / f"{slug}_allen_images.zip"
    img_files = [p for p in sorted(combined_images_dir.iterdir()) if p.is_file()]
    has_bundle = False
    if img_files:
        with zipfile.ZipFile(bundle_zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for img_f in img_files:
                zf.write(img_f, arcname=f"images/{img_f.name}")
        has_bundle = True

    # Build initial draft JSON + HTML + ZIP immediately (0 Gemini calls!)
    out_dir = work_dir / "quizzy"
    out_dir.mkdir(parents=True, exist_ok=True)
    if img_files:
        out_imgs = out_dir / "images"
        out_imgs.mkdir(parents=True, exist_ok=True)
        for img_f in img_files:
            shutil.copy2(img_f, out_imgs / img_f.name)

    draft_payload = build_draft_payload(
        chapter_title=chapter_title,
        qs=[{k: v for k, v in q.items() if k != "crop_path"} for q in draft_qs],
        ak_map=resolved_ak,
        instructions="",
        output_mode=output_mode,
    )
    draft_json_p = work_dir / f"{slug}_allen_draft.json"
    draft_json_p.write_text(json.dumps(draft_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Persist crop map so the Fixer can assemble 1 combined PDF of any selected Qs
    crops_map_p = work_dir / f"{slug}_allen_crops_map.json"
    crops_map = {str(q["n"]): q["crop_path"] for q in draft_qs if q.get("crop_path")}
    crops_map_p.write_text(json.dumps(crops_map, ensure_ascii=False, indent=2), encoding="utf-8")

    quizzy_json = draft_to_quizzy_json(draft_qs, resolved_ak, chapter_title)
    out_json_p = out_dir / f"{slug}.json"
    out_html_p = out_dir / f"{slug}.html"
    if (output_mode or "").lower() == "test":
        final_obj = quizzy_json_to_custom_test_data(quizzy_json, test_name=chapter_title)
        out_json_p.write_text(json.dumps(final_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        write_custom_test_html(final_obj, out_html_p, asset_base_dir=out_dir, embed_images=True)
    else:
        out_json_p.write_text(json.dumps(quizzy_json, ensure_ascii=False, indent=2), encoding="utf-8")
        write_question_cafe_html(quizzy_json, out_html_p, asset_base_dir=out_dir, embed_images=True)
    zip_path = _build_zip(out_dir, slug)

    topics = collect_topics(draft_qs)
    all_qnums = [int(q["n"]) for q in draft_qs]
    missing_q = sorted(set(range(1, max(all_qnums) + 1)) - set(all_qnums)) if all_qnums else []
    missing_ak = [int(q["n"]) for q in draft_qs if q["n"] not in resolved_ak]
    checks, st_t, opt_t = _run_local_quality_checks(
        quizzy_json,
        out_dir,
        {
            "options_match": "OK" if not flagged_qs else f"{len(flagged_qs)} flagged",
            "images_right_place": "OK (1-Q/page)",
            "required_media_present": "OK",
            "no_misplaced_images": "OK (1-Q/page)",
            "tables_ok": "OK",
            "opt_table_last": "OK",
        },
    )
    crop_qnums = sorted(
        int(q["n"]) for q in draft_qs if q.get("image_url") or q.get("images")
    )
    summary_html = _build_rich_table_html(
        chapter_title=chapter_title,
        elapsed_text=_format_elapsed(time.time() - t0),
        total_q=len(draft_qs),
        missing_qs=missing_q,
        missing_ak=missing_ak,
        topic_count=len(topics),
        svg_qnums=[],
        crop_qnums=crop_qnums,
        table_qnums=st_t,
        opt_table_qnums=opt_t,
        checks=checks,
        usage_line=(
            f"/allen ({cropper_key}, 0 Gemini calls) · {len(batches)} MinerU batch(es) · "
            f"AK mismatches: {len(ak_mismatches)} · Flagged Qs: {len(flagged_qs)}"
        ),
    )
    elapsed_s = time.time() - t0
    return {
        "ok": True,
        "mode": "allen_mode",
        "output_mode": output_mode,
        "cropper": cropper_key,
        "chapter": chapter_title,
        "slug": slug,
        "question_count": len(draft_qs),
        "all_qnums": all_qnums,
        "flagged_qs": flagged_qs,
        "ak_mismatches": ak_mismatches,
        "ak_images": ak_images,
        "orig_pdf_path": str(pdf_path),
        "crops_map_path": str(crops_map_p),
        "draft_json_path": str(draft_json_p),
        "bundle_zip_path": str(bundle_zip_p) if has_bundle else None,
        "html_path": str(out_html_p),
        "json_path": str(out_json_p),
        "zip_path": str(zip_path),
        "elapsed_seconds": round(elapsed_s, 1),
        "elapsed_text": _format_elapsed(elapsed_s),
        "compact_summary_html": summary_html,
        "compact_summary": (
            f"✅ /allen Done: {chapter_title} ({len(draft_qs)} Qs · {len(topics)} topics · "
            f"{len(ak_mismatches)} AK mismatch(es) · {len(flagged_qs)} flagged)"
        ),
    }


def run_v4_hybrid_pipeline(
    pdf_path: Path,
    work_dir: Path,
    chapter_title: str,
    on_status: Callable[[str], None] | None = None,
    output_mode: str = "quizzy",
) -> dict[str, Any]:
    """v4 Hybrid (0 Gemini calls):
    - PyMuPDF structural parser (v4_parser + v4_detector) for exact Q#, 2-col order,
      options, topics, and spatial Answer Key.
    - MinerU for crisp LaTeX formulas, HTML tables, and images matched strictly by
      page_idx + bbox overlap.
    - Builds standalone HTML + ZIP immediately + rich summary + v4 check JSON."""
    t0 = time.time()
    load_dotenv_light(ROOT_DIR / ".env")
    os.environ.setdefault("SKIP_RAPIDOCR", "1")
    from ai_v2.v4_hybrid import merge_v4_parser_with_mineru

    def emit(msg: str) -> None:
        print(msg, flush=True)
        if on_status:
            try:
                on_status(msg)
            except Exception:
                pass

    pdf_path = pdf_path.resolve()
    slug = slugify(chapter_title)
    ocr_root = work_dir / "v4_ocr"
    ocr_root.mkdir(parents=True, exist_ok=True)
    ocr_dir = ocr_root / pdf_path.stem

    emit(f"⏳ [/v4] Running MinerU on `{pdf_path.name}` for formulas, tables & images...")
    parse_cmd = [
        sys.executable,
        str(ROOT_DIR / "parse_mineru.py"),
        str(pdf_path),
        "--model-version",
        "vlm",
        "--ocr",
        "true",
        "--output-dir",
        str(ocr_root),
        "--optimize-dpi",
        "0",
        "--per-file",
        "--prefer-chunks",
        "--chunk-max-pages",
        "1",
    ]
    proc = subprocess.run(parse_cmd, cwd=str(ROOT_DIR), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"MinerU failed with exit code {proc.returncode}")

    emit("🧬 [/v4] Merging PyMuPDF structure (parser.py + detector.py) with MinerU formulas & tables...")
    raw_cl, _raw_md = _load_mineru_data(ocr_dir)
    mineru_ak = parse_answer_key_from_mineru(ocr_dir) if ocr_dir.is_dir() else {}
    merged = merge_v4_parser_with_mineru(
        pdf_path=pdf_path,
        raw_cl=raw_cl,
        chapter_title=chapter_title,
        mineru_ak=mineru_ak,
    )
    draft_qs = merged["qs"]
    resolved_ak = merged["ak"]
    ak_mismatches = merged["ak_mismatches"]
    flagged_qs = merged["flagged_qs"]
    stats = merged["stats"]

    # Copy MinerU images into quizzy output dir so embed_images=True embeds them cleanly
    out_dir = work_dir / "quizzy"
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs_src = ocr_dir / "images"
    if imgs_src.is_dir():
        out_imgs = out_dir / "images"
        out_imgs.mkdir(parents=True, exist_ok=True)
        for img_f in sorted(imgs_src.iterdir()):
            if img_f.is_file():
                shutil.copy2(img_f, out_imgs / img_f.name)

    quizzy_json = draft_to_quizzy_json(draft_qs, resolved_ak, chapter_title)
    out_json_p = out_dir / f"{slug}.json"
    out_html_p = out_dir / f"{slug}.html"
    if (output_mode or "").lower() == "test":
        final_obj = quizzy_json_to_custom_test_data(quizzy_json, test_name=chapter_title)
        out_json_p.write_text(json.dumps(final_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        write_custom_test_html(final_obj, out_html_p, asset_base_dir=out_dir, embed_images=True)
    else:
        out_json_p.write_text(json.dumps(quizzy_json, ensure_ascii=False, indent=2), encoding="utf-8")
        write_question_cafe_html(quizzy_json, out_html_p, asset_base_dir=out_dir, embed_images=True)
    zip_path = _build_zip(out_dir, slug)

    # Also build optional bundle zip + v3-compatible check JSON if user wants to verify in Gemini chat
    bundle_zip_p = work_dir / f"{slug}_v4_mineru_bundle.zip"
    has_bundle = _build_mineru_bundle_zip(ocr_dir, bundle_zip_p, slug)
    topics = collect_topics(draft_qs)
    check_prompt = build_v3_check_prompt(
        chapter_title=chapter_title,
        output_mode=output_mode,
        topic_count=len(topics),
        topics=topics,
    )
    check_json_p = work_dir / f"{slug}_v4_check.json"
    check_payload = build_draft_payload(
        chapter_title=chapter_title,
        qs=draft_qs,
        ak_map=resolved_ak,
        instructions=check_prompt,
        output_mode=output_mode,
    )
    check_json_p.write_text(json.dumps(check_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    all_qnums = [int(q["n"]) for q in draft_qs]
    missing_q = sorted(set(range(1, max(all_qnums) + 1)) - set(all_qnums)) if all_qnums else []
    missing_ak = [int(q["n"]) for q in draft_qs if q["n"] not in resolved_ak]
    checks, st_t, opt_t = _run_local_quality_checks(
        quizzy_json,
        out_dir,
        {
            "options_match": "OK" if not flagged_qs else f"{len(flagged_qs)} flagged",
            "images_right_place": "OK (bbox)",
            "required_media_present": "OK",
            "no_misplaced_images": "OK (bbox)",
            "tables_ok": "OK",
            "opt_table_last": "OK",
        },
    )
    crop_qnums = sorted(int(q["n"]) for q in draft_qs if q.get("image_url") or q.get("images"))
    summary_html = _build_rich_table_html(
        chapter_title=chapter_title,
        elapsed_text=_format_elapsed(time.time() - t0),
        total_q=len(draft_qs),
        missing_qs=missing_q,
        missing_ak=missing_ak,
        topic_count=len(topics),
        svg_qnums=[],
        crop_qnums=crop_qnums,
        table_qnums=st_t,
        opt_table_qnums=opt_t,
        checks=checks,
        usage_line=(
            f"/v4 Hybrid (0 Gemini calls) · LaTeX enriched: {stats['latex_enriched']} · "
            f"Tables: {stats['tables_attached']} · Images: {stats['images_attached']} · "
            f"AK mismatches: {len(ak_mismatches)} · Flagged: {len(flagged_qs)}"
        ),
    )
    elapsed_s = time.time() - t0
    return {
        "ok": True,
        "mode": "v4_hybrid",
        "output_mode": output_mode,
        "chapter": chapter_title,
        "slug": slug,
        "question_count": len(draft_qs),
        "topic_count": len(topics),
        "flagged_qs": flagged_qs,
        "ak_mismatches": ak_mismatches,
        "stats": stats,
        "html_path": str(out_html_p),
        "json_path": str(out_json_p),
        "zip_path": str(zip_path),
        "check_json_path": str(check_json_p),
        "bundle_zip_path": str(bundle_zip_p) if has_bundle else None,
        "elapsed_seconds": round(elapsed_s, 1),
        "elapsed_text": _format_elapsed(elapsed_s),
        "compact_summary_html": summary_html,
        "compact_summary": (
            f"🧬 /v4 Hybrid Done: {chapter_title} ({len(draft_qs)} Qs · {len(topics)} topics · "
            f"{stats['latex_enriched']} LaTeX fixes · {len(flagged_qs)} flagged)"
        ),
    }


def _extract_qs_from_ai_payload(raw_obj: Any, fallback_topic: str) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Normalize AI output (Quizzy chapters, Custom Test sections, or compact qs/ak) into (draft_qs, ak_map)."""
    qs_out: list[dict[str, Any]] = []
    ak_out: dict[int, int] = {}
    if not isinstance(raw_obj, dict):
        return qs_out, ak_out

    raw_ak = raw_obj.get("ak")
    if isinstance(raw_ak, dict):
        for k, v in raw_ak.items():
            if str(k).isdigit() and v in (0, 1, 2, 3):
                ak_out[int(k)] = int(v)

    def _add_q(q: dict[str, Any], default_t: str) -> None:
        if not isinstance(q, dict):
            return
        try:
            qn = int(q.get("n") or q.get("originalNumber") or q.get("question_number") or 0)
        except (TypeError, ValueError):
            qn = 0
        if qn <= 0:
            return
        opts = list(q.get("o") or q.get("options") or ["", "", "", ""])
        while len(opts) < 4:
            opts.append("")
        corr = q.get("a", q.get("correct"))
        if corr in (0, 1, 2, 3):
            ak_out[qn] = int(corr)
        qs_out.append(
            {
                "n": qn,
                "t": str(q.get("t") or q.get("topic") or q.get("sub_category") or default_t).strip() or fallback_topic,
                "q": str(q.get("q") or q.get("question") or ""),
                "o": [str(x) for x in opts[:4]],
                "a": corr if corr in (0, 1, 2, 3) else ak_out.get(qn),
                "image_url": q.get("image_url"),
                "images": q.get("images"),
                "optionImages": q.get("optionImages"),
                "explanation": str(q.get("explanation") or ""),
            }
        )

    if isinstance(raw_obj.get("chapters"), list):
        for ch in raw_obj["chapters"]:
            if not isinstance(ch, dict):
                continue
            for tp in ch.get("topics") or []:
                tname = str(tp.get("topic") or fallback_topic) if isinstance(tp, dict) else fallback_topic
                for q in (tp.get("questions") or []) if isinstance(tp, dict) else []:
                    _add_q(q, tname)
    elif isinstance(raw_obj.get("sections"), list):
        for sec in raw_obj["sections"]:
            sname = str(sec.get("name") or fallback_topic) if isinstance(sec, dict) else fallback_topic
            for q in (sec.get("questions") or []) if isinstance(sec, dict) else []:
                _add_q(q, sname)
    elif isinstance(raw_obj.get("qs"), list):
        for q in raw_obj["qs"]:
            _add_q(q, fallback_topic)
    return qs_out, ak_out


def run_p5_direct_mineru_ai_pipeline(
    pdf_path: Path,
    work_dir: Path,
    chapter_title: str,
    on_status: Callable[[str], None] | None = None,
    output_mode: str = "quizzy",
    chunk_size: int = 6,
    provider: str = "auto",
    api_keys: list[str] | str | None = None,
    openrouter_api_keys: list[str] | str | None = None,
    allow_env_keys: bool = True,
    selected_models: list[str] | None = None,
    selected_openrouter_models: list[str] | None = None,
) -> dict[str, Any]:
    """P5 · Direct (Low-call API):
    Runs MinerU once, then sends raw MinerU blocks + PDF page PNGs straight to the AI
    in 6-page chunks (~2-3 calls/PDF). The AI writes the full JSON directly with NO Python
    draft JSON, NO rebox calls, NO SVG calls, and NO extra verify calls."""
    t0 = time.time()
    load_dotenv_light(ROOT_DIR / ".env")
    os.environ.setdefault("SKIP_RAPIDOCR", "1")

    def emit(msg: str) -> None:
        print(msg, flush=True)
        if on_status:
            try:
                on_status(msg)
            except Exception:
                pass

    pdf_path = pdf_path.resolve()
    slug = slugify(chapter_title)
    ocr_root = work_dir / "p5_ocr"
    ocr_root.mkdir(parents=True, exist_ok=True)
    ocr_dir = ocr_root / pdf_path.stem

    emit(f"⏳ [P5 Direct] Running MinerU on `{pdf_path.name}`...")
    parse_cmd = [
        sys.executable,
        str(ROOT_DIR / "parse_mineru.py"),
        str(pdf_path),
        "--model-version",
        "vlm",
        "--ocr",
        "true",
        "--output-dir",
        str(ocr_root),
        "--optimize-dpi",
        "0",
        "--per-file",
        "--prefer-chunks",
        "--chunk-max-pages",
        "1",
    ]
    proc = subprocess.run(parse_cmd, cwd=str(ROOT_DIR), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"MinerU failed with exit code {proc.returncode}")

    raw_cl, raw_md = _load_mineru_data(ocr_dir)
    mineru_ak = parse_answer_key_from_mineru(ocr_dir) if ocr_dir.is_dir() else {}

    router = create_router(
        provider=provider,
        pace_seconds=float(os.environ.get("AI_V2_PACE_SECONDS", "3")),
        on_status=emit,
        api_keys=api_keys,
        openrouter_api_keys=openrouter_api_keys,
        allow_env_keys=allow_env_keys,
        selected_models=selected_models,
        selected_openrouter_models=selected_openrouter_models,
    )
    if not router.has_any_provider():
        raise RuntimeError(
            "No AI API key available for P5 Direct! Set Gemini (/apikey) or OpenRouter (/orkey), or use P4 MinerU / Chat mode."
        )

    with fitz.open(pdf_path) as _doc:
        total_pages = len(_doc)
    all_pages = list(range(1, max(total_pages, 1) + 1))
    groups = [all_pages[i : i + chunk_size] for i in range(0, len(all_pages), chunk_size)]

    by_q: dict[int, dict[str, Any]] = {}
    ak_map: dict[int, int] = dict(mineru_ak)
    png_dir = work_dir / "_p5_pngs"
    png_dir.mkdir(parents=True, exist_ok=True)
    failed_note = ""

    for idx, pages in enumerate(groups, start=1):
        label = _format_page_range_label(pages)
        chunk_info = {
            "chunk_index": idx,
            "total_chunks": len(groups),
            "page_range": label,
            "total_pages": total_pages,
        }
        filtered_cl = _filter_mineru_for_pages(raw_cl, pages)
        mineru_ctx = (
            json.dumps(filtered_cl, ensure_ascii=False)
            if filtered_cl is not None
            else (raw_md or "")
        )
        prompt_txt = (
            build_ai_chat_prompt(
                chapter_title=chapter_title,
                output_mode=output_mode,
                chunk_info=chunk_info,
            )
            + "\n\n=== RAW MINERU OUTPUT FOR THESE PAGES ===\n"
            + mineru_ctx[:60000]
        )
        png_paths: list[Path] = []
        try:
            with fitz.open(pdf_path) as _doc:
                for p1 in pages:
                    if 1 <= p1 <= len(_doc):
                        out_png = png_dir / f"c{idx}_p{p1}.png"
                        _doc[p1 - 1].get_pixmap(dpi=130).save(str(out_png))
                        png_paths.append(out_png)
            emit(f"⚡ [P5 Direct] AI writing JSON for chunk {idx}/{len(groups)} (pages {label})...")
            raw_resp = router.generate_json(
                prompt_txt,
                png_paths,
                tier="fast",
                label=f"p5_direct_c{idx}",
                max_tokens=16384,
            )
            c_qs, c_ak = _extract_qs_from_ai_payload(raw_resp, chapter_title)
            for q in c_qs:
                by_q[int(q["n"])] = q
            for k, v in c_ak.items():
                ak_map[int(k)] = int(v)
            emit(f"✅ [P5 Direct] Chunk {idx}/{len(groups)} done (+{len(c_qs)} Qs).")
        except Exception as exc:
            failed_note = f"Stopped at chunk {idx}/{len(groups)}: {str(exc)[:180]}"
            emit(f"⚠️ [P5 Direct] {failed_note} — saving {len(by_q)} completed Q(s).")
            break
        finally:
            for pp in png_paths:
                try:
                    pp.unlink()
                except OSError:
                    pass

    shutil.rmtree(png_dir, ignore_errors=True)
    if not by_q:
        raise RuntimeError(f"P5 Direct produced 0 questions. {failed_note}")

    ordered_qs = [by_q[k] for k in sorted(by_q.keys())]
    out_dir = work_dir / "quizzy"
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs_src = ocr_dir / "images"
    if imgs_src.is_dir():
        out_imgs = out_dir / "images"
        out_imgs.mkdir(parents=True, exist_ok=True)
        for img_f in sorted(imgs_src.iterdir()):
            if img_f.is_file():
                shutil.copy2(img_f, out_imgs / img_f.name)

    quizzy_json = draft_to_quizzy_json(ordered_qs, ak_map, chapter_title)
    out_json_p = out_dir / f"{slug}.json"
    out_html_p = out_dir / f"{slug}.html"
    if (output_mode or "").lower() == "test":
        final_obj = quizzy_json_to_custom_test_data(quizzy_json, test_name=chapter_title)
        out_json_p.write_text(json.dumps(final_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        write_custom_test_html(final_obj, out_html_p, asset_base_dir=out_dir, embed_images=True)
    else:
        out_json_p.write_text(json.dumps(quizzy_json, ensure_ascii=False, indent=2), encoding="utf-8")
        write_question_cafe_html(quizzy_json, out_html_p, asset_base_dir=out_dir, embed_images=True)
    zip_path = _build_zip(out_dir, slug)

    all_qnums = [int(q["n"]) for q in ordered_qs]
    missing_q = sorted(set(range(1, max(all_qnums) + 1)) - set(all_qnums)) if all_qnums else []
    missing_ak = [int(q["n"]) for q in ordered_qs if q["n"] not in ak_map]
    topics = collect_topics(ordered_qs)
    checks, st_t, opt_t = _run_local_quality_checks(
        quizzy_json,
        out_dir,
        {
            "options_match": "OK",
            "images_right_place": "OK",
            "required_media_present": "OK",
            "no_misplaced_images": "OK",
            "tables_ok": "OK",
            "opt_table_last": "OK",
        },
    )
    svg_qs = sorted(
        int(q["n"])
        for q in ordered_qs
        if any(str(x or "").startswith("data:image/svg+xml") for x in ([q.get("image_url")] + list(q.get("images") or [])))
    )
    crop_qs = sorted(
        int(q["n"])
        for q in ordered_qs
        if any(str(x or "").strip() and not str(x or "").startswith("data:image/svg+xml") for x in ([q.get("image_url")] + list(q.get("images") or [])))
    )
    usage_line = f"P5 Direct ({len(groups)} chunk(s)) · {router.format_usage_line()}" + (f" | ⚠️ {failed_note}" if failed_note else "")
    summary_html = _build_rich_table_html(
        chapter_title=chapter_title,
        elapsed_text=_format_elapsed(time.time() - t0),
        total_q=len(ordered_qs),
        missing_qs=missing_q,
        missing_ak=missing_ak,
        topic_count=len(topics),
        svg_qnums=svg_qs,
        crop_qnums=crop_qs,
        table_qnums=st_t,
        opt_table_qnums=opt_t,
        checks=checks,
        usage_line=usage_line,
    )
    elapsed_s = time.time() - t0
    return {
        "ok": True,
        "mode": "p5_direct",
        "partial": bool(failed_note),
        "output_mode": output_mode,
        "chapter": chapter_title,
        "slug": slug,
        "html_path": str(out_html_p),
        "json_path": str(out_json_p),
        "zip_path": str(zip_path),
        "total_questions": len(ordered_qs),
        "partial_error": failed_note,
        "elapsed_seconds": round(elapsed_s, 1),
        "elapsed_text": _format_elapsed(elapsed_s),
        "compact_summary_html": summary_html,
        "compact_summary": f"⚡ P5 Direct Done: {chapter_title} ({len(ordered_qs)} Qs · {len(topics)} topics · {router.format_usage_line()})",
    }


def run_antigravity_pack_pipeline(
    pdf_path: Path,
    work_dir: Path,
    chapter_title: str,
    on_status: Callable[[str], None] | None = None,
    output_mode: str = "quizzy",
    max_zip_bytes: int = 2 * 1024 * 1024 * 1024,
) -> dict[str, Any]:
    """P7 · Antigravity: run ONLY MinerU and return 1 zip containing MinerU results + original PDF.
    If the combined zip exceeds max_zip_bytes (default 2 GB), fall back to the MinerU-only bundle zip (like P4)."""
    t0 = time.time()
    load_dotenv_light(ROOT_DIR / ".env")
    os.environ.setdefault("SKIP_RAPIDOCR", "1")
    pdf_path = pdf_path.resolve()
    ocr_root = work_dir / "ocr"
    export_dir = work_dir / "antigravity_export"
    ocr_root.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    def emit(msg: str) -> None:
        print(msg, flush=True)
        if on_status:
            try:
                on_status(msg)
            except Exception:
                pass

    emit(f"⏳ [P7 Antigravity] Extracting `{pdf_path.name}` with MinerU...")
    ocr_dir = ocr_root / pdf_path.stem
    parse_cmd = [
        sys.executable,
        str(ROOT_DIR / "parse_mineru.py"),
        str(pdf_path),
        "--model-version",
        "vlm",
        "--ocr",
        "true",
        "--output-dir",
        str(ocr_root),
        "--optimize-dpi",
        "0",
        "--per-file",
        "--prefer-chunks",
        "--chunk-max-pages",
        "1",
    ]
    proc = subprocess.run(parse_cmd, cwd=str(ROOT_DIR), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"MinerU failed with exit code {proc.returncode}")

    slug = slugify(chapter_title)
    mineru_only_zip = export_dir / f"{slug}_mineru_bundle.zip"
    has_mineru_only = _build_mineru_bundle_zip(ocr_dir, mineru_only_zip, slug)
    if not has_mineru_only:
        raise RuntimeError("MinerU produced no output files to bundle.")

    full_zip = export_dir / f"{slug}_antigravity.zip"
    has_full = _build_mineru_bundle_zip(ocr_dir, full_zip, slug, include_pdf=pdf_path)

    exceeded_limit = False
    chosen_zip = full_zip
    if not has_full or full_zip.stat().st_size > max_zip_bytes:
        exceeded_limit = True
        chosen_zip = mineru_only_zip
        if full_zip.is_file():
            try:
                full_zip.unlink()
            except OSError:
                pass

    elapsed_text = _format_elapsed(time.time() - t0)
    size_mb = chosen_zip.stat().st_size / (1024 * 1024)
    if exceeded_limit:
        summary = (
            f"🛸 P7 Antigravity Pack: {chapter_title} ({elapsed_text})\n"
            f"Combined PDF + MinerU ZIP exceeded the 2 GB limit, so sending MinerU-only bundle ({size_mb:.1f} MB) like P4.\n"
            "Upload this ZIP + your original PDF to Antigravity and paste the repo link!"
        )
    else:
        summary = (
            f"🛸 P7 Antigravity Pack Ready: {chapter_title} ({elapsed_text} · {size_mb:.1f} MB)\n"
            "Contains: MinerU content_list.json + .md + images/* + original PDF.\n"
            "Upload this 1 ZIP to Antigravity (with the repo link) — no extra prompt needed!"
        )

    return {
        "ok": True,
        "mode": "antigravity_pack",
        "output_mode": output_mode,
        "chapter": chapter_title,
        "slug": slug,
        "zip_path": str(chosen_zip),
        "fallback_zip_path": str(mineru_only_zip),
        "includes_pdf": not exceeded_limit,
        "exceeded_limit": exceeded_limit,
        "size_mb": round(size_mb, 2),
        "elapsed_text": elapsed_text,
        "compact_summary": summary,
    }





