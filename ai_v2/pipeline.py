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

from ai_v2.extractor import extract_pdf_in_batches
from ai_v2.router import MultiProviderRouter
from ai_v2.svg_gen import generate_svgs_for_items
from render_quizzy_html import write_question_cafe_html
from telegram_bot.constants import load_dotenv_light

UUID_NS = uuid.UUID("7f3d5f1c-5b9a-4e28-9f1d-08c6f2f0d921")


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "item").lower()).strip("-")
    return s or "item"


def _crop_bbox_300dpi(doc: fitz.Document, page_1idx: int, bbox_1000: list[float], out_path: Path, pad: float = 6.0) -> bool:
    if page_1idx < 1 or page_1idx > len(doc):
        return False
    page = doc[page_1idx - 1]
    w = float(page.rect.width) or 1.0
    h = float(page.rect.height) or 1.0
    x0, y0, x1, y1 = bbox_1000
    x0 = max(0.0, x0 - pad)
    y0 = max(0.0, y0 - pad)
    x1 = min(1000.0, x1 + pad)
    y1 = min(1000.0, y1 + pad)
    rect = fitz.Rect(x0 / 1000.0 * w, y0 / 1000.0 * h, x1 / 1000.0 * w, y1 / 1000.0 * h)
    if rect.width < 4 or rect.height < 4:
        return False
    page.get_pixmap(clip=rect, dpi=300).save(str(out_path))
    return True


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
    router: MultiProviderRouter,
    work_dir: Path,
    pages_scanned: int,
    emit: Callable[[str], None],
) -> tuple[list[dict[str, Any]], dict[int, int], int]:
    """High-accuracy strong-tier pass: fixes missing Qs, blank options, missing AKs, and bad topics."""
    if not ordered_qs:
        return ordered_qs, ak_map, 0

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

    needs_fix = bool(missing_qs or bad_opts or missing_ak or non_contig)
    if not needs_fix:
        return ordered_qs, ak_map, 0

    emit(
        f"🔎 [AI v2] Accuracy check found gaps (missQ={len(missing_qs)}, badOpt={len(bad_opts)}, "
        f"missAK={len(missing_ak)}, topicIssue={len(non_contig)}); fixing with strong AI..."
    )

    tmp_dir = work_dir / "_verify_pngs"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pngs: list[Path] = []
    doc = fitz.open(pdf_path)
    fixes = 0
    try:
        # Render up to all scanned question pages (max 16) at 130 DPI for complete global accuracy
        p_end = min(len(doc), pages_scanned, 16)
        for p1 in range(1, p_end + 1):
            out_p = tmp_dir / f"v_p{p1:02d}.png"
            doc[p1 - 1].get_pixmap(dpi=130).save(str(out_p))
            pngs.append(out_p)
    finally:
        doc.close()

    try:
        prompt = (
            "HIGH-ACCURACY VERIFICATION & REPAIR PASS.\n"
            f"Current extracted questions: {len(ordered_qs)} (1..{max_q}).\n"
            f"Missing Q#: {missing_qs}\n"
            f"Questions with missing/blank options: {bad_opts}\n"
            f"Questions missing answer key: {missing_ak}\n"
            f"Current topic summary (topic, min_q, max_q, count): {json.dumps(topic_ranges, ensure_ascii=False)}\n"
            f"Non-contiguous topics: {non_contig}\n\n"
            "Inspect the attached PDF page(s) carefully and return STRICT JSON fixing ALL issues:\n"
            "1. `insert_or_fix_qs`: complete objects for every missing Q# or bad-option Q# using exact printed text, 4 options, exact topic, and exact `si`/`oi` bbox (`p` 1-based, `b` [x0,y0,x1,y1] 0..1000, `k`: `svg` or `crop`).\n"
            "2. `ak`: answer key mapping for every missing AK Q# (`a/1→0, b/2→1, c/3→2, d/4→3`).\n"
            "3. `topic_ranges`: ONLY if any topic is missing/merged/non-contiguous, provide the exact printed topic ranges covering 1..max_q cleanly: `[{\"t\": \"<exact printed heading>\", \"s\": 1, \"e\": 10}]`.\n\n"
            "Return STRICT JSON ONLY:\n"
            '{"insert_or_fix_qs": [], "ak": {}, "topic_ranges": []}'
        )
        raw = router.generate_json(prompt, pngs, tier="strong", label="verify_and_fix", max_tokens=8192)
    except Exception as exc:
        emit(f"⚠️ Strong verify pass skipped: {exc}")
        return ordered_qs, ak_map, 0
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

    return [q_by_num[k] for k in sorted(q_by_num)], ak_map, fixes


def _build_rich_table_html(
    chapter_title: str,
    elapsed_text: str,
    total_q: int,
    missing_qs: list[int],
    missing_ak: list[int],
    topic_count: int,
    svg_qnums: list[int],
    crop_qnums: list[int],
    usage_line: str,
) -> str:
    import html as _html

    q_status = "OK" if not missing_qs else f"MISS {len(missing_qs)}"
    rows = [
        ("Total Questions", str(total_q), q_status),
        ("Total Topics", str(topic_count), "OK"),
        ("SVG Qs", str(len(svg_qnums)), _fmt_qlist(svg_qnums)),
        ("Real Image Qs", str(len(crop_qnums)), _fmt_qlist(crop_qnums)),
    ]
    if missing_qs:
        rows.append(("Missing Q#", str(len(missing_qs)), _fmt_qlist(missing_qs)))
    if missing_ak:
        rows.append(("Missing AK", str(len(missing_ak)), _fmt_qlist(missing_ak)))

    w1 = max(len("Metric"), *(len(r[0]) for r in rows))
    w2 = max(len("Count"), *(len(r[1]) for r in rows))
    w3 = max(len("Details / Q#"), *(len(r[2]) for r in rows))
    sep = f"+-{'-' * w1}-+-{'-' * w2}-+-{'-' * w3}-+"
    lines = [
        sep,
        f"| {'Metric':<{w1}} | {'Count':>{w2}} | {'Details / Q#':<{w3}} |",
        sep,
    ]
    for m, c, d in rows:
        lines.append(f"| {m:<{w1}} | {c:>{w2}} | {d:<{w3}} |")
    lines.append(sep)
    header = f"<b>✅ {_html.escape(chapter_title)}</b> (AI v2 · {_html.escape(elapsed_text)})"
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


def run_ai_v2_pipeline(
    pdf_path: Path,
    work_dir: Path,
    chapter_title: str,
    on_status: Callable[[str], None] | None = None,
    pages_per_batch: int = 3,
    crop_dpi: int = 300,
    cropper_key: str = "none",
    provider_override: str = "auto",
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

    # Step 2: 3-page batched AI extraction with checkpoint/resume
    router = MultiProviderRouter(
        pace_seconds=float(os.environ.get("AI_V2_PACE_SECONDS", "3")),
        on_status=emit,
        provider_override=provider_override,
    )
    if not router.has_any_provider():
        raise RuntimeError(
            f"No AI provider key found for '{provider_override}'! Set OPENROUTER_API_KEY and/or GEMINI_API_KEY."
        )

    ordered_qs, ak_map, pages_scanned = extract_pdf_in_batches(
        pdf_path=pdf_path,
        ocr_dir=ocr_dir,
        chapter_title=chapter_title,
        router=router,
        work_dir=work_dir,
        pages_per_batch=int(os.environ.get("AI_V2_PAGES_PER_BATCH", str(pages_per_batch))),
        on_status=emit,
    )

    # Step 2b: Strong-tier accuracy verification & auto-fix pass (missing Qs, bad opts, AK, topics)
    verify_fixes = 0
    ordered_qs, ak_map, verify_fixes = _verify_and_fix_with_strong_ai(
        pdf_path=pdf_path,
        ordered_qs=ordered_qs,
        ak_map=ak_map,
        router=router,
        work_dir=work_dir,
        pages_scanned=pages_scanned,
        emit=emit,
    )

    # Step 3: Local 300-DPI cropping for ALL tagged figures (both 'crop' and 'svg'!)
    emit(f"✂️ [AI v2] Step 3/4: Cropping figures locally at {crop_dpi} DPI...")
    svg_tasks: list[dict[str, Any]] = []
    crop_count = 0
    doc = fitz.open(pdf_path)
    try:
        for q in ordered_qs:
            qn = int(q["n"])
            resolved_si: list[str] = []
            for idx, item in enumerate(q.get("si") or []):
                fname = f"q{qn:03d}_s{idx}.png"
                dest = imgs_dir / fname
                if _crop_bbox_300dpi(doc, int(item["p"]), item["b"], dest):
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
                    if _crop_bbox_300dpi(doc, int(item["p"]), item["b"], dest):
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

    # Step 4: Separate SVG pass (ONLY for k='svg' items; falls back to 300-DPI PNG on error!)
    svg_uris: dict[str, str] = {}
    svg_ok = 0
    svg_fallback = 0
    enable_svg = os.environ.get("AI_V2_ENABLE_SVG", "1").strip().lower() not in ("0", "false", "no")
    if enable_svg and svg_tasks:
        emit(f"🎨 [AI v2] Step 4/4: Converting {len(svg_tasks)} diagram(s)/graph(s) to vector SVG...")
        svg_uris, svg_ok, svg_fallback = generate_svgs_for_items(router, svg_tasks, batch_size=4)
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

    json_path = out_dir / f"{slug}.json"
    html_path = out_dir / f"{slug}.html"
    json_path.write_text(json.dumps(quizzy_json, ensure_ascii=False, indent=2), encoding="utf-8")
    write_question_cafe_html(quizzy_json, html_path, asset_base_dir=out_dir, embed_images=True)
    zip_path = _build_zip(out_dir, slug)

    qnums = [int(q["n"]) for q in ordered_qs]
    missing_q_nums = sorted(set(range(1, max(qnums) + 1)) - set(qnums)) if qnums else []
    elapsed_s = time.time() - t0
    gc.collect()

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
        usage_line=router.format_usage_line() + (f" | auto-fixes: {verify_fixes}" if verify_fixes else ""),
    )

    return {
        "ok": True,
        "pdf_name": pdf_path.name,
        "chapter": chapter_title,
        "slug": slug,
        "mode": "ai_v2",
        "elapsed_seconds": round(elapsed_s, 1),
        "elapsed_text": _format_elapsed(elapsed_s),
        "total_questions": len(ordered_qs),
        "topics": topic_order,
        "svg_qnums": svg_qnums,
        "crop_qnums": crop_qnums,
        "missing_q_nums": missing_q_nums,
        "missing_ak": missing_ak,
        "verify_fixes": verify_fixes,
        "html_path": str(html_path),
        "json_path": str(json_path),
        "zip_path": str(zip_path),
        "quota_text": router.format_usage_line(),
        "compact_summary_html": summary_html,
        "compact_summary": (
            f"✅ {chapter_title} | Qs: {len(ordered_qs)} | Topics: {len(topic_order)} | "
            f"SVG Qs: {len(svg_qnums)} | Real Image Qs: {len(crop_qnums)}"
        ),
    }
