"""Isolated per-PDF worker subprocess for low-RAM (Render Free 512 MB) execution.

Runs the full workflow for a single PDF:
  1. MinerU VLM parse (`--ocr true --optimize-dpi 0 --per-file --prefer-chunks`)
  2. Deterministic QUIZZY conversion + `_audit/` crop bundle
  3. Gemini Flaws + Tail Boundary pass (top models: Hydrogen -> Helium -> 3.8 Flash)
  4. (In `deep` mode) Gemini page-by-page verification (4-page batches)
  5. Re-convert with merged `<slug>.repairs.json` + standalone base64 HTML + ZIP bundle

Outputs a JSON summary file at `--result-json` containing paths to the final `.zip`
and `.html` files plus exact question counts, topics, issues before/after, and quota usage.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ai_repair import _build_pdf_anchor_index, _merge_repairs_into_file, audit_and_repair_output, audit_quizzy_json, load_dotenv
from convert_to_quizzy import DEFAULT_RULES, convert_mineru_dir, deep_merge_rules
from render_quizzy_html import write_question_cafe_html
from telegram_bot.allen_crop_adapter import apply_allen_full_crops
from telegram_bot.constants import build_model_chain, cropper_label
from telegram_bot.gemini_verifier import GeminiVerifier, build_verification_result, compute_html_stats
from telegram_bot.quota_tracker import QuotaTracker


def _log_mem(label: str) -> None:
    """Log current and peak RSS (MB) on Linux so Render Logs pinpoint any RAM spike."""
    parts: list[str] = []
    try:
        proc_status = Path("/proc/self/status")
        if proc_status.is_file():
            for ln in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("VmRSS:"):
                    kb = int(ln.split()[1])
                    parts.append(f"rss={kb / 1024:.1f}MB")
                    break
    except Exception:
        pass
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024
        parts.append(f"peak={peak_mb:.1f}MB")
    except Exception:
        pass
    if parts:
        print(f"[MEM] {label}: {' '.join(parts)}", flush=True)


def _release_mem(label: str) -> None:
    gc.collect()
    try:
        fitz.TOOLS.store_shrink(100)
    except Exception:
        pass
    _log_mem(label)


def derive_chapter_title_from_pdf(pdf_path: Path) -> str:
    """Turn '09 - Biomolecules.pdf' or '03_Kinematics.pdf' into a clean chapter title."""
    stem = pdf_path.stem.strip()
    stem = re.sub(r"^\s*\d+\s*[-_–.]+\s*", "", stem)
    stem = re.sub(r"[_]+", " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" -_–.")
    return stem or pdf_path.stem


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins}m {secs}s"
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"


def _emit_status(status_file: Path | None, msg: str) -> None:
    print(msg, flush=True)
    if status_file is not None:
        try:
            status_file.write_text(msg, encoding="utf-8")
        except OSError:
            pass


def _build_zip_bundle(out_dir: Path, slug: str) -> Path:
    zip_path = out_dir.parent / f"{slug}.zip"
    if zip_path.is_file():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in (f"{slug}.json", f"{slug}.html", f"{slug}.repairs.json"):
            fp = out_dir / fname
            if fp.is_file():
                zf.write(fp, arcname=fname)
        imgs_dir = out_dir / "images"
        if imgs_dir.is_dir():
            for img in sorted(imgs_dir.iterdir()):
                if img.is_file():
                    zf.write(img, arcname=f"images/{img.name}")
    return zip_path


def process_single_pdf(
    pdf_path: Path,
    work_dir: Path,
    mode: str,
    quota_state_path: Path,
    status_file: Path | None = None,
    pages_per_batch: int = 4,
    primary_model: str | None = None,
    chapter_override: str | None = None,
    cropper_key: str = "none",
) -> dict[str, Any]:
    t_start = time.time()
    load_dotenv(ROOT_DIR / ".env")
    os.environ.setdefault("SKIP_RAPIDOCR", "1")

    pdf_path = pdf_path.resolve()
    chapter_title = (chapter_override or "").strip() or derive_chapter_title_from_pdf(pdf_path)
    ocr_root = work_dir / "ocr"
    out_dir = work_dir / "quizzy"
    tmp_dir = work_dir / "tmp_pages"
    ocr_root.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: MinerU OCR
    _emit_status(status_file, f"⏳ Step 1/3: Parsing `{pdf_path.name}` with MinerU VLM...")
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
        raise RuntimeError(f"MinerU parsing failed (exit {proc.returncode}) for {pdf_path.name}")

    ocr_dir = ocr_root / pdf_path.stem
    if not list(ocr_dir.glob("*_content_list.json")):
        raise FileNotFoundError(f"Missing *_content_list.json in {ocr_dir}")

    # Step 2: Deterministic convert + audit bundle
    _log_mem("after_mineru")
    _emit_status(status_file, f"⚙️ Step 2a/3: Converting `{pdf_path.name}` to QUIZZY JSON...")
    rules = dict(DEFAULT_RULES)
    rules_path = ROOT_DIR / "rules.json"
    if rules_path.is_file():
        rules = deep_merge_rules(rules, json.loads(rules_path.read_text(encoding="utf-8")))

    json_path, quizzy_json, warnings = convert_mineru_dir(
        input_dir=ocr_dir,
        output_dir=out_dir,
        rules=rules,
        chapter_override=chapter_title,
        pdf_path=pdf_path,
        repairs={},
        load_local_repairs=True,
    )
    slug = json_path.stem
    repairs_path = out_dir / f"{slug}.repairs.json"
    _release_mem("after_convert")

    _emit_status(status_file, f"🔎 Step 2b/3: Auditing & cropping flagged strips for `{pdf_path.name}`...")
    audit_res = audit_and_repair_output(
        output_dir=out_dir,
        input_dir=ocr_dir,
        rules=rules,
        chapter_override=chapter_title,
        pdf_path=pdf_path,
        converter_warnings=warnings,
        apply_ai=False,
        include_tail_always=True,
        generate_html=False,
        crop_dpi=int(os.environ.get("AUDIT_CROP_DPI", "120")),
        max_crops=int(os.environ.get("AUDIT_MAX_CROPS", "30")),
    )
    before_report = audit_res["before"]
    _release_mem("after_audit_crops")

    # Optional Allen full-crop pass (BEFORE Gemini so Gemini skips re-fixing cropped options!)
    crop_cache_dir: Path | None = None
    full_crop_summary: list[str] = []
    if cropper_key in ("old_allen", "new_allen"):
        _emit_status(status_file, f"✂️ Checking multi-image / image-table questions ({cropper_label(cropper_key)})...")
        fc_cnt, fc_sum, crop_cache_dir = apply_allen_full_crops(
            pdf_path=pdf_path,
            cropper_key=cropper_key,
            quizzy_json=quizzy_json,
            out_dir=out_dir,
            repairs_path=repairs_path,
        )
        if fc_sum:
            full_crop_summary.extend(fc_sum)
        if fc_cnt > 0:
            json_path, quizzy_json, warnings = convert_mineru_dir(
                input_dir=ocr_dir,
                output_dir=out_dir,
                rules=rules,
                chapter_override=chapter_title,
                pdf_path=pdf_path,
                repairs={},
                load_local_repairs=True,
            )
        _release_mem("after_allen_crop")

    # Quota tracker
    base_models = [
        m.strip()
        for m in (os.environ.get("GEMINI_MODELS") or "gemini-4-hydrogen,gemini-helium,gemini-3.8-flash").split(",")
        if m.strip()
    ]
    model_prefs = build_model_chain(primary_model, base_models)
    quota = QuotaTracker(
        models=model_prefs,
        rpd_limit=int(os.environ.get("GEMINI_RPD_LIMIT", "20")),
        rpm_limit=int(os.environ.get("GEMINI_RPM_LIMIT", "5")),
        tpm_limit=int(os.environ.get("GEMINI_TPM_LIMIT", "250000")),
        state_path=quota_state_path,
    )
    quota.start_pdf_session()

    gemini_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    flaw_changes = 0
    deep_changes = 0
    flaw_summary: list[str] = []
    deep_summary: list[str] = []
    missing_diags_map: dict[int, dict[str, Any]] = {}
    gemini_full_crops: set[int] = set()
    ai_note = ""
    verifier: GeminiVerifier | None = None

    if gemini_key:
        _emit_status(status_file, f"🤖 Step 2c/3: Connecting to Gemini ({model_prefs[0]})...")
        verifier = GeminiVerifier(
            api_key=gemini_key,
            quota_tracker=quota,
            model_preferences=model_prefs,
            pace_seconds=float(os.environ.get("GEMINI_PACE_SECONDS", "14")),
            on_status=lambda m: _emit_status(status_file, m),
        )
        try:
            flaw_changes, flaw_missing, flaw_summary, fc_flaw = verifier.run_flaw_and_tail_pass(
                pdf_path=pdf_path,
                quizzy_json=quizzy_json,
                audit_report=before_report,
                audit_dir=out_dir / "_audit",
                repairs_path=repairs_path,
                tmp_dir=tmp_dir,
                ocr_dir=ocr_dir,
            )
            gemini_full_crops.update(fc_flaw)
            for md in flaw_missing:
                missing_diags_map[int(md["q_num"])] = md
            if flaw_changes > 0:
                json_path, quizzy_json, warnings = convert_mineru_dir(
                    input_dir=ocr_dir,
                    output_dir=out_dir,
                    rules=rules,
                    chapter_override=chapter_title,
                    pdf_path=pdf_path,
                    repairs={},
                    load_local_repairs=True,
                )
            _release_mem("after_gemini_flaw")

            if mode == "deep":
                deep_changes, deep_missing, deep_summary, fc_deep = verifier.run_deep_page_verification(
                    pdf_path=pdf_path,
                    ocr_dir=ocr_dir,
                    quizzy_json=quizzy_json,
                    repairs_path=repairs_path,
                    tmp_dir=tmp_dir,
                    pages_per_batch=pages_per_batch,
                    solution_pages_per_batch=int(os.environ.get("SOLUTION_PAGES_PER_BATCH", "6")),
                )
                gemini_full_crops.update(fc_deep)
                for md in deep_missing:
                    missing_diags_map[int(md["q_num"])] = md
                _release_mem("after_gemini_deep")
        except Exception as exc:
            ai_note = f"Gemini stopped early: {exc}"
            _emit_status(status_file, f"⚠️ {ai_note}")
    else:
        ai_note = "GEMINI_API_KEY not set; returned MinerU + deterministic output."

    # Second targeted full-crop pass if Gemini flagged any additional `use_full_crop` questions
    if cropper_key in ("old_allen", "new_allen") and gemini_full_crops:
        fc_cnt2, fc_sum2, crop_cache_dir = apply_allen_full_crops(
            pdf_path=pdf_path,
            cropper_key=cropper_key,
            quizzy_json=quizzy_json,
            out_dir=out_dir,
            repairs_path=repairs_path,
            force_qnums=gemini_full_crops,
            cached_crop_dir=crop_cache_dir,
        )
        if fc_sum2:
            full_crop_summary.extend(s for s in fc_sum2 if s not in full_crop_summary)

    if crop_cache_dir is not None:
        shutil.rmtree(crop_cache_dir, ignore_errors=True)

    # Final convert + HTML + ZIP
    _emit_status(status_file, "📦 Building final QUIZZY JSON, standalone HTML, and ZIP...")
    json_path, quizzy_json, final_warnings = convert_mineru_dir(
        input_dir=ocr_dir,
        output_dir=out_dir,
        rules=rules,
        chapter_override=chapter_title,
        pdf_path=pdf_path,
        repairs={},
        load_local_repairs=True,
    )
    html_path = out_dir / f"{slug}.html"
    write_question_cafe_html(quizzy_json, html_path, asset_base_dir=out_dir, embed_images=True)
    after_report = audit_quizzy_json(quizzy_json, converter_warnings=final_warnings, include_tail_always=False)
    zip_path = _build_zip_bundle(out_dir, slug)
    _release_mem("after_final_bundle")

    # Final AI reconciliation check (PDF vs HTML total questions, topics, and diagrams)
    html_stats = compute_html_stats(quizzy_json)
    verification: dict[str, Any] = build_verification_result(
        html_stats,
        fallback_note="Deterministic HTML stats (AI check unavailable).",
    )
    if gemini_key:
        try:
            verify_client = verifier or GeminiVerifier(
                api_key=gemini_key,
                quota_tracker=quota,
                model_preferences=model_prefs,
                pace_seconds=float(os.environ.get("GEMINI_PACE_SECONDS", "14")),
                on_status=lambda m: _emit_status(status_file, m),
            )
            verification = verify_client.run_final_ai_verification(
                pdf_path=pdf_path,
                ocr_dir=ocr_dir,
                quizzy_json=quizzy_json,
                tmp_dir=tmp_dir,
            )
        except Exception as v_exc:
            verification = build_verification_result(
                html_stats,
                fallback_note=f"AI verification skipped: {str(v_exc)[:120]}",
            )
            _emit_status(status_file, f"⚠️ Final AI check skipped: {v_exc}")
    _release_mem("after_final_verify")

    # Free temporary rendered pages immediately
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Drop false missing_diagram warnings for questions that already have images after repairs
    final_q_has_img: dict[int, bool] = {}
    for ex in quizzy_json.get("chapters") or []:
        for t in ex.get("topics") or []:
            for q in t.get("questions") or []:
                qn = int(q.get("originalNumber") or 0)
                if q.get("image_url") or q.get("images") or any(bool(im) for im in (q.get("optionImages") or [])):
                    final_q_has_img[qn] = True
    missing_diagrams = [
        missing_diags_map[k]
        for k in sorted(missing_diags_map)
        if not final_q_has_img.get(k, False)
    ]
    elapsed_s = time.time() - t_start

    return {
        "ok": True,
        "pdf_name": pdf_path.name,
        "chapter": quizzy_json.get("name"),
        "slug": slug,
        "mode": mode,
        "primary_model": primary_model or "auto",
        "elapsed_seconds": round(elapsed_s, 1),
        "elapsed_text": _format_elapsed(elapsed_s),
        "total_questions": after_report["total_questions"],
        "topics": after_report["known_topics"],
        "before_issues": before_report["issue_count"],
        "after_issues": after_report["issue_count"],
        "after_issues_by_type": after_report["issues_by_type"],
        "flaw_changes": flaw_changes,
        "deep_changes": deep_changes,
        "flaw_summary": flaw_summary,
        "deep_summary": deep_summary,
        "cropper": cropper_key,
        "full_crop_summary": full_crop_summary,
        "missing_diagrams": missing_diagrams,
        "verification": verification,
        "ai_note": ai_note,
        "html_path": str(html_path),
        "json_path": str(json_path),
        "zip_path": str(zip_path),
        "ocr_dir": str(ocr_dir),
        "out_dir": str(out_dir),
        "pdf_path": str(pdf_path),
        "quota_text": quota.format_pdf_usage_text(),
        "quota_snapshot": quota.snapshot(),
    }


def recrop_missing_diagrams(
    pdf_path: Path,
    ocr_dir: Path,
    out_dir: Path,
    slug: str,
    target_items: list[dict[str, Any]],
    status_file: Path | None = None,
) -> dict[str, Any]:
    """Re-parse ONLY the PDF page(s) containing missing diagrams via MinerU and attach images."""
    load_dotenv(ROOT_DIR / ".env")
    os.environ.setdefault("SKIP_RAPIDOCR", "1")

    pdf_path = pdf_path.resolve()
    ocr_dir = ocr_dir.resolve()
    out_dir = out_dir.resolve()
    recrop_root = out_dir.parent / "_recrop_tmp"
    if recrop_root.exists():
        shutil.rmtree(recrop_root, ignore_errors=True)
    recrop_root.mkdir(parents=True, exist_ok=True)

    # Determine unique 1-based PDF pages to re-parse
    pages_to_parse = sorted({int(it["page"]) for it in target_items if int(it.get("page") or 0) > 0})
    if not pages_to_parse:
        raise ValueError("No valid PDF page numbers found for /recrop.")

    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    valid_pages = [p for p in pages_to_parse if 1 <= p <= total_pages]
    if not valid_pages:
        doc.close()
        raise ValueError(f"Requested page(s) {pages_to_parse} outside PDF length {total_pages}.")

    attached_summary: list[str] = []
    patch_qs: dict[str, Any] = {}
    out_images_dir = out_dir / "images"
    out_images_dir.mkdir(parents=True, exist_ok=True)

    try:
        for p_num in valid_pages:
            slice_pdf = recrop_root / f"page_{p_num:02d}.pdf"
            single_doc = fitz.open()
            single_doc.insert_pdf(doc, from_page=p_num - 1, to_page=p_num - 1)
            single_doc.save(str(slice_pdf), deflate=True, garbage=4)
            single_doc.close()

            _emit_status(status_file, f"🖼️ /recrop: Sending ONLY page {p_num} to MinerU VLM...")
            parse_cmd = [
                sys.executable,
                str(ROOT_DIR / "parse_mineru.py"),
                str(slice_pdf),
                "--model-version",
                "vlm",
                "--ocr",
                "true",
                "--output-dir",
                str(recrop_root / "ocr"),
                "--optimize-dpi",
                "0",
                "--per-file",
                "--prefer-chunks",
                "--chunk-max-pages",
                "1",
            ]
            proc = subprocess.run(parse_cmd, cwd=str(ROOT_DIR), check=False)
            if proc.returncode != 0:
                attached_summary.append(f"p.{p_num}: MinerU failed (exit {proc.returncode})")
                continue

            p_ocr_dir = recrop_root / "ocr" / slice_pdf.stem
            cl_files = sorted(p_ocr_dir.glob("*_content_list.json"))
            if not cl_files:
                attached_summary.append(f"p.{p_num}: no content_list.json returned")
                continue

            blocks = json.loads(cl_files[0].read_text(encoding="utf-8"))
            anchors = _build_pdf_anchor_index(blocks, DEFAULT_RULES)

            # Map every image block on this single page to its nearest active question number
            q_images: dict[int, list[str]] = {}
            cur_q: int | None = None
            from convert_to_quizzy import Q_START_RE

            for b in blocks:
                if b.get("type") == "text":
                    for ln in str(b.get("text") or "").splitlines():
                        m = Q_START_RE.match(ln.strip())
                        if m:
                            cur_q = int(m.group(1))
                elif b.get("type") == "image" and b.get("img_path") and cur_q is not None:
                    src = p_ocr_dir / str(b["img_path"])
                    if src.is_file():
                        dest_name = f"recrop_p{p_num:02d}_{src.name}"
                        shutil.copy2(src, out_images_dir / dest_name)
                        q_images.setdefault(cur_q, []).append(f"images/{dest_name}")

            wanted_qs = {
                int(it["q_num"])
                for it in target_items
                if int(it.get("page") or 0) == p_num and int(it.get("q_num") or 0) > 0
            }
            matched_any = False
            for qn, imgs in q_images.items():
                if qn <= 0:
                    continue
                if not wanted_qs or qn in wanted_qs:
                    patch_qs[str(qn)] = {"stem_images": imgs}
                    attached_summary.append(f"Q.{qn} (p.{p_num}): attached {len(imgs)} cropped image(s)")
                    matched_any = True

            if not matched_any:
                # Fallback: if only 1 question requested on this page and MinerU extracted >=1 image, attach all page images
                all_page_imgs: list[str] = []
                for b in blocks:
                    if b.get("type") == "image" and b.get("img_path"):
                        src = p_ocr_dir / str(b["img_path"])
                        if src.is_file():
                            dest_name = f"recrop_p{p_num:02d}_{src.name}"
                            shutil.copy2(src, out_images_dir / dest_name)
                            all_page_imgs.append(f"images/{dest_name}")
                if len(wanted_qs) == 1 and all_page_imgs:
                    qn_only = next(iter(wanted_qs))
                    patch_qs[str(qn_only)] = {"stem_images": all_page_imgs}
                    attached_summary.append(f"Q.{qn_only} (p.{p_num}): attached {len(all_page_imgs)} page image(s)")
                else:
                    attached_summary.append(f"p.{p_num}: no matching diagram image cropped by MinerU")
    finally:
        doc.close()
        shutil.rmtree(recrop_root, ignore_errors=True)

    if patch_qs:
        repairs_path = out_dir / f"{slug}.repairs.json"
        _merge_repairs_into_file(repairs_path, {"patch_questions": patch_qs})

    rules = dict(DEFAULT_RULES)
    rules_path = ROOT_DIR / "rules.json"
    if rules_path.is_file():
        rules = deep_merge_rules(rules, json.loads(rules_path.read_text(encoding="utf-8")))

    _emit_status(status_file, "📦 Rebuilding updated HTML and ZIP...")
    chapter_title = derive_chapter_title_from_pdf(pdf_path)
    json_path, quizzy_json, final_warnings = convert_mineru_dir(
        input_dir=ocr_dir,
        output_dir=out_dir,
        rules=rules,
        chapter_override=chapter_title,
        pdf_path=pdf_path,
        repairs={},
        load_local_repairs=True,
    )
    html_path = out_dir / f"{json_path.stem}.html"
    write_question_cafe_html(quizzy_json, html_path, asset_base_dir=out_dir, embed_images=True)
    zip_path = _build_zip_bundle(out_dir, json_path.stem)

    return {
        "ok": True,
        "chapter": quizzy_json.get("name"),
        "slug": json_path.stem,
        "pages_reparsed": valid_pages,
        "attached_summary": attached_summary,
        "html_path": str(html_path),
        "zip_path": str(zip_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated per-PDF worker for Telegram bot.")
    parser.add_argument("pdf_path", help="Input PDF path.")
    parser.add_argument("--work-dir", required=True, help="Per-job working directory.")
    parser.add_argument("--result-json", required=True, help="Where to write result summary JSON.")
    parser.add_argument("--quota-state", required=True, help="Quota state JSON path.")
    parser.add_argument("--status-file", default=None, help="Optional live status text file.")
    parser.add_argument("--mode", default="deep", choices=["fast", "deep"], help="Verification mode.")
    parser.add_argument("--pages-per-batch", type=int, default=4, help="PDF pages per deep Gemini batch.")
    parser.add_argument("--primary-model", default=None, help="Preferred Gemini model (falls back automatically).")
    parser.add_argument("--chapter", default=None, help="Optional chapter title override.")
    parser.add_argument("--cropper", default="none", choices=["none", "old_allen", "new_allen"], help="Optional Allen full-cropper for multi-image Qs.")
    parser.add_argument("--recrop-meta", default=None, help="JSON file describing /recrop job targets.")
    args = parser.parse_args()

    status_p = Path(args.status_file) if args.status_file else None
    try:
        if args.recrop_meta:
            meta = json.loads(Path(args.recrop_meta).read_text(encoding="utf-8"))
            res = recrop_missing_diagrams(
                pdf_path=Path(meta["pdf_path"]),
                ocr_dir=Path(meta["ocr_dir"]),
                out_dir=Path(meta["out_dir"]),
                slug=str(meta["slug"]),
                target_items=list(meta.get("targets") or []),
                status_file=status_p,
            )
        else:
            res = process_single_pdf(
                pdf_path=Path(args.pdf_path),
                work_dir=Path(args.work_dir),
                mode=args.mode,
                quota_state_path=Path(args.quota_state),
                status_file=status_p,
                pages_per_batch=args.pages_per_batch,
                primary_model=args.primary_model,
                chapter_override=args.chapter,
                cropper_key=args.cropper,
            )
    except Exception as exc:
        traceback.print_exc()
        res = {"ok": False, "error": str(exc), "pdf_name": Path(args.pdf_path).name}
        Path(args.result_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1

    Path(args.result_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
