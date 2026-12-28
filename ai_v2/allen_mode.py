"""Zero-Gemini `/allen` mode: Allen cropper -> 1-Q-per-page batch PDFs (max 100 Qs/PDF)
-> MinerU single-batch extraction -> double AK check (with red highlight box)
-> multi-select 1-PDF fixer (auto API with manual fallback)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent.parent
CROPPERS_DIR = ROOT_DIR / "croppers"
CROPPER_SCRIPTS = {
    "old_allen": CROPPERS_DIR / "allen_old.py",
    "new_allen": CROPPERS_DIR / "allen_new.py",
}
Q_WEBP_RE = re.compile(r"^q(\d+)\.webp$", re.IGNORECASE)
_OPT_MAP_1BASED = {"1": 0, "2": 1, "3": 2, "4": 3, "a": 0, "b": 1, "c": 2, "d": 3}


def _norm_ak_val(val: Any) -> int | None:
    """Convert 1-based Allen AK value (1..4 or a..d) to 0-based (0..3)."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        if 1 <= val <= 4:
            return val - 1
        return None
    s = str(val).strip().lower().strip("()., ")
    if s in _OPT_MAP_1BASED:
        return _OPT_MAP_1BASED[s]
    return None


def _clean_topic_from_dir(rel_parts: tuple[str, ...], fallback: str) -> str:
    if not rel_parts:
        return fallback
    # Typical layout: <chapter>/<section>/<topic>/q1.webp or <section>/<topic>/q1.webp
    name = rel_parts[-1]
    name = re.sub(r"^\d+\s*[-_.\s]+\s*", "", name)
    name = re.sub(r"[_]+", " ", name).strip(" -_.")
    return name or fallback


def index_allen_crop_outputs(crop_out_dir: Path, fallback_topic: str = "General") -> dict[str, Any]:
    """Scan output folder from allen_old.py / allen_new.py and collect:
    - questions: ordered list of {n, topic, section, crop_path}
    - cropper_ak: dict[int, int] (0-based)
    - ak_images: list[Path] (cropped answer_key*.webp images)
    """
    by_q: dict[int, dict[str, Any]] = {}
    cropper_ak: dict[int, int] = {}
    ak_images: list[Path] = []

    for jp in sorted(crop_out_dir.rglob("answer_key*.json")):
        try:
            raw = json.loads(jp.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        if isinstance(raw, dict):
            for k, v in raw.items():
                ks = str(k).strip()
                if ks.isdigit():
                    norm_v = _norm_ak_val(v)
                    if norm_v is not None:
                        cropper_ak[int(ks)] = norm_v

    for wp in sorted(crop_out_dir.rglob("*.webp")):
        low = wp.name.lower()
        if "answer_key" in low:
            ak_images.append(wp)
            continue
        m = Q_WEBP_RE.match(wp.name)
        if not m:
            continue
        qn = int(m.group(1))
        rel_dirs = wp.relative_to(crop_out_dir).parts[:-1]
        topic = _clean_topic_from_dir(rel_dirs, fallback_topic)
        section = rel_dirs[1] if len(rel_dirs) >= 2 else (rel_dirs[0] if rel_dirs else "")
        # Prefer first seen (usually Conceptual / Exercise-I)
        if qn not in by_q:
            by_q[qn] = {
                "n": qn,
                "topic": topic,
                "section": section,
                "crop_path": str(wp),
            }

    questions = [by_q[k] for k in sorted(by_q.keys())]
    return {
        "questions": questions,
        "cropper_ak": cropper_ak,
        "ak_images": [str(p) for p in ak_images],
    }


def run_allen_cropper(
    pdf_path: Path,
    cropper_key: str,
    crop_out_dir: Path,
    fallback_topic: str,
    on_status: Any = None,
    crop_dpi: int = 200,
) -> dict[str, Any]:
    """Run bundled allen_old.py or allen_new.py in low-RAM mode and stream live progress."""
    import os

    script = CROPPER_SCRIPTS.get(cropper_key)
    if not script or not script.is_file():
        raise RuntimeError(f"Unknown Allen cropper: {cropper_key}")
    if crop_out_dir.exists():
        shutil.rmtree(crop_out_dir, ignore_errors=True)
    crop_out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["ALLEN_LOW_RAM"] = "1"
    env["ALLEN_CROP_DPI"] = str(max(100, min(300, int(crop_dpi or 200))))
    env["ALLEN_SKIP_ZIP"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [sys.executable, str(script), str(pdf_path.resolve()), str(crop_out_dir), ""]
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail: list[str] = []
    if proc.stdout is not None:
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            print(line, flush=True)
            tail.append(line)
            if len(tail) > 15:
                tail.pop(0)
            if on_status and (
                line.startswith("Page ")
                or "audit:" in line.lower()
                or "answer key" in line.lower()
                or "Done" in line
            ):
                try:
                    on_status(f"✂️ [/allen] {line[:180]}")
                except Exception:
                    pass
    rc = proc.wait()
    if rc != 0:
        err_ctx = "\n".join(tail[-6:])
        raise RuntimeError(f"Allen cropper ({cropper_key}) exited with code {rc}\n{err_ctx}")
    if on_status:
        try:
            on_status("📦 [/allen] Indexing cropped questions & answer keys...")
        except Exception:
            pass
    data = index_allen_crop_outputs(crop_out_dir, fallback_topic=fallback_topic)
    if not data["questions"]:
        raise RuntimeError(f"Allen cropper ({cropper_key}) found 0 questions in {pdf_path.name}.")
    return data


def build_one_q_per_page_pdfs(
    questions: list[dict[str, Any]],
    out_dir: Path,
    slug: str,
    max_per_pdf: int = 100,
    margin_pt: float = 18.0,
    on_status: Any = None,
) -> list[dict[str, Any]]:
    """Build 1-question-per-page batch PDFs (max `max_per_pdf` Qs per PDF) with `margin_pt` margin on all sides.
    Returns list of batch metadata dicts: {batch_index, pdf_path, page_to_q: list[int]}."""
    import gc
    import io
    import fitz  # PyMuPDF

    out_dir.mkdir(parents=True, exist_ok=True)
    batches: list[dict[str, Any]] = []
    groups = [questions[i : i + max_per_pdf] for i in range(0, len(questions), max_per_pdf)]
    total_q = len(questions)
    done_q = 0

    for b_idx, group in enumerate(groups, start=1):
        pdf_path = out_dir / f"{slug}_allen_batch_{b_idx}_of_{len(groups)}.pdf"
        doc = fitz.open()
        page_to_q: list[int] = []
        try:
            for item in group:
                cp = Path(item["crop_path"])
                if not cp.is_file():
                    continue
                with Image.open(cp) as im:
                    w_px, h_px = im.size
                    scale = min(1.0, 540.0 / max(w_px, 1))
                    w_pt = max(120.0, w_px * scale)
                    h_pt = max(60.0, h_px * scale)
                    page_w = w_pt + 2.0 * margin_pt
                    page_h = h_pt + 2.0 * margin_pt
                    page = doc.new_page(width=page_w, height=page_h)
                    rect = fitz.Rect(margin_pt, margin_pt, margin_pt + w_pt, margin_pt + h_pt)
                    buf = io.BytesIO()
                    im.convert("RGB").save(buf, format="JPEG", quality=90)
                page.insert_image(rect, stream=buf.getvalue())
                buf.close()
                page_to_q.append(int(item["n"]))
                done_q += 1
                if on_status and (done_q % 25 == 0 or done_q == total_q):
                    try:
                        on_status(f"📄 [/allen] Packing batch {b_idx}/{len(groups)} ({done_q}/{total_q} Qs)...")
                    except Exception:
                        pass
            doc.save(str(pdf_path), deflate=True, garbage=2)
        finally:
            doc.close()
            gc.collect()
        batches.append(
            {
                "batch_index": b_idx,
                "total_batches": len(groups),
                "pdf_path": str(pdf_path),
                "page_to_q": page_to_q,
            }
        )
    return batches


def build_ak_only_pdf(ak_images: list[str], out_pdf: Path, margin_pt: float = 18.0) -> Path | None:
    """Pack cropped Answer Key image(s) into a single small PDF for MinerU AK cross-check."""
    valid = [Path(p) for p in ak_images if Path(p).is_file()]
    if not valid:
        return None
    import io
    import fitz

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    try:
        for cp in valid:
            with Image.open(cp) as im:
                w_px, h_px = im.size
                scale = min(1.0, 560.0 / max(w_px, 1))
                w_pt = max(180.0, w_px * scale)
                h_pt = max(80.0, h_px * scale)
                page = doc.new_page(width=w_pt + 2 * margin_pt, height=h_pt + 2 * margin_pt)
                buf = io.BytesIO()
                im.convert("RGB").save(buf, format="PNG")
                page.insert_image(fitz.Rect(margin_pt, margin_pt, margin_pt + w_pt, margin_pt + h_pt), stream=buf.getvalue())
        doc.save(str(out_pdf), deflate=True)
    finally:
        doc.close()
    return out_pdf


def assemble_questions_from_mineru_batches(
    questions_meta: list[dict[str, Any]],
    batches_with_cl: list[tuple[list[int], Any]],
    cropper_ak: dict[int, int],
    mineru_ak: dict[int, int],
    chapter_title: str,
) -> tuple[list[dict[str, Any]], dict[int, int], list[dict[str, Any]], list[int]]:
    """Map every MinerU content_list block strictly by `page_idx` -> exact question number.
    Zero cross-question mixing possible!

    Returns: (draft_qs, resolved_ak, ak_mismatches, flagged_qs).
    """
    from ai_v2.v3_draft import _split_question_and_options

    meta_by_q = {int(m["n"]): m for m in questions_meta}
    blocks_by_q: dict[int, list[dict[str, Any]]] = {}

    for page_to_q, raw_cl in batches_with_cl:
        if not isinstance(raw_cl, list):
            continue
        for block in raw_cl:
            if not isinstance(block, dict):
                continue
            pidx = block.get("page_idx")
            if not isinstance(pidx, int) or not (0 <= pidx < len(page_to_q)):
                continue
            qn = int(page_to_q[pidx])
            blocks_by_q.setdefault(qn, []).append(block)

    draft_qs: list[dict[str, Any]] = []
    resolved_ak: dict[int, int] = {}
    ak_mismatches: list[dict[str, Any]] = []
    flagged_qs: list[int] = []

    for qn in sorted(meta_by_q.keys()):
        meta = meta_by_q[qn]
        q_blocks = blocks_by_q.get(qn, [])
        text_parts: list[str] = []
        img_parts: list[str] = []
        has_table = False

        for b in q_blocks:
            btype = str(b.get("type") or "").lower()
            if btype == "text":
                txt = str(b.get("text") or "").strip()
                if txt:
                    text_parts.append(txt)
            elif btype == "table":
                html_body = str(b.get("table_body") or b.get("html") or "").strip()
                if html_body:
                    text_parts.append(html_body)
                    has_table = True
            elif btype in ("image", "chart", "figure"):
                img_path = str(b.get("img_path") or "").strip()
                if img_path:
                    norm_img = img_path if img_path.startswith("images/") else f"images/{Path(img_path).name}"
                    if norm_img not in img_parts:
                        img_parts.append(norm_img)

        combined = "\n".join(text_parts).strip()
        # Strip leading printed question number like "12. " or "Q12. "
        combined = re.sub(rf"^\s*(?:Q\.?\s*)?{qn}\s*[.)]\s*", "", combined, count=1).strip()
        stem, opts = _split_question_and_options(combined)
        while len(opts) < 4:
            opts.append("")

        c_ak = cropper_ak.get(qn)
        m_ak = mineru_ak.get(qn)
        if c_ak in (0, 1, 2, 3) and m_ak in (0, 1, 2, 3):
            if c_ak == m_ak:
                resolved_ak[qn] = c_ak
            else:
                ak_mismatches.append({"q": qn, "cropper_ak": c_ak, "mineru_ak": m_ak})
        elif c_ak in (0, 1, 2, 3):
            resolved_ak[qn] = c_ak
        elif m_ak in (0, 1, 2, 3):
            resolved_ak[qn] = m_ak
        else:
            ak_mismatches.append({"q": qn, "cropper_ak": None, "mineru_ak": None})

        # Flag suspicious questions for the user's Fixer grid
        empty_opts = sum(1 for o in opts[:4] if not str(o).strip())
        if not stem.strip() or empty_opts > 0 or (has_table and len(stem) < 15) or qn not in resolved_ak:
            flagged_qs.append(qn)

        draft_qs.append(
            {
                "n": qn,
                "t": meta.get("topic") or chapter_title,
                "q": stem,
                "o": opts[:4],
                "a": resolved_ak.get(qn),
                "image_url": img_parts[0] if img_parts else None,
                "images": img_parts if len(img_parts) > 1 else None,
                "crop_path": meta.get("crop_path"),
            }
        )

    return draft_qs, resolved_ak, ak_mismatches, sorted(set(flagged_qs))


def render_ak_highlight_image(
    orig_pdf_path: Path | None,
    ak_images: list[str],
    qnum: int,
    out_path: Path,
) -> Path | None:
    """Render Answer Key image with a bright red highlight box around `qnum`.
    Tries exact vector word location in the original PDF first; falls back to
    sending the cropped AK image with a crisp red header banner."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if orig_pdf_path is not None and orig_pdf_path.is_file():
        try:
            import fitz

            with fitz.open(orig_pdf_path) as doc:
                for page in doc:
                    txt = page.get_text()
                    if not re.search(r"ANSWER\s+KEY", txt, re.IGNORECASE):
                        continue
                    words = page.get_text("words")
                    # Find exact standalone Q# token inside the page
                    hit = None
                    for w in words:
                        wtxt = str(w[4]).strip().rstrip(".")
                        if wtxt == str(qnum):
                            hit = fitz.Rect(w[0], w[1], w[2], w[3])
                            break
                    if hit is not None:
                        pix = page.get_pixmap(dpi=200)
                        im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                        sx = pix.width / max(page.rect.width, 1.0)
                        sy = pix.height / max(page.rect.height, 1.0)
                        x0 = max(0, int((hit.x0 - 8) * sx))
                        y0 = max(0, int((hit.y0 - 4) * sy))
                        x1 = min(im.width - 1, int((hit.x1 + 8) * sx))
                        # Extend box downward slightly to cover the answer cell directly below Q#
                        y1 = min(im.height - 1, int((hit.y1 + 26) * sy))
                        draw = ImageDraw.Draw(im)
                        draw.rectangle([x0, y0, x1, y1], outline=(235, 30, 30), width=5)
                        # Crop a clean horizontal band around the highlighted Q# so it's readable on phone
                        band_y0 = max(0, y0 - 80)
                        band_y1 = min(im.height, y1 + 80)
                        im.crop((0, band_y0, im.width, band_y1)).save(out_path, format="PNG")
                        return out_path
        except Exception:
            pass

    # Fallback: return the first cropped AK image with a red border banner
    valid = [Path(p) for p in ak_images if Path(p).is_file()]
    if not valid:
        return None
    with Image.open(valid[0]) as im:
        rgb = im.convert("RGB")
        draw = ImageDraw.Draw(rgb)
        draw.rectangle([2, 2, rgb.width - 3, rgb.height - 3], outline=(235, 30, 30), width=6)
        rgb.save(out_path, format="PNG")
    return out_path


def build_fixer_pdf(
    crop_paths_by_q: dict[int, str],
    selected_qs: list[int],
    out_pdf: Path,
    margin_pt: float = 18.0,
) -> Path:
    """Pack selected cropped questions into ONE PDF (1 selected Q per page)
    with a crisp `Q{n}` header label so Gemini can fix them in one shot."""
    import io
    import fitz

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    try:
        for qn in sorted(set(int(x) for x in selected_qs)):
            cp_str = crop_paths_by_q.get(qn)
            if not cp_str or not Path(cp_str).is_file():
                continue
            with Image.open(cp_str) as im:
                w_px, h_px = im.size
                scale = min(1.0, 540.0 / max(w_px, 1))
                w_pt = max(140.0, w_px * scale)
                h_pt = max(70.0, h_px * scale)
                top_pad = margin_pt + 22.0
                page = doc.new_page(width=w_pt + 2 * margin_pt, height=h_pt + top_pad + margin_pt)
                page.insert_text((margin_pt, margin_pt + 13), f"Q{qn}", fontsize=13, color=(0.85, 0.1, 0.1))
                buf = io.BytesIO()
                im.convert("RGB").save(buf, format="PNG")
                page.insert_image(
                    fitz.Rect(margin_pt, top_pad, margin_pt + w_pt, top_pad + h_pt),
                    stream=buf.getvalue(),
                )
        doc.save(str(out_pdf), deflate=True)
    finally:
        doc.close()
    return out_pdf


def build_allen_fixer_prompt(
    selected_qs: list[int],
    draft_qs: list[dict[str, Any]],
    chapter_title: str,
) -> str:
    """Compact prompt paired with the 1 combined fixer PDF for either 1-call API
    auto-fix or manual Gemini chat paste-back (<= 3,000 chars per box)."""
    by_q = {int(q["n"]): q for q in draft_qs}
    subset = [
        {
            "n": qn,
            "t": by_q[qn].get("t"),
            "q": by_q[qn].get("q"),
            "o": by_q[qn].get("o"),
            "a": by_q[qn].get("a"),
            "image_url": by_q[qn].get("image_url"),
        }
        for qn in sorted(set(selected_qs))
        if qn in by_q
    ]
    return f"""Fix ONLY the listed question(s) for "{chapter_title}" by comparing the attached PDF (1 question per page, labeled Q#) against the draft JSON below.

Draft JSON for selected Q(s):
{json.dumps(subset, ensure_ascii=False)}

Rules:
- Fix OCR typos, LaTeX (`$...$`), options (exact printed order), topic name, answer key, and ALL 3 HTML table patterns:
  - `stem_table`: Match-the-Column / data table inside `question`
  - `option_matrix`: 4-row table with `<th>Option</th>` first at the VERY END of `question` and `options: ["A","B","C","D"]`
  - `per_option_table`: each option is its own mini `<table>`
- Output ONLY valid v3 patch JSON inside fenced ```json ... ``` box(es), **<= 3,000 chars per box**:
```json
{{"chunk":1,"box":1,"patches":[
  {{"q":14,"op":"set_question","value":"...exact fixed stem..."}},
  {{"q":14,"op":"set_options","options":["A","B","C","D"]}},
  {{"q":18,"op":"set_table","table_type":"option_matrix","html":"<table>...</table>","options":["A","B","C","D"]}}
]}}
```
*(You may also use `replace`, `set_option`, `set_topic`, `set_correct`, `image` with `to_svg` or `to_svg_part`.)*
"""
