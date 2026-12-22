"""3-page batched AI extractor (PDF PNGs + MinerU draft -> compact JSON with checkpoints)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import fitz  # PyMuPDF

from ai_v2.router import MultiProviderRouter

OPT_MAP = {"a": 0, "b": 1, "c": 2, "d": 3, "1": 0, "2": 1, "3": 2, "4": 3, 0: 0, 1: 1, 2: 2, 3: 3}


def _norm_correct(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int) and 0 <= val <= 3:
        return val
    s = str(val).strip().lower().strip("().")
    return OPT_MAP.get(s)


def _norm_bbox(b: Any) -> list[float] | None:
    if not isinstance(b, list) or len(b) != 4:
        return None
    try:
        vals = [float(x) for x in b]
    except (TypeError, ValueError):
        return None
    x0, y0, x1, y1 = vals
    if x1 <= x0 or y1 <= y0:
        return None
    return [max(0.0, min(995.0, x0)), max(0.0, min(995.0, y0)), max(5.0, min(1000.0, x1)), max(5.0, min(1000.0, y1))]


def _mineru_text_by_page(ocr_dir: Path | None) -> dict[int, str]:
    """Return 1-based page_num -> compact MinerU draft text (blocks + table hints)."""
    out: dict[int, str] = {}
    if ocr_dir is None:
        return out
    cl_files = sorted(ocr_dir.glob("*_content_list.json"))
    if not cl_files:
        return out
    try:
        blocks = json.loads(cl_files[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return out

    lines_by_pg: dict[int, list[str]] = {}
    for b in blocks:
        pi = b.get("page_idx")
        if pi is None:
            continue
        p1 = int(pi) + 1
        bt = b.get("type")
        if bt == "text":
            t = str(b.get("text") or "").strip()
            if t:
                lines_by_pg.setdefault(p1, []).append(t)
        elif bt == "table":
            tb = str(b.get("table_body") or "").strip()
            if tb:
                lines_by_pg.setdefault(p1, []).append(f"[TABLE] {tb}")
        elif bt == "equation":
            eq = str(b.get("text") or "").strip()
            if eq:
                lines_by_pg.setdefault(p1, []).append(eq)
    for p1, ls in lines_by_pg.items():
        out[p1] = "\n".join(ls)[:10000]
    return out


def _detect_solution_start(mineru_pages: dict[int, str], total_pages: int) -> int | None:
    """Detect trailing Hints/Solutions pages after Answer Key so main extraction skips them."""
    ak_page: int | None = None
    for p1 in sorted(mineru_pages):
        txt = mineru_pages[p1]
        if re.search(r"\banswer\s+keys?\b", txt, re.IGNORECASE):
            ak_page = p1
    if ak_page is not None and ak_page < total_pages:
        return ak_page + 1
    return None


def _build_batch_prompt(
    chapter_title: str,
    page_nums: list[int],
    total_pages: int,
    draft_text: str,
    last_topic: str,
) -> str:
    p_desc = ", ".join(str(p) for p in page_nums)
    return (
        f"Extract ALL main-exercise questions, topics, visuals, and any visible Answer Key from "
        f"chapter '{chapter_title}' — PDF page(s) {p_desc} of {total_pages}.\n"
        f"Active topic continuing from previous page: {json.dumps(last_topic, ensure_ascii=False)}\n\n"
        "MinerU OCR draft text for these exact page(s) (use as speed aid, ALWAYS trust the PDF page images for exact wording, order, headings, and figures):\n"
        f"{draft_text[:18000]}\n\n"
        "CRITICAL RULES:\n"
        "1. Skip running page headers/footers (e.g. `Biology | Chapter`, `| Chapter`, `Team Kohinoor`, `mtG`, `(Page 12)`, watermarks, `PROGRESS CHECK`, `Check your score`, `Exam Archive` after main exercise).\n"
        "2. `t` (topic): exact printed subtopic/topic heading directly above each question (preserve printed numbers like `4.3 Inheritance of Two Genes` or `IUPAC NAME`). NEVER invent or use a running header as a topic. Carry forward the previous topic until a new real printed heading appears.\n"
        "3. `q` (question): exact text with `<br>` between statements (`(i)`, `(ii)`, `I.`, `II.`, `A.`, `B.`). Format real data/column tables as clean HTML `<table><thead><tr>...</tr></thead><tbody><tr>...</tr></tbody></table>` and set `o` to `[\"A\",\"B\",\"C\",\"D\"]`.\n"
        "4. `o` (options): EXACTLY 4 strings in exact printed `(a)-(d)` / `(1)-(4)` order. Never swap option (c) into (a). For pure-image options use `\"\"`.\n"
        "5. Visuals — attach EVERY figure strictly to its OWN question (`si`) or exact option slot (`oi` length 4, `null` for text-only options). NEVER attach Q.41's diagram to Q.40!\n"
        "   Classify each visual by `k`:\n"
        "   - Simple straight-chain formula (e.g. `CH3CH2CONH2`): write inline LaTeX `$...$` inside `q`/`o` (no image entry needed).\n"
        "   - Branched chemical chain, 2D math/physics graph (`v-t`, `x-t`, `a-t`), or simple geometric/vector diagram: `{\"k\": \"svg\", \"p\": <1-based PDF page>, \"b\": [x0,y0,x1,y1], \"d\": \"<short desc>\"}`.\n"
        "   - Complex ring structure, 3D wedge-dash, multi-part card, biology/anatomy/illustrated diagram: `{\"k\": \"crop\", \"p\": <1-based PDF page>, \"b\": [x0,y0,x1,y1], \"d\": \"<short desc>\"}`.\n"
        "   `b` MUST be tight normalized coordinates `[x0, y0, x1, y1]` in 0..1000 space (left, top, right, bottom) covering the COMPLETE figure + its axis/labels without clipping or adjacent text.\n"
        "6. If a question spans from the previous page (continuation with NO new Q number), put only `\"cont\": true` with its fields inside `qs` (or skip if it has no question number).\n"
        "7. If an `ANSWER KEY` table for the main exercise is visible on these pages, return ALL key pairs in `ak` as `{\"<q_num>\": 0}` where `a/1→0, b/2→1, c/3→2, d/4→3`.\n"
        "8. Keep JSON COMPACT using ONLY these short keys!\n\n"
        "STRICT JSON OUTPUT:\n"
        '{"last_t": "<topic active at end of page>", '
        '"qs": [{"n": 1, "t": "<topic>", "q": "...", "o": ["...","...","...","..."], '
        '"si": [{"k": "crop", "p": 1, "b": [120,200,450,380], "d": "fig"}], '
        '"oi": null, "a": null}], '
        '"ak": {"1": 0, "2": 3}}'
    )


def _sanitize_batch(raw: dict[str, Any], fallback_topic: str) -> dict[str, Any]:
    last_t = str(raw.get("last_t") or fallback_topic).strip() or fallback_topic
    clean_qs: list[dict[str, Any]] = []
    for it in raw.get("qs") or []:
        if not isinstance(it, dict):
            continue
        if it.get("cont"):
            continue
        try:
            qn = int(it["n"])
        except (KeyError, TypeError, ValueError):
            continue
        if qn <= 0:
            continue
        tname = str(it.get("t") or last_t).strip()
        # Reject leaked running-header topics
        if tname.startswith("|") or re.match(r"^\|?\s*(?:Biology|Physics|Chemistry|Mathematics|Botany|Zoology)\s*\|", tname, re.IGNORECASE):
            tname = last_t
        opts_raw = it.get("o")
        opts = [str(x) if x is not None else "" for x in opts_raw[:4]] if isinstance(opts_raw, list) else []
        while len(opts) < 4:
            opts.append("")

        si: list[dict[str, Any]] = []
        for s_item in it.get("si") or []:
            if not isinstance(s_item, dict):
                continue
            bb = _norm_bbox(s_item.get("b"))
            if bb is None:
                continue
            try:
                pg = int(s_item.get("p") or 0)
            except (TypeError, ValueError):
                continue
            if pg <= 0:
                continue
            k = "svg" if str(s_item.get("k") or "").lower() == "svg" else "crop"
            si.append({"k": k, "p": pg, "b": bb, "d": str(s_item.get("d") or "figure").strip()[:100]})

        oi: list[dict[str, Any] | None] | None = None
        if isinstance(it.get("oi"), list) and any(isinstance(x, dict) for x in it["oi"]):
            oi = []
            for slot in it["oi"][:4]:
                if isinstance(slot, dict) and _norm_bbox(slot.get("b")) is not None:
                    try:
                        pg = int(slot.get("p") or 0)
                    except (TypeError, ValueError):
                        pg = 0
                    if pg > 0:
                        k = "svg" if str(slot.get("k") or "").lower() == "svg" else "crop"
                        oi.append({"k": k, "p": pg, "b": _norm_bbox(slot["b"]), "d": str(slot.get("d") or "option figure").strip()[:100]})
                        continue
                oi.append(None)
            while len(oi) < 4:
                oi.append(None)
            if not any(x is not None for x in oi):
                oi = None

        clean_qs.append(
            {
                "n": qn,
                "t": tname,
                "q": str(it.get("q") or "").strip(),
                "o": opts,
                "si": si,
                "oi": oi,
                "a": _norm_correct(it.get("a")),
            }
        )

    clean_ak: dict[int, int] = {}
    for k, v in (raw.get("ak") or {}).items():
        try:
            qn = int(k)
        except (TypeError, ValueError):
            continue
        ci = _norm_correct(v)
        if ci is not None:
            clean_ak[qn] = ci

    return {"last_t": last_t, "qs": clean_qs, "ak": clean_ak}


def extract_pdf_in_batches(
    pdf_path: Path,
    ocr_dir: Path | None,
    chapter_title: str,
    router: MultiProviderRouter,
    work_dir: Path,
    pages_per_batch: int = 3,
    render_dpi: int = 160,
    on_status: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[int, int], int]:
    """Extract all main-exercise questions in 3-page batches with checkpoint/resume.

    Returns: (ordered_questions, answer_key_map, pdf_question_pages_scanned).
    """
    batches_dir = work_dir / "batches"
    tmp_png_dir = work_dir / "_batch_pngs"
    batches_dir.mkdir(parents=True, exist_ok=True)
    tmp_png_dir.mkdir(parents=True, exist_ok=True)

    mineru_pages = _mineru_text_by_page(ocr_dir)
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    sol_start = _detect_solution_start(mineru_pages, total_pages)
    q_end_page = (sol_start - 1) if sol_start is not None else total_pages
    q_end_page = max(1, min(total_pages, q_end_page))

    def emit(msg: str) -> None:
        print(msg, flush=True)
        if on_status:
            try:
                on_status(msg)
            except Exception:
                pass

    all_pages = list(range(1, q_end_page + 1))
    bsz = max(1, int(pages_per_batch))
    chunks = [all_pages[i : i + bsz] for i in range(0, len(all_pages), bsz)]

    def run_chunk(p_nums: list[int], last_t: str, allow_split: bool = True) -> dict[str, Any]:
        ckpt = batches_dir / f"batch_{p_nums[0]:02d}_{p_nums[-1]:02d}.json"
        if ckpt.is_file():
            try:
                cached = json.loads(ckpt.read_text(encoding="utf-8"))
                emit(f"♻️ Resumed cached batch p.{p_nums[0]}–{p_nums[-1]}")
                return cached
            except Exception:
                pass

        pngs: list[Path] = []
        draft_parts: list[str] = []
        try:
            for p1 in p_nums:
                out_png = tmp_png_dir / f"p{p1:02d}.png"
                doc[p1 - 1].get_pixmap(dpi=render_dpi).save(str(out_png))
                pngs.append(out_png)
                if mineru_pages.get(p1):
                    draft_parts.append(f"--- PAGE {p1} ---\n{mineru_pages[p1]}")

            prompt = _build_batch_prompt(chapter_title, p_nums, total_pages, "\n\n".join(draft_parts), last_t)
            emit(f"🤖 AI v2 extracting pages {p_nums[0]}–{p_nums[-1]} of {q_end_page}...")
            try:
                raw = router.generate_json(
                    prompt,
                    pngs,
                    tier="fast",
                    label=f"extract_p{p_nums[0]}-{p_nums[-1]}",
                    max_tokens=8192,
                )
                parsed = _sanitize_batch(raw, last_t)
            except Exception as exc:
                if allow_split and len(p_nums) > 1:
                    emit(f"⚠️ Batch p.{p_nums[0]}–{p_nums[-1]} failed ({str(exc)[:80]}); splitting to 1-page retries...")
                    merged_qs: list[dict[str, Any]] = []
                    merged_ak: dict[int, int] = {}
                    cur_t = last_t
                    for single_p in p_nums:
                        sub = run_chunk([single_p], cur_t, allow_split=False)
                        cur_t = sub["last_t"]
                        merged_qs.extend(sub["qs"])
                        merged_ak.update({int(k): int(v) for k, v in (sub.get("ak") or {}).items()})
                    parsed = {"last_t": cur_t, "qs": merged_qs, "ak": merged_ak}
                else:
                    raise

            ckpt.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
            return parsed
        finally:
            for p in pngs:
                try:
                    p.unlink()
                except OSError:
                    pass

    q_by_num: dict[int, dict[str, Any]] = {}
    ak_map: dict[int, int] = {}
    cur_topic = chapter_title
    try:
        for ch in chunks:
            res = run_chunk(ch, cur_topic, allow_split=True)
            cur_topic = res["last_t"] or cur_topic
            for q in res.get("qs") or []:
                qn = int(q["n"])
                prev = q_by_num.get(qn)
                # Prefer the richer record if a question appeared twice across a page boundary
                if prev is None or (len(q["q"]) + sum(len(o) for o in q["o"]) + 50 * len(q["si"]) > len(prev["q"]) + sum(len(o) for o in prev["o"]) + 50 * len(prev["si"])):
                    q_by_num[qn] = q
            for k, v in (res.get("ak") or {}).items():
                ak_map[int(k)] = int(v)
    finally:
        doc.close()
        for leftover in tmp_png_dir.glob("*.png"):
            try:
                leftover.unlink()
            except OSError:
                pass
        try:
            tmp_png_dir.rmdir()
        except OSError:
            pass

    ordered = [q_by_num[k] for k in sorted(q_by_num)]
    return ordered, ak_map, q_end_page
