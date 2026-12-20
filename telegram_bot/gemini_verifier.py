"""Top-model Gemini Vision verifier (Flaws+Tail & Page-by-Page Deep Check).

Uses the user's configured top-tier model chain (default:
  Gemini 4 Hydrogen -> Gemini Helium -> Gemini 3.8 Flash
) with:
- Automatic model-ID resolution via `client.models.list()`
- 14s pacing between calls (stays under 5 RPM)
- Smart retry on 429 RPM / 503 transient errors (exponential backoff + retryDelay)
- Immediate rotation to the next top model on 429 RPD (daily limit)
- Strict JSON patch validation and safe merging into `<slug>.repairs.json`
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

import fitz  # PyMuPDF
from google import genai
from google.genai import types

from ai_repair import (
    _build_pdf_anchor_index,
    _clean_ai_options,
    _clean_ai_text,
    _merge_repairs_into_file,
    _normalize_correct_idx,
    _strip_json_fences,
)
from convert_to_quizzy import DEFAULT_RULES
from telegram_bot.constants import (
    DEFAULT_MODEL_PREFERENCES,
    SELECTABLE_MODELS,
    build_model_chain,
    norm_model_name as _norm_name,
)
from telegram_bot.quota_tracker import QuotaTracker

DAILY_QUOTA_HINTS = ("perday", "per day", "rpd", "daily quota", "requests per day", "generate_content_free_tier_requests")
RETRY_DELAY_RE = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE)
RETRY_IN_RE = re.compile(r"retry in\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


def _parse_model_preferences(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return list(DEFAULT_MODEL_PREFERENCES)
    return [p.strip() for p in raw.split(",") if p.strip()]


def resolve_gemini_models(client: genai.Client, preferences: list[str]) -> list[str]:
    """Match configured model IDs/display names against `client.models.list()`."""
    try:
        available = list(client.models.list())
    except Exception:
        return list(preferences)

    by_id: dict[str, str] = {}
    by_display: dict[str, str] = {}
    for m in available:
        raw_name = str(getattr(m, "name", "") or "")
        short_id = raw_name.split("/")[-1] if "/" in raw_name else raw_name
        display = str(getattr(m, "display_name", "") or "")
        if short_id:
            by_id[_norm_name(short_id)] = short_id
        if display:
            by_display[_norm_name(display)] = short_id

    resolved: list[str] = []
    for pref in preferences:
        key = _norm_name(pref)
        if key in by_id:
            chosen = by_id[key]
        elif key in by_display:
            chosen = by_display[key]
        else:
            # Fuzzy fallback: match normalized substring against id or display name
            chosen = pref
            for k, sid in list(by_id.items()) + list(by_display.items()):
                if key and (key in k or k in key):
                    chosen = sid
                    break
        if chosen not in resolved:
            resolved.append(chosen)
    return resolved or list(preferences)


def _extract_retry_seconds(err_text: str, attempt: int) -> float:
    m = RETRY_DELAY_RE.search(err_text) or RETRY_IN_RE.search(err_text)
    if m:
        return max(10.0, min(180.0, float(m.group(1)) + 2.0))
    return float(min(120, 20 * (2 ** attempt)))


def _is_daily_quota_error(err_text: str) -> bool:
    low = err_text.lower()
    return any(h in low for h in DAILY_QUOTA_HINTS)


def _is_rate_limit_or_transient(err_text: str) -> bool:
    low = err_text.lower()
    return any(
        tok in low
        for tok in ("429", "resource_exhausted", "quota", "rate limit", "503", "unavailable", "deadline", "timeout")
    )


def _sanitize_missing_diagrams(raw_items: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    if not isinstance(raw_items, list):
        return out
    for it in raw_items:
        if not isinstance(it, dict):
            continue
        try:
            qn = int(it["q_num"])
        except (KeyError, TypeError, ValueError):
            continue
        if qn in seen:
            continue
        try:
            page = int(it.get("page") or 0)
        except (TypeError, ValueError):
            page = 0
        desc = str(it.get("description") or "diagram").strip()[:120]
        seen.add(qn)
        out.append({"q_num": qn, "page": page, "description": desc})
    return out


def _detect_page_sections(ocr_dir: Path | None, total_pages: int) -> tuple[int | None, list[int], int | None]:
    """Return (last_q_page_0idx, ak_pages_0idx_sorted, solution_start_0idx)."""
    if ocr_dir is None or total_pages <= 0:
        return None, [], None
    cl_files = sorted(ocr_dir.glob("*_content_list.json"))
    if not cl_files:
        return None, [], None
    try:
        blocks = json.loads(cl_files[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, [], None

    anchors = _build_pdf_anchor_index(blocks, DEFAULT_RULES)
    q_pages = [
        int(it["page_idx"])
        for items in (anchors.get("q_anchors") or {}).values()
        for it in items
        if it.get("page_idx") is not None
    ]
    ak_pages = sorted(
        {
            int(it["page_idx"])
            for it in (anchors.get("ak_anchors") or [])
            if it.get("page_idx") is not None and 0 <= int(it["page_idx"]) < total_pages
        }
    )
    last_q_page = max(q_pages) if q_pages else None
    solution_start: int | None = None
    if ak_pages:
        last_ak = max(ak_pages)
        # If there are pages strictly after the Answer Key page, those are trailing solutions
        if last_ak + 1 < total_pages:
            solution_start = last_ak + 1
    else:
        # Fallback for Allen PDFs with no ANSWER KEY page: detect HINTS/SOLUTIONS header/margin
        for b in blocks:
            p_idx = b.get("page_idx")
            if p_idx is None:
                continue
            txt = str(b.get("text") or "")
            if re.search(r"\bhints\s*(?:&|and)\s*solutions?\b|06-hints", txt, re.IGNORECASE):
                pi = int(p_idx)
                if 0 < pi < total_pages:
                    solution_start = pi if solution_start is None else min(solution_start, pi)
    return last_q_page, ak_pages, solution_start


def _summarize_patch(clean: dict[str, Any]) -> list[str]:
    items: list[str] = []
    for qn in sorted((int(k) for k in (clean.get("patch_questions") or {}))):
        fields = clean["patch_questions"][str(qn)]
        tags = []
        if "optionImages" in fields and fields["optionImages"]:
            tags.append("optionImages")
        elif "stem_images" in fields and fields["stem_images"] == []:
            tags.append("rm-img")
        elif "question" in fields and "<table" in str(fields["question"]).lower():
            tags.append("table")
        if "explanation" in fields:
            tags.append("ex-table" if "<table" in str(fields["explanation"]).lower() else "ex")
        if "explanation_images" in fields:
            tags.append("ex-img" if fields["explanation_images"] else "rm-ex-img")
        items.append(f"Q.{qn} ({','.join(tags)})" if tags else f"Q.{qn}")
    for ins in (clean.get("insert_questions") or []):
        items.append(f"+Q.{ins['q_num']}")
    for dq in (clean.get("delete_questions") or []):
        items.append(f"-Q.{dq}")
    ak_keys = sorted(int(k) for k in (clean.get("answer_key_patches") or {}))
    if ak_keys:
        items.append("AK:" + ",".join(f"Q.{k}" for k in ak_keys))
    return items


class GeminiVerifier:
    """Orchestrates paced, quota-aware Gemini Vision verification passes."""

    def __init__(
        self,
        api_key: str,
        quota_tracker: QuotaTracker,
        model_preferences: list[str] | None = None,
        pace_seconds: float = 14.0,
        max_retries_per_model: int = 3,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self.client = genai.Client(api_key=api_key)
        self.quota = quota_tracker
        prefs = model_preferences or _parse_model_preferences(os.environ.get("GEMINI_MODELS"))
        self.models = resolve_gemini_models(self.client, prefs)
        for m in self.models:
            self.quota.register_model(m)
        self.pace_seconds = max(0.0, float(pace_seconds))
        self.max_retries_per_model = max(1, int(max_retries_per_model))
        self.on_status = on_status
        self._last_call_ts = 0.0

    def _emit(self, msg: str) -> None:
        print(msg, flush=True)
        if self.on_status:
            try:
                self.on_status(msg)
            except Exception:
                pass

    def _pace(self) -> None:
        if self._last_call_ts > 0 and self.pace_seconds > 0:
            elapsed = time.time() - self._last_call_ts
            if elapsed < self.pace_seconds:
                time.sleep(self.pace_seconds - elapsed)

    def generate_json(self, prompt: str, image_paths: list[Path], label: str) -> dict[str, Any]:
        """Call Gemini Vision with RPM pacing, retries, and daily-limit rotation."""
        parts: list[Any] = [prompt]
        for p in image_paths:
            if p.is_file():
                parts.append(types.Part.from_bytes(data=p.read_bytes(), mime_type="image/png"))

        last_err: Exception | None = None
        for model_id in self.models:
            if not self.quota.is_available(model_id):
                continue

            for attempt in range(self.max_retries_per_model):
                self._pace()
                try:
                    resp = self.client.models.generate_content(
                        model=model_id,
                        contents=parts,
                        config=types.GenerateContentConfig(
                            temperature=0.1,
                            response_mime_type="application/json",
                        ),
                    )
                    self._last_call_ts = time.time()
                    um = getattr(resp, "usage_metadata", None)
                    in_tok = int(getattr(um, "prompt_token_count", 0) or 0) if um else 0
                    out_tok = int(getattr(um, "candidates_token_count", 0) or 0) if um else 0
                    tot_tok = int(getattr(um, "total_token_count", 0) or (in_tok + out_tok)) if um else (in_tok + out_tok)
                    self.quota.record_call(model_id, in_tok, out_tok, tot_tok)
                    return json.loads(_strip_json_fences(resp.text or "{}"))
                except Exception as exc:
                    self._last_call_ts = time.time()
                    last_err = exc
                    err_txt = str(exc)
                    if _is_daily_quota_error(err_txt):
                        self.quota.mark_exhausted(model_id)
                        self._emit(f"⚠️ {model_id} hit daily limit (RPD) during {label}; rotating to next top model...")
                        break
                    if _is_rate_limit_or_transient(err_txt) and attempt + 1 < self.max_retries_per_model:
                        wait_s = _extract_retry_seconds(err_txt, attempt)
                        self._emit(f"⏳ {model_id} rate-limited on {label}; retrying in {int(wait_s)}s (attempt {attempt + 1}/{self.max_retries_per_model})...")
                        time.sleep(wait_s)
                        continue
                    self._emit(f"⚠️ {model_id} failed on {label}: {err_txt[:160]}")
                    break

        snap = self.quota.snapshot()
        if snap["all_exhausted"]:
            raise RuntimeError(
                f"All configured top Gemini models hit daily quota (RPD). Resets in {snap['reset_in']}."
            )
        raise RuntimeError(f"Gemini verification failed for {label}: {last_err}")

    def _sanitize_patch(
        self,
        raw_patch: dict[str, Any],
        default_topic: str,
        allowed_qnums: set[int] | None = None,
        protected_full_crop_qnums: set[int] | None = None,
    ) -> dict[str, Any]:
        full_crop_set = set(protected_full_crop_qnums or ())
        clean_patch_qs: dict[str, Any] = {}
        for k, v in (raw_patch.get("patch_questions") or {}).items():
            try:
                qn = int(k)
            except (TypeError, ValueError):
                continue
            if allowed_qnums is not None and qn not in allowed_qnums:
                continue
            if not isinstance(v, dict):
                continue
            is_fc = qn in full_crop_set and v.get("type", "image_mcq") == "image_mcq"
            entry: dict[str, Any] = {}
            if not is_fc and "question" in v and str(v["question"]).strip():
                entry["question"] = _clean_ai_text(v["question"])
            if not is_fc and "options" in v:
                opts = _clean_ai_options(v["options"])
                if opts is not None:
                    entry["options"] = opts
                    # Clear optionImages only if replacement is text options and no optionImages provided
                    if "optionImages" not in v:
                        entry["optionImages"] = None
            if not is_fc and "stem_images" in v and isinstance(v["stem_images"], list):
                entry["stem_images"] = [str(x).strip() for x in v["stem_images"] if str(x).strip()]
            if not is_fc and "optionImages" in v:
                opt_im = v["optionImages"]
                if opt_im is None:
                    entry["optionImages"] = None
                elif isinstance(opt_im, list) and len(opt_im) == 4 and any(x and str(x).strip() for x in opt_im):
                    entry["optionImages"] = [str(x).strip() if (x and str(x).strip()) else None for x in opt_im]
                    if "options" not in entry:
                        entry["options"] = ["", "", "", ""]
            if "topic" in v and str(v["topic"]).strip():
                entry["topic"] = str(v["topic"]).strip()
            if "exam_name" in v:
                entry["exam_name"] = v["exam_name"] or None
            if "correct" in v:
                ci = _normalize_correct_idx(v["correct"])
                if ci is not None:
                    entry["correct"] = ci
            if "explanation" in v and v["explanation"] is not None:
                entry["explanation"] = _clean_ai_text(v["explanation"])
            if "explanation_images" in v and isinstance(v["explanation_images"], list):
                entry["explanation_images"] = [str(x).strip() for x in v["explanation_images"] if str(x).strip()]
            if v.get("use_full_crop") is True:
                entry["_use_full_crop"] = True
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
                ci = _normalize_correct_idx(ins["correct"])
                if ci is not None:
                    ins_obj["correct"] = ci
            clean_inserts.append(ins_obj)

        # Safety guard: NEVER allow a question that is being patched or inserted to also be deleted,
        # and restrict deletes to `allowed_qnums` when scoped to a batch.
        protected_from_del = {int(k) for k in clean_patch_qs if k.isdigit()} | {
            int(ins["q_num"]) for ins in clean_inserts
        }
        clean_deletes: list[int] = []
        for d in (raw_patch.get("delete_questions") or []):
            try:
                qn = int(d)
            except (TypeError, ValueError):
                continue
            if allowed_qnums is not None and qn not in allowed_qnums:
                continue
            if qn in protected_from_del:
                continue
            if qn not in clean_deletes:
                clean_deletes.append(qn)

        clean_ak: dict[str, int] = {}
        for k, v in (raw_patch.get("answer_key_patches") or {}).items():
            try:
                qn = int(k)
            except (TypeError, ValueError):
                continue
            ci = _normalize_correct_idx(v)
            if ci is not None:
                clean_ak[str(qn)] = ci

        full_crop_qnums: list[int] = []
        for k, v in list(clean_patch_qs.items()):
            if v.pop("_use_full_crop", False):
                full_crop_qnums.append(int(k))
                if not v:
                    clean_patch_qs.pop(k, None)

        return {
            "patch_questions": clean_patch_qs,
            "insert_questions": clean_inserts,
            "delete_questions": sorted(clean_deletes),
            "answer_key_patches": clean_ak,
            "full_crop_qnums": sorted(set(full_crop_qnums)),
        }

    def run_flaw_and_tail_pass(
        self,
        pdf_path: Path,
        quizzy_json: dict[str, Any],
        audit_report: dict[str, Any],
        audit_dir: Path,
        repairs_path: Path,
        tmp_dir: Path,
        ocr_dir: Path | None = None,
    ) -> tuple[int, list[dict[str, Any]], list[str], set[int]]:
        """Step 2: Fix _audit/ flaws + verify topics + verify last question page & ANSWER KEY page."""
        tmp_dir.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(pdf_path)
        tail_imgs: list[Path] = []
        try:
            total_pages = len(doc)
            last_q_page, ak_pages, _sol_start = _detect_page_sections(ocr_dir, total_pages)
            target_pages: list[int] = []
            if last_q_page is not None and 0 <= last_q_page < total_pages:
                target_pages.append(last_q_page)
            for ap in ak_pages[:2]:
                if ap not in target_pages:
                    target_pages.append(ap)
            if not target_pages:
                target_pages = list(range(max(0, total_pages - 2), total_pages))
            for p_idx in sorted(set(target_pages))[:3]:
                out_p = tmp_dir / f"tail_p{p_idx + 1:02d}.png"
                doc[p_idx].get_pixmap(dpi=150).save(str(out_p))
                tail_imgs.append(out_p)
        finally:
            doc.close()

        sheet_imgs = [Path(p) for p in (audit_report.get("audit_sheets") or []) if Path(p).is_file()]
        all_imgs = sheet_imgs + [p for p in tail_imgs if p not in sheet_imgs]

        all_qs = [q for ex in quizzy_json.get("chapters", []) for t in ex.get("topics", []) for q in t.get("questions", [])]
        all_qs.sort(key=lambda x: int(x.get("originalNumber") or 0))
        existing_full_crops = {int(q["originalNumber"]) for q in all_qs if q.get("type") == "image_mcq"}
        known_topics = audit_report.get("known_topics") or []
        last_two_snippet = [
            {
                "q_num": q["originalNumber"],
                "topic": q["topic"],
                "is_full_crop": q.get("type") == "image_mcq",
                "question": q["question"],
                "options": q["options"],
                "correct": q["correct"],
                "has_stem_image": bool(q.get("image_url") or q.get("images")),
                "stem_images": ([q["image_url"]] if q.get("image_url") else []) + list(q.get("images") or []),
                "has_option_images": bool(q.get("optionImages")),
                "option_images": list(q.get("optionImages") or []),
            }
            for q in all_qs[-2:]
        ]

        prompt = (
            f"You are auditing chapter '{quizzy_json.get('name')}' ({len(all_qs)} questions).\n"
            f"Attached images: {len(sheet_imgs)} audit sheet(s) of flagged flaws + the last {len(tail_imgs)} PDF page(s) showing the final questions and ANSWER KEY.\n\n"
            f"Known topics: {json.dumps(known_topics, ensure_ascii=False)}\n"
            f"Flagged issues: {json.dumps(audit_report.get('issues') or [], ensure_ascii=False)[:12000]}\n"
            f"Last 2 questions JSON: {json.dumps(last_two_snippet, ensure_ascii=False)}\n\n"
            "Tasks:\n"
            "1. Repair every flagged issue accurately from the attached images (missing questions, bad/scrambled options, malformed tables, leaked headers/watermarks, missing answer keys).\n"
            "2. Check the last question(s): ensure the final question is clean and complete, and if any extra `Exam Archive` question leaked above `ANSWER KEY`, add its q_num to `delete_questions`.\n"
            "   IMPORTANT: NEVER put a valid or missing question number from the main exercise into `delete_questions`! To repair a missing or broken question, put it in `patch_questions` or `insert_questions` — NEVER delete it.\n"
            "3. Ensure multi-line statements ((i)-(iv), I-V, A-D) use `<br>` so every statement is on its own line.\n"
            "4. Where the book prints a table or columnar options, format it as a clean HTML `<table><thead><tr>...</tr></thead><tbody><tr>...</tr></tbody></table>` inside `question` and set `options` to `[\"A\",\"B\",\"C\",\"D\"]`.\n"
            "5. If ANY visible question has an important figure/diagram/graph in the image AND its JSON has `has_stem_image: false` (or missing option images), report it in `missing_diagrams` with its exact 1-based PDF `page`, `q_num`, and short `description`.\n"
            "6. Option images stuck in stem (incl. mixed text + image options): if a question has option graphs/diagrams inside `stem_images` (and `option_images` is empty), patch it with `\"stem_images\": []` and `\"optionImages\"` of length 4 in exact printed `(a)-(d)`/`(1)-(4)` order (use `null` for text-only options like `(4) 1 & 3 both`), keeping any printed option text inside `\"options\"` (or `[\"\",\"\",\"\",\"\"]` if pure images). QUIZZY renders BOTH text and image together inside each option.\n"
            "7. Noise/wrong images: if a non-diagram graphic (`PROGRESS CHECK`, `Check your score`, page border, logo, or unrelated neighbor diagram) is attached to a text-only question, patch it with `\"stem_images\": []`. Do NOT drop real question/option graphs.\n"
            "8. Full-crop cards (`is_full_crop: true`): DO NOT rewrite `question`, `options`, or `stem_images` — they already contain the full question + options inside the image card. Only check `correct`, `topic`, and `explanation`.\n"
            "9. Return STRICT JSON ONLY:\n"
            '   {"patch_questions": {"<q_num>": {"question": "...", "options": ["...","...","...","..."], "topic": "...", "correct": 0, "stem_images": [], "optionImages": ["..."]}}, '
            '"insert_questions": [{"q_num": 7, "topic": "...", "exam_name": null, "question": "...", "options": ["...","...","...","..."]}], '
            '"delete_questions": [], "answer_key_patches": {"<q_num>": 0}, '
            '"missing_diagrams": [{"q_num": 68, "page": 6, "description": "nephron diagram"}]}\n'
            "Omit questions that need no change."
        )

        self._emit("🔍 Step 2/3: Running Gemini Flaws + Tail Boundary pass...")
        raw = self.generate_json(prompt, all_imgs, label="flaws+tail")
        default_topic = known_topics[-1] if known_topics else (quizzy_json.get("name") or "General")
        clean = self._sanitize_patch(
            raw,
            default_topic=default_topic,
            protected_full_crop_qnums=existing_full_crops,
        )
        count = (
            len(clean["patch_questions"])
            + len(clean["insert_questions"])
            + len(clean["delete_questions"])
            + len(clean["answer_key_patches"])
        )
        if count > 0:
            _merge_repairs_into_file(repairs_path, clean)
        missing_diags = _sanitize_missing_diagrams(raw.get("missing_diagrams"))
        return count, missing_diags, _summarize_patch(clean), set(clean.get("full_crop_qnums") or [])

    def run_deep_page_verification(
        self,
        pdf_path: Path,
        ocr_dir: Path,
        quizzy_json: dict[str, Any],
        repairs_path: Path,
        tmp_dir: Path,
        pages_per_batch: int = 4,
        solution_pages_per_batch: int = 6,
    ) -> tuple[int, list[dict[str, Any]], list[str], set[int]]:
        """Step 3: Word-for-word check of Questions (4 pages/batch) + Solutions (6 pages/batch if present)."""
        pages_dir = tmp_dir / "full_pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(pdf_path)
        rendered: list[Path] = []
        try:
            total_pages = len(doc)
            for i in range(total_pages):
                out_p = pages_dir / f"p{i + 1:02d}.png"
                doc[i].get_pixmap(dpi=150).save(str(out_p))
                rendered.append(out_p)
        finally:
            doc.close()

        last_q_page, ak_pages, solution_start = _detect_page_sections(ocr_dir, len(rendered))
        q_section_end = (max(ak_pages) + 1) if ak_pages else len(rendered)
        if solution_start is not None:
            q_section_end = min(q_section_end, solution_start)
        q_section_end = max(1, min(len(rendered), q_section_end))
        has_solutions = solution_start is not None and solution_start < len(rendered)

        # Map each q_num -> page_idx (0-based) using MinerU content_list anchors
        q_to_page: dict[int, int] = {}
        cl_files = sorted(ocr_dir.glob("*_content_list.json"))
        if cl_files:
            blocks = json.loads(cl_files[0].read_text(encoding="utf-8"))
            anchors = _build_pdf_anchor_index(blocks, DEFAULT_RULES)
            for qn, items in anchors["q_anchors"].items():
                if items:
                    q_to_page[int(qn)] = int(items[0]["page_idx"])

        all_qs = [q for ex in quizzy_json.get("chapters", []) for t in ex.get("topics", []) for q in t.get("questions", [])]
        all_qs.sort(key=lambda x: int(x.get("originalNumber") or 0))
        existing_full_crops = {int(q["originalNumber"]) for q in all_qs if q.get("type") == "image_mcq"}
        known_topics: list[str] = []
        for q in all_qs:
            if q.get("topic") and q["topic"] not in known_topics:
                known_topics.append(q["topic"])
        default_topic = known_topics[-1] if known_topics else (quizzy_json.get("name") or "General")

        total_changes = 0
        all_missing_diags: dict[int, dict[str, Any]] = {}
        change_log: list[str] = []
        full_crop_requested: set[int] = set()

        # --- Pass 3A: Question pages (4 pages/batch up through ANSWER KEY) ---
        q_pages = rendered[:q_section_end]
        batch_sz = max(2, int(pages_per_batch))
        total_q_batches = (len(q_pages) + batch_sz - 1) // batch_sz

        for b_idx, start_p in enumerate(range(0, len(q_pages), batch_sz), start=1):
            end_p = min(len(q_pages), start_p + batch_sz)
            batch_imgs = list(q_pages[start_p:end_p])
            include_ak = end_p == len(q_pages)
            batch_qs = [
                {
                    "q_num": q["originalNumber"],
                    "topic": q["topic"],
                    "is_full_crop": q.get("type") == "image_mcq",
                    "question": q["question"],
                    "options": q["options"],
                    "correct": q["correct"],
                    "has_stem_image": bool(q.get("image_url") or q.get("images")),
                    "stem_images": ([q["image_url"]] if q.get("image_url") else []) + list(q.get("images") or []),
                    "has_option_images": bool(q.get("optionImages")),
                    "option_images": list(q.get("optionImages") or []),
                }
                for q in all_qs
                if (start_p <= q_to_page.get(int(q["originalNumber"]), start_p) < end_p)
                or (int(q["originalNumber"]) not in q_to_page and b_idx == total_q_batches)
            ]
            if not batch_qs and not include_ak:
                continue

            qnums_in_batch = {int(q["q_num"]) for q in batch_qs}
            prompt = (
                f"DEEP QUESTION-BY-QUESTION VERIFICATION — Chapter '{quizzy_json.get('name')}', "
                f"PDF pages {start_p + 1}–{end_p} of {len(rendered)}.\n"
                f"Known topics (preserve exact numbering & names; no extra or missing topics): {json.dumps(known_topics, ensure_ascii=False)}\n\n"
                "Compare EVERY question below WORD-FOR-WORD against the attached PDF page PNG(s):\n"
                f"{json.dumps(batch_qs, ensure_ascii=False)}\n\n"
                "Check all 10 rules:\n"
                "1. OCR typos, missing words/variables/symbols, broken LaTeX `$...$`, or missing blanks `______`.\n"
                "2. Clean statement formatting: every `(i)`, `(ii)`, `I.`, `II.`, `A.`, `B.`, Assertion/Reason line separated cleanly with `<br>`.\n"
                "3. HTML `<table>` formatting wherever the book has a table OR columnar options (move the `(a)-(d)` / `(1)-(4)` table into `question` with `<thead>`/`<tbody>` and set `options` to `[\"A\",\"B\",\"C\",\"D\"]`).\n"
                "4. Every option matches the PDF in the exact printed order without leaked headers (`Biology |`, `mtG`, `Team Kohinoor`, `(Page ...)`) or reverse-page bleed.\n"
                "5. " + ("Verify `correct` (0..3) for EVERY question in the chapter against the printed `ANSWER KEY` on the attached page!" if include_ak else "Do not alter `correct` unless clearly wrong from the visible page.") + "\n"
                "6. No extra text in questions or options; everything matches the PDF.\n"
                "7. Number of topics matches the PDF (no extra or missing topic).\n"
                "8. Missing diagrams: if ANY question on these PDF pages has a figure/diagram/graph/flow-chart that is NOT present (`has_stem_image: false` and `has_option_images: false`), list it in `missing_diagrams` with its exact 1-based PDF `page` (between " + f"{start_p + 1} and {end_p}" + "), `q_num`, and short `description`.\n"
                "9. Option images stuck in stem (incl. mixed text + image options): if a question has option graphs/diagrams inside `stem_images` (and `option_images` is empty), patch it with `\"stem_images\": []` and `\"optionImages\"` of length 4 in exact printed `(a)-(d)`/`(1)-(4)` order (use `null` for text-only options like `(4) 1 & 3 both`), keeping any printed option text inside `\"options\"` (or `[\"\",\"\",\"\",\"\"]` if pure images). QUIZZY renders BOTH text and image together inside each option.\n"
                "10. Noise/wrong images: if a non-diagram graphic (`PROGRESS CHECK`, `Check your score`, logo, border, or unrelated neighbor diagram) is attached to a text-only question, patch it with `\"stem_images\": []`. Do NOT drop real question/option graphs.\n"
                "11. Full-crop cards (`is_full_crop: true`): DO NOT rewrite `question` or `options` — only check `correct`, `topic`, and `explanation`. If a non-full-crop question has a table containing images or >1 tricky diagram/graph that should be a single full cropped card, set `\"use_full_crop\": true` inside `patch_questions[q_num]`.\n"
                "12. NEVER put a valid or missing question number from the main exercise into `delete_questions`! Only delete genuine duplicate ghosts or leaked out-of-section questions.\n\n"
                "Return STRICT JSON ONLY containing ONLY questions that need fixes:\n"
                '{"patch_questions": {"<q_num>": {"question": "...", "options": ["...","...","...","..."], "topic": "...", "correct": 0}}, '
                '"insert_questions": [], "delete_questions": [], "answer_key_patches": {"<q_num>": 0}, '
                '"missing_diagrams": [{"q_num": 68, "page": 6, "description": "nephron diagram"}]}'
            )
            self._emit(f"🔎 Step 3A/3: Deep checking Q pages {start_p + 1}–{end_p} (batch {b_idx}/{total_q_batches}, {len(batch_qs)} Qs)...")
            raw = self.generate_json(prompt, batch_imgs, label=f"deep_q_p{start_p + 1}-{end_p}")
            clean = self._sanitize_patch(
                raw,
                default_topic=default_topic,
                allowed_qnums=None if include_ak else qnums_in_batch,
                protected_full_crop_qnums=existing_full_crops,
            )
            cnt = (
                len(clean["patch_questions"])
                + len(clean["insert_questions"])
                + len(clean["delete_questions"])
                + len(clean["answer_key_patches"])
            )
            if cnt > 0:
                _merge_repairs_into_file(repairs_path, clean)
                total_changes += cnt
                change_log.extend(_summarize_patch(clean))
            full_crop_requested.update(clean.get("full_crop_qnums") or [])
            for md in _sanitize_missing_diagrams(raw.get("missing_diagrams")):
                all_missing_diags[int(md["q_num"])] = md
            for used_png in batch_imgs:
                try:
                    used_png.unlink()
                except OSError:
                    pass

        # --- Pass 3B: Trailing Solution / Explanation pages (6 pages/batch, only if present) ---
        if has_solutions and solution_start is not None:
            sol_pages = rendered[solution_start:]
            sol_sz = max(2, int(solution_pages_per_batch))
            total_sol_batches = (len(sol_pages) + sol_sz - 1) // sol_sz
            all_ex_qs = [
                {
                    "q_num": q["originalNumber"],
                    "explanation": q.get("explanation") or "",
                    "explanation_images": ([q["explanation_image"]] if q.get("explanation_image") else [])
                    + list(q.get("explanation_images") or []),
                }
                for q in all_qs
                if q.get("explanation") or q.get("explanation_image") or q.get("explanation_images")
            ]
            for sb_idx, s_off in enumerate(range(0, len(sol_pages), sol_sz), start=1):
                e_off = min(len(sol_pages), s_off + sol_sz)
                batch_imgs = list(sol_pages[s_off:e_off])
                abs_start = solution_start + s_off + 1
                abs_end = solution_start + e_off
                sol_prompt = (
                    f"DEEP SOLUTION/EXPLANATION VERIFICATION — Chapter '{quizzy_json.get('name')}', "
                    f"Solution PDF pages {abs_start}–{abs_end} of {len(rendered)}.\n\n"
                    "Current extracted explanations JSON (only check explanations visible on these attached solution pages):\n"
                    f"{json.dumps(all_ex_qs, ensure_ascii=False)[:18000]}\n\n"
                    "Check every visible solution on these pages:\n"
                    "1. Fix OCR typos, missing words/steps, broken LaTeX `$...$`, and use `<br>` between steps.\n"
                    "2. Format any table inside a solution as clean semantic HTML `<table><thead><tr>...</tr></thead><tbody><tr>...</tr></tbody></table>`.\n"
                    "3. Verify `explanation_images` placement: remove unrelated/watermark images (`\"explanation_images\": []`) and fix wrong question assignments if swapped.\n"
                    "4. If a solution on these pages has an important diagram NOT present in `explanation_images`, report it in `missing_diagrams` with its exact 1-based PDF `page` (between " + f"{abs_start} and {abs_end}" + "), `q_num`, and `description`.\n"
                    "5. If a solution is shifted onto the wrong `q_num` or missing/truncated, patch `patch_questions[q_num].explanation` cleanly.\n\n"
                    "Return STRICT JSON ONLY containing ONLY questions whose explanation needs changes:\n"
                    '{"patch_questions": {"<q_num>": {"explanation": "...", "explanation_images": ["images/..."]}}, '
                    '"missing_diagrams": [{"q_num": 12, "page": 14, "description": "solution FBD diagram"}]}'
                )
                self._emit(f"🧾 Step 3B/3: Deep checking solution pages {abs_start}–{abs_end} (batch {sb_idx}/{total_sol_batches})...")
                raw_sol = self.generate_json(sol_prompt, batch_imgs, label=f"deep_sol_p{abs_start}-{abs_end}")
                clean_sol = self._sanitize_patch(
                    raw_sol,
                    default_topic=default_topic,
                    protected_full_crop_qnums=existing_full_crops,
                )
                s_cnt = len(clean_sol["patch_questions"])
                if s_cnt > 0:
                    _merge_repairs_into_file(repairs_path, clean_sol)
                    total_changes += s_cnt
                    change_log.extend(_summarize_patch(clean_sol))
                for md in _sanitize_missing_diagrams(raw_sol.get("missing_diagrams")):
                    all_missing_diags[int(md["q_num"])] = md
                for used_png in batch_imgs:
                    try:
                        used_png.unlink()
                    except OSError:
                        pass

        return total_changes, [all_missing_diags[k] for k in sorted(all_missing_diags)], change_log, full_crop_requested

    def run_final_ai_verification(
        self,
        pdf_path: Path,
        ocr_dir: Path | None,
        quizzy_json: dict[str, Any],
        tmp_dir: Path,
        max_pages: int = 12,
    ) -> dict[str, Any]:
        """Ask Gemini Vision to verify PDF vs HTML totals (questions, topics, diagrams)."""
        stats = compute_html_stats(quizzy_json)
        verify_dir = tmp_dir / "final_verify"
        verify_dir.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(pdf_path)
        rendered: list[Path] = []
        try:
            total_pages = len(doc)
            _last_q, ak_pages, sol_start = _detect_page_sections(ocr_dir, total_pages)
            q_end = (max(ak_pages) + 1) if ak_pages else total_pages
            if sol_start is not None:
                q_end = min(q_end, sol_start)
            q_end = max(1, min(total_pages, q_end))
            page_indices = list(range(q_end))
            if len(page_indices) > max_pages:
                # Always keep first page, last 2 pages (tail + ANSWER KEY), and evenly sample the middle
                keep = {0, q_end - 1, max(0, q_end - 2)}
                step = max(1, (q_end - 1) // max(1, max_pages - len(keep)))
                for idx in range(0, q_end, step):
                    keep.add(idx)
                    if len(keep) >= max_pages:
                        break
                page_indices = sorted(keep)[:max_pages]

            for pi in page_indices:
                out_p = verify_dir / f"v_p{pi + 1:02d}.png"
                doc[pi].get_pixmap(dpi=95).save(str(out_p))
                rendered.append(out_p)
        finally:
            doc.close()

        prompt = (
            f"FINAL PDF vs HTML RECONCILIATION CHECK — Chapter '{quizzy_json.get('name')}'.\n"
            f"Attached are {len(rendered)} PDF page(s) of the question section"
            + (" (including the ANSWER KEY page)." if ak_pages else ".")
            + "\n\n"
            f"HTML extracted summary:\n"
            f"- html_total_questions: {stats['html_total_questions']}\n"
            f"- html_total_topics: {stats['html_total_topics']}\n"
            f"- html_topics: {json.dumps(stats['html_topics'], ensure_ascii=False)}\n"
            f"- html_missing_sequence_gaps: {stats['missing_q_nums']}\n"
            f"- html_total_diagrams (question/option diagram images): {stats['total_diagrams']}\n"
            f"- html_diagram_questions (questions containing >=1 diagram): {stats['diagram_questions']}\n\n"
            "Carefully inspect the attached PDF pages (and ANSWER KEY count if visible) and count:\n"
            "1. `pdf_total_questions`: exact total number of questions in the main exercise (e.g., MCQs Corner / Exercise-I).\n"
            "2. `pdf_total_topics`: exact total number of printed topic/section headings inside the main exercise.\n"
            "3. `pdf_total_diagrams`: total count of printed diagram/figure/graph/structure questions in the main exercise (count 1 per question that has a figure/diagram, OR total diagram images if option diagrams — explain briefly in `notes`).\n"
            "4. `missing_topics`: list any topic heading printed in the PDF that is missing from `html_topics`.\n"
            "5. `extra_topics`: list any topic in `html_topics` that is NOT a real topic heading in the PDF.\n"
            "6. `missing_q_nums`: list any question number printed in the PDF that appears missing from HTML.\n"
            "7. `notes`: concise 1-line verdict.\n\n"
            "Return STRICT JSON ONLY:\n"
            '{"pdf_total_questions": 110, "pdf_total_topics": 10, "pdf_total_diagrams": 2, '
            '"missing_topics": [], "extra_topics": [], "missing_q_nums": [], "notes": "..."}'
        )

        try:
            self._emit("🧮 Running final AI check (PDF vs HTML questions, topics & diagrams)...")
            raw = self.generate_json(prompt, rendered, label="final_reconcile")
        finally:
            for p in rendered:
                try:
                    p.unlink()
                except OSError:
                    pass
            try:
                verify_dir.rmdir()
            except OSError:
                pass

        return build_verification_result(stats, ai_raw=raw)


def compute_html_stats(quizzy_json: dict[str, Any]) -> dict[str, Any]:
    """Compute exact question, topic, sequence-gap, and diagram counts from QUIZZY JSON."""
    topics: list[str] = []
    all_qnums: list[int] = []
    diagram_questions = 0
    total_diagram_imgs = 0
    full_crop_questions = 0
    exp_diagram_imgs = 0

    for ex in quizzy_json.get("chapters") or []:
        for t in ex.get("topics") or []:
            tname = str(t.get("topic") or "").strip()
            if tname and tname not in topics:
                topics.append(tname)
            for q in t.get("questions") or []:
                qn = int(q.get("originalNumber") or 0)
                if qn > 0:
                    all_qnums.append(qn)
                stem_imgs = ([q["image_url"]] if q.get("image_url") else []) + list(q.get("images") or [])
                opt_imgs = [im for im in (q.get("optionImages") or []) if im]
                exp_imgs = ([q["explanation_image"]] if q.get("explanation_image") else []) + list(q.get("explanation_images") or [])
                q_img_count = len(stem_imgs) + len(opt_imgs)
                if q_img_count > 0:
                    diagram_questions += 1
                    total_diagram_imgs += q_img_count
                if q.get("type") == "image_mcq":
                    full_crop_questions += 1
                exp_diagram_imgs += len(exp_imgs)

    missing_q_nums: list[int] = []
    if all_qnums:
        present = set(all_qnums)
        start = 1 if min(all_qnums) <= 10 else min(all_qnums)
        missing_q_nums = [n for n in range(start, max(all_qnums) + 1) if n not in present]

    return {
        "html_total_questions": len(all_qnums),
        "html_total_topics": len(topics),
        "html_topics": topics,
        "missing_q_nums": missing_q_nums,
        "diagram_questions": diagram_questions,
        "total_diagrams": total_diagram_imgs,
        "full_crop_questions": full_crop_questions,
        "explanation_diagrams": exp_diagram_imgs,
    }


def _safe_int(val: Any) -> int | None:
    try:
        if val is None or isinstance(val, bool):
            return None
        return int(val)
    except (TypeError, ValueError):
        return None


def build_verification_result(
    stats: dict[str, Any],
    ai_raw: dict[str, Any] | None = None,
    fallback_note: str = "",
) -> dict[str, Any]:
    """Combine deterministic HTML stats with optional AI PDF-count verification."""
    pdf_q = _safe_int((ai_raw or {}).get("pdf_total_questions")) if ai_raw else None
    pdf_t = _safe_int((ai_raw or {}).get("pdf_total_topics")) if ai_raw else None
    pdf_d = _safe_int((ai_raw or {}).get("pdf_total_diagrams")) if ai_raw else None

    html_q = stats["html_total_questions"]
    html_t = stats["html_total_topics"]
    html_d_q = stats["diagram_questions"]
    html_d_img = stats["total_diagrams"]

    ai_missing_q = []
    if ai_raw and isinstance(ai_raw.get("missing_q_nums"), list):
        for x in ai_raw["missing_q_nums"]:
            xi = _safe_int(x)
            if xi is not None:
                ai_missing_q.append(xi)
    merged_missing_q = sorted(set(stats["missing_q_nums"]) | set(ai_missing_q))

    missing_topics = [str(x).strip() for x in ((ai_raw or {}).get("missing_topics") or []) if str(x).strip()]
    extra_topics = [str(x).strip() for x in ((ai_raw or {}).get("extra_topics") or []) if str(x).strip()]

    questions_match: bool | None = (pdf_q == html_q) if pdf_q is not None else (len(merged_missing_q) == 0)
    topics_match: bool | None = (pdf_t == html_t) if pdf_t is not None else None
    notes = str((ai_raw or {}).get("notes") or fallback_note or "").strip()

    return {
        "source": "ai" if ai_raw is not None else "deterministic",
        "pdf_total_questions": pdf_q,
        "html_total_questions": html_q,
        "questions_match": questions_match,
        "pdf_total_topics": pdf_t,
        "html_total_topics": html_t,
        "topics_match": topics_match,
        "pdf_total_diagrams": pdf_d,
        "html_total_diagrams": html_d_img,
        "diagram_questions": html_d_q,
        "full_crop_questions": stats["full_crop_questions"],
        "explanation_diagrams": stats["explanation_diagrams"],
        "missing_q_nums": merged_missing_q,
        "missing_topics": missing_topics,
        "extra_topics": extra_topics,
        "notes": notes,
    }
