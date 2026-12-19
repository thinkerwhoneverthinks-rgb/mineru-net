"""Selective full-question cropper adapter using bundled Allen croppers.

Triggers ONLY when a question + its options has >1 real image, contains a <table>
with an <img> inside it, or is explicitly flagged with `use_full_crop: true`.
Plain renderable HTML tables (no <img>) do NOT count as images.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from ai_repair import _merge_repairs_into_file


ROOT_DIR = Path(__file__).resolve().parent.parent
CROPPERS_DIR = ROOT_DIR / "croppers"
CROPPER_SCRIPTS = {
    "old_allen": CROPPERS_DIR / "allen_old.py",
    "new_allen": CROPPERS_DIR / "allen_new.py",
}
SELECTABLE_CROPPERS: list[tuple[str, str]] = [
    ("none", "Off (MinerU + Gemini only)"),
    ("old_allen", "Old Allen Cropper"),
    ("new_allen", "New Allen Cropper"),
]
TABLE_WITH_IMG_RE = re.compile(r"<table\b[^>]*>.*?<img\b.*?</table>", re.IGNORECASE | re.DOTALL)
Q_WEBP_RE = re.compile(r"^q(\d+)\.webp$", re.IGNORECASE)


def parse_cropper_from_text(text: str | None) -> str | None:
    """Detect 'old allen' or 'new allen' from a PDF caption or command text."""
    low = (text or "").strip().lower()
    if not low:
        return None
    if "old allen" in low or "old_allen" in low or "allen old" in low or "oldallen" in low:
        return "old_allen"
    if "new allen" in low or "new_allen" in low or "allen new" in low or "newallen" in low:
        return "new_allen"
    if low in ("off", "none", "no crop", "nocrop"):
        return "none"
    return None


def cropper_label(key: str) -> str:
    for k, label in SELECTABLE_CROPPERS:
        if k == key:
            return label
    return key


def question_needs_full_crop(q: dict[str, Any]) -> bool:
    """Return True if a question + options needs a single full cropped image card."""
    if not q or q.get("type") == "image_mcq":
        return False
    stem_text = str(q.get("question") or "")
    # Tables containing images MUST be full-cropped; plain HTML tables do NOT count
    if TABLE_WITH_IMG_RE.search(stem_text):
        return True
    stem_count = (1 if q.get("image_url") else 0) + len(q.get("images") or [])
    opt_count = sum(1 for im in (q.get("optionImages") or []) if im)
    return (stem_count + opt_count) > 1


def _section_key_from_name(name: str) -> str:
    low = (name or "").lower()
    if "pyq" in low or "previous" in low or "exercise-ii" in low or "exercise ii" in low:
        return "pyq"
    if "analytical" in low or "exercise-iii" in low or "exercise iii" in low:
        return "analytical"
    return "conceptual"


def _index_cropper_outputs(crop_out_dir: Path) -> tuple[dict[tuple[str, int], Path], dict[int, Path]]:
    by_sec_q: dict[tuple[str, int], Path] = {}
    by_q: dict[int, Path] = {}
    for wp in sorted(crop_out_dir.rglob("*.webp")):
        m = Q_WEBP_RE.match(wp.name)
        if not m:
            continue
        qn = int(m.group(1))
        rel_parts = " ".join(wp.relative_to(crop_out_dir).parts[:-1]).lower()
        sec = _section_key_from_name(rel_parts)
        by_sec_q.setdefault((sec, qn), wp)
        by_q.setdefault(qn, wp)
    return by_sec_q, by_q


def apply_allen_full_crops(
    pdf_path: Path,
    cropper_key: str,
    quizzy_json: dict[str, Any],
    out_dir: Path,
    repairs_path: Path,
    force_qnums: set[int] | None = None,
    cached_crop_dir: Path | None = None,
) -> tuple[int, list[str], Path | None]:
    """Run bundled Allen cropper (if needed) and patch matching multi-image questions.

    Returns `(patched_count, summary_labels, cache_dir_used)`.
    Caller may reuse `cache_dir_used` for a second pass (e.g. after Gemini flags `use_full_crop`)
    and delete it at the end of the job.
    """
    if cropper_key not in CROPPER_SCRIPTS:
        return 0, [], cached_crop_dir

    script = CROPPER_SCRIPTS[cropper_key]
    if not script.is_file():
        return 0, [], cached_crop_dir

    force_set = set(force_qnums or ())
    targets: list[tuple[str, int]] = []
    for ex in quizzy_json.get("chapters") or []:
        sec = _section_key_from_name(ex.get("name") or "")
        for t in ex.get("topics") or []:
            for q in t.get("questions") or []:
                qn = int(q.get("originalNumber") or 0)
                if qn in force_set or question_needs_full_crop(q):
                    targets.append((sec, qn))

    if not targets:
        return 0, [], cached_crop_dir

    crop_out_dir = cached_crop_dir or (out_dir.parent / "_allen_crop_tmp")
    if cached_crop_dir is None or not crop_out_dir.is_dir():
        if crop_out_dir.exists():
            shutil.rmtree(crop_out_dir, ignore_errors=True)
        crop_out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(script), str(pdf_path.resolve()), str(crop_out_dir), ""]
        proc = subprocess.run(cmd, cwd=str(ROOT_DIR), check=False)
        if proc.returncode != 0:
            return 0, [f"cropper_failed(exit={proc.returncode})"], crop_out_dir

    by_sec_q, by_q = _index_cropper_outputs(crop_out_dir)
    if not by_q:
        return 0, ["cropper_produced_no_images"], crop_out_dir

    out_images_dir = out_dir / "images"
    out_images_dir.mkdir(parents=True, exist_ok=True)

    patch_qs: dict[str, Any] = {}
    summary: list[str] = []
    for sec, qn in sorted(set(targets)):
        src = by_sec_q.get((sec, qn)) or by_q.get(qn)
        if not src or not src.is_file():
            continue
        dest_name = f"full_{sec}_q{qn}.webp"
        shutil.copy2(src, out_images_dir / dest_name)
        patch_qs[str(qn)] = {
            "type": "image_mcq",
            "question": "",
            "stem_images": [f"images/{dest_name}"],
            "optionImages": None,
            "options": ["A", "B", "C", "D"],
        }
        summary.append(f"Q.{qn} (full-crop)")

    if patch_qs:
        _merge_repairs_into_file(repairs_path, {"patch_questions": patch_qs})
    return len(patch_qs), summary, crop_out_dir
