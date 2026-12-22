"""Standalone Allen full-question cropper helper for AI v2.

Triggers ONLY when a question + its options still has >1 REAL raster image
(non-SVG) after the SVG pass, or contains a `<table>` with an `<img>` inside it.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
CROPPERS_DIR = ROOT_DIR / "croppers"
CROPPER_SCRIPTS = {
    "old_allen": CROPPERS_DIR / "allen_old.py",
    "new_allen": CROPPERS_DIR / "allen_new.py",
}
TABLE_WITH_IMG_RE = re.compile(r"<table\b[^>]*>.*?<img\b.*?</table>", re.IGNORECASE | re.DOTALL)
Q_WEBP_RE = re.compile(r"^q(\d+)\.webp$", re.IGNORECASE)


def _is_real_raster_image(ref: Any) -> bool:
    if not ref:
        return False
    s = str(ref).strip()
    if not s:
        return False
    # Inline SVGs do NOT count as real raster images requiring full-crop
    if s.startswith("data:image/svg+xml") or s.lower().endswith(".svg"):
        return False
    return True


def question_needs_full_crop_v2(q: dict[str, Any]) -> bool:
    """Return True if a question has >1 real raster image or an image-table."""
    if not q or q.get("type") == "image_mcq":
        return False
    stem_text = str(q.get("question") or "")
    if TABLE_WITH_IMG_RE.search(stem_text):
        return True
    stem_imgs = ([q["image_url"]] if q.get("image_url") else []) + list(q.get("images") or [])
    opt_imgs = list(q.get("optionImages") or [])
    real_count = sum(1 for x in stem_imgs if _is_real_raster_image(x)) + sum(
        1 for x in opt_imgs if _is_real_raster_image(x)
    )
    return real_count > 1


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


def apply_allen_full_crops_v2(
    pdf_path: Path,
    cropper_key: str,
    quizzy_json: dict[str, Any],
    out_dir: Path,
) -> list[int]:
    """Run bundled old/new Allen cropper and replace >1 real-image questions with full crops.

    Mutates `quizzy_json` in place and returns sorted list of full-cropped Q numbers.
    """
    if cropper_key not in CROPPER_SCRIPTS:
        return []
    script = CROPPER_SCRIPTS[cropper_key]
    if not script.is_file():
        return []

    target_qs: list[tuple[str, dict[str, Any]]] = []
    for ex in quizzy_json.get("chapters") or []:
        sec = _section_key_from_name(ex.get("name") or "")
        for t in ex.get("topics") or []:
            for q in t.get("questions") or []:
                if question_needs_full_crop_v2(q):
                    target_qs.append((sec, q))

    if not target_qs:
        return []

    crop_out_dir = out_dir.parent / "_allen_crop_tmp"
    if crop_out_dir.exists():
        shutil.rmtree(crop_out_dir, ignore_errors=True)
    crop_out_dir.mkdir(parents=True, exist_ok=True)
    cropped_qnums: list[int] = []
    try:
        cmd = [sys.executable, str(script), str(pdf_path.resolve()), str(crop_out_dir), ""]
        proc = subprocess.run(cmd, cwd=str(ROOT_DIR), check=False)
        if proc.returncode != 0:
            return []
        by_sec_q, by_q = _index_cropper_outputs(crop_out_dir)
        if not by_q:
            return []

        out_images_dir = out_dir / "images"
        out_images_dir.mkdir(parents=True, exist_ok=True)
        for sec, q in target_qs:
            qn = int(q.get("originalNumber") or 0)
            src = by_sec_q.get((sec, qn)) or by_q.get(qn)
            if not src or not src.is_file():
                continue
            dest_name = f"full_{sec}_q{qn}.webp"
            shutil.copy2(src, out_images_dir / dest_name)
            q["type"] = "image_mcq"
            q["question"] = ""
            q["image_url"] = f"images/{dest_name}"
            q["images"] = None
            q["optionImages"] = None
            q["options"] = ["A", "B", "C", "D"]
            cropped_qnums.append(qn)
    finally:
        shutil.rmtree(crop_out_dir, ignore_errors=True)

    return sorted(set(cropped_qnums))
