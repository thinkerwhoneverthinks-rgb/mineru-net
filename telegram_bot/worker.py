"""Isolated per-PDF AI v2 worker subprocess for low-RAM (Render Free 512 MB) execution."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import traceback
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ai_v2.pipeline import (
    build_from_json_pipeline,
    run_ai_v2_pipeline,
    run_allen_mode_pipeline,
    run_antigravity_pack_pipeline,
    run_mineru_only_pipeline,
    run_p5_direct_mineru_ai_pipeline,
    run_v3_mineru_draft_pipeline,
    run_v4_hybrid_pipeline,
)
from telegram_bot.constants import load_dotenv_light, parse_api_keys


def derive_chapter_title_from_pdf(pdf_path: Path) -> str:
    """Turn '09 - Biomolecules.pdf' or '03_Kinematics.pdf' into a clean chapter title."""
    stem = pdf_path.stem.strip()
    stem = re.sub(r"^\s*\d+\s*[-_–.]+\s*", "", stem)
    stem = re.sub(r"[_]+", " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" -_–.")
    return stem or pdf_path.stem


def _emit_status(status_file: Path | None, msg: str) -> None:
    print(msg, flush=True)
    if status_file is not None:
        try:
            status_file.write_text(msg, encoding="utf-8")
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated AI v2 per-PDF worker.")
    parser.add_argument("pdf_path", help="Input PDF path.")
    parser.add_argument("--work-dir", required=True, help="Per-job working directory.")
    parser.add_argument("--result-json", required=True, help="Where to write result summary JSON.")
    parser.add_argument("--status-file", default=None, help="Optional live status text file.")
    parser.add_argument("--chapter", default=None, help="Optional chapter title override.")
    parser.add_argument("--cropper", default="none", choices=["none", "old_allen", "new_allen"], help="Optional Allen full-cropper for >1 real-image Qs.")
    parser.add_argument("--quota-file", default=None, help="Optional JSON file for persistent daily Gemini quota state.")
    parser.add_argument("--mode", default="ai", choices=["ai", "mnet", "v3", "v4", "p5", "p7", "allen", "build"], help="Pipeline mode.")
    parser.add_argument("--output-mode", default="quizzy", choices=["quizzy", "test"], help="Output HTML type: quizzy or custom test.")
    parser.add_argument("--models", default="", help="Optional comma-separated Gemini model priority list.")
    parser.add_argument("--images-zip", default=None, help="Optional MinerU images zip to embed in /build mode.")
    parser.add_argument("--ak-pdf", default=None, help="Optional separate Answer Key PDF for multi-PDF tests.")
    parser.add_argument("--sol-pdf", default=None, help="Optional separate Solutions PDF for multi-PDF tests.")
    parser.add_argument("--crop-dpi", type=int, default=200, help="Crop DPI for /allen mode (default: 200).")
    parser.add_argument("--provider", default="auto", choices=["auto", "gemini", "openrouter"], help="AI provider: auto (Gemini -> OpenRouter :free), gemini, or openrouter.")
    parser.add_argument("--or-models", default="", help="Optional comma-separated OpenRouter :free model list.")
    parser.add_argument("--use-api", action="store_true", help="Enable API patch-check mode for P2 (v3).")
    args = parser.parse_args()

    load_dotenv_light(ROOT_DIR / ".env")
    status_p = Path(args.status_file) if args.status_file else None
    pdf_p = Path(args.pdf_path)
    chapter_title = (args.chapter or "").strip() or derive_chapter_title_from_pdf(pdf_p)
    user_api_keys = parse_api_keys(os.environ.get("USER_GEMINI_API_KEYS"))
    user_or_keys = parse_api_keys(os.environ.get("USER_OPENROUTER_API_KEYS"))
    allow_env_keys = os.environ.get("ALLOW_ENV_GEMINI_KEYS", "1").strip() != "0"
    selected_models = [m.strip() for m in (args.models or "").split(",") if m.strip()]
    selected_or_models = [m.strip() for m in (args.or_models or "").split(",") if m.strip()]

    try:
        if args.mode == "mnet":
            res = run_mineru_only_pipeline(
                pdf_path=pdf_p,
                work_dir=Path(args.work_dir),
                chapter_title=chapter_title,
                on_status=lambda m: _emit_status(status_p, m),
                output_mode=args.output_mode,
            )
        elif args.mode == "p7":
            max_mb_raw = os.environ.get("TELEGRAM_MAX_ZIP_MB", "").strip()
            max_bytes = int(float(max_mb_raw) * 1024 * 1024) if max_mb_raw else 2 * 1024 * 1024 * 1024
            res = run_antigravity_pack_pipeline(
                pdf_path=pdf_p,
                work_dir=Path(args.work_dir),
                chapter_title=chapter_title,
                on_status=lambda m: _emit_status(status_p, m),
                output_mode=args.output_mode,
                max_zip_bytes=max_bytes,
            )
        elif args.mode == "p5":
            res = run_p5_direct_mineru_ai_pipeline(
                pdf_path=pdf_p,
                work_dir=Path(args.work_dir),
                chapter_title=chapter_title,
                on_status=lambda m: _emit_status(status_p, m),
                output_mode=args.output_mode,
                provider=args.provider,
                api_keys=user_api_keys or None,
                openrouter_api_keys=user_or_keys or None,
                allow_env_keys=allow_env_keys,
                selected_models=selected_models or None,
                selected_openrouter_models=selected_or_models or None,
            )
        elif args.mode == "v3":
            res = run_v3_mineru_draft_pipeline(
                pdf_path=pdf_p,
                work_dir=Path(args.work_dir),
                chapter_title=chapter_title,
                on_status=lambda m: _emit_status(status_p, m),
                output_mode=args.output_mode,
                use_api=bool(args.use_api),
                provider=args.provider,
                api_keys=user_api_keys or None,
                openrouter_api_keys=user_or_keys or None,
                allow_env_keys=allow_env_keys,
                selected_models=selected_models or None,
                selected_openrouter_models=selected_or_models or None,
            )
        elif args.mode == "v4":
            res = run_v4_hybrid_pipeline(
                pdf_path=pdf_p,
                work_dir=Path(args.work_dir),
                chapter_title=chapter_title,
                on_status=lambda m: _emit_status(status_p, m),
                output_mode=args.output_mode,
            )
        elif args.mode == "allen":
            res = run_allen_mode_pipeline(
                pdf_path=pdf_p,
                work_dir=Path(args.work_dir),
                chapter_title=chapter_title,
                cropper_key=args.cropper if args.cropper in ("old_allen", "new_allen") else "old_allen",
                on_status=lambda m: _emit_status(status_p, m),
                output_mode=args.output_mode,
                crop_dpi=args.crop_dpi,
            )
        elif args.mode == "build":
            res = build_from_json_pipeline(
                json_path=pdf_p,
                work_dir=Path(args.work_dir),
                chapter_title=(args.chapter or "").strip() or None,
                output_mode=args.output_mode,
                images_zip_path=Path(args.images_zip) if args.images_zip else None,
            )
        else:
            res = run_ai_v2_pipeline(
                pdf_path=pdf_p,
                work_dir=Path(args.work_dir),
                chapter_title=chapter_title,
                on_status=lambda m: _emit_status(status_p, m),
                pages_per_batch=int(os.environ.get("AI_V2_PAGES_PER_BATCH", "3")),
                crop_dpi=int(os.environ.get("AI_V2_CROP_DPI", "300")),
                cropper_key=args.cropper,
                api_keys=user_api_keys or None,
                allow_env_keys=allow_env_keys,
                quota_file=Path(args.quota_file) if args.quota_file else None,
                selected_models=selected_models or None,
                output_mode=args.output_mode,
                ak_pdf_path=Path(args.ak_pdf) if args.ak_pdf else None,
                sol_pdf_path=Path(args.sol_pdf) if args.sol_pdf else None,
                provider=args.provider,
                openrouter_api_keys=user_or_keys or None,
                selected_openrouter_models=selected_or_models or None,
            )
    except Exception as exc:
        traceback.print_exc()
        res = {"ok": False, "error": str(exc), "pdf_name": pdf_p.name}
        Path(args.result_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1

    Path(args.result_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
