"""Unified hybrid MinerU + Targeted Vision AI Repair pipeline for QUIZZY.

Flow:
  1. MinerU OCR parse (`parse_mineru.py`) for PDF inputs (auto-skips if already extracted).
  2. Deterministic QUIZZY conversion + RapidOCR reconciliation (`convert_to_quizzy.py`).
  3. Targeted audit (`ai_repair.py`) checking missing Qs, bad/missing options, malformed
     HTML tables, un-tabled Column/List matches, escaped blanks `\\_`, leaked headers,
     missing answer keys, and the tail / ANSWER KEY boundary (last 2 questions).
  4. Crops ONLY flagged regions at 180 DPI into `<output_dir>/_audit/`.
  5. With `--ai-repair` (and an API key in `.env`), sends ONLY those cropped PNG strips
     in compact batches to Vision AI, saves `<output_dir>/<slug>.repairs.json`, and
     re-generates clean QUIZZY JSON + standalone Question Cafe HTML.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from ai_repair import audit_and_repair_output, load_dotenv
from convert_to_quizzy import DEFAULT_RULES, convert_mineru_dir, deep_merge_rules
from render_quizzy_html import write_question_cafe_html


SCRIPT_DIR = Path(__file__).resolve().parent


def _discover_inputs(targets: list[str]) -> tuple[list[Path], list[Path]]:
    """Classify CLI targets into (pdf_files, extracted_ocr_dirs)."""
    pdfs: list[Path] = []
    ocr_dirs: list[Path] = []
    for raw in targets:
        p = Path(raw).resolve()
        if p.is_file() and p.suffix.lower() == ".pdf":
            pdfs.append(p)
        elif p.is_dir():
            if list(p.glob("*_content_list.json")):
                ocr_dirs.append(p)
            else:
                sub_cl = sorted(p.glob("*/*_content_list.json"))
                sub_pdfs = sorted(p.glob("*.pdf"))
                if sub_pdfs:
                    pdfs.extend(sub_pdfs)
                elif sub_cl:
                    seen: set[Path] = set()
                    for cl in sub_cl:
                        if cl.parent not in seen:
                            seen.add(cl.parent)
                            ocr_dirs.append(cl.parent)
                else:
                    raise FileNotFoundError(f"No PDFs or MinerU *_content_list.json found in {p}")
        else:
            raise FileNotFoundError(f"Target not found or unsupported: {p}")
    return pdfs, ocr_dirs


def _run_mineru_parse(
    pdf_path: Path,
    ocr_base_dir: Path,
    model_version: str,
    ocr_flag: str,
    prefer_chunks: bool,
    chunk_max_pages: int,
    force_parse: bool,
) -> Path:
    expected_dir = ocr_base_dir / pdf_path.stem
    if not force_parse and list(expected_dir.glob("*_content_list.json")) and (expected_dir / "full.md").is_file():
        print(f"[STEP 1 SKIP] Using cached MinerU output -> {expected_dir}")
        return expected_dir

    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "parse_mineru.py"),
        str(pdf_path),
        "--model-version",
        model_version,
        "--ocr",
        ocr_flag,
        "--output-dir",
        str(ocr_base_dir),
        "--optimize-dpi",
        "0",
        "--per-file",
    ]
    if not force_parse:
        cmd.append("--skip-existing")
    if prefer_chunks:
        cmd.extend(["--prefer-chunks", "--chunk-max-pages", str(chunk_max_pages)])

    print(f"[STEP 1 MINERU] Parsing {pdf_path.name} -> {expected_dir}")
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"MinerU parsing failed for {pdf_path.name} (exit {proc.returncode})")
    if not list(expected_dir.glob("*_content_list.json")):
        raise FileNotFoundError(f"Expected *_content_list.json missing in {expected_dir}")
    return expected_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end hybrid MinerU + Targeted Vision AI Repair pipeline for QUIZZY."
    )
    parser.add_argument(
        "targets",
        nargs="+",
        help="PDF file(s), folder of PDFs, or already-extracted MinerU OCR folder(s).",
    )
    parser.add_argument(
        "--ocr-dir",
        default=str(SCRIPT_DIR / "output_ocr"),
        help="Root directory for MinerU extracted folders (default: ./output_ocr).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output folder for single target, or root folder for multiple targets (default: ./output_quizzy).",
    )
    parser.add_argument("--rules", default=str(SCRIPT_DIR / "rules.json"), help="Path to rules.json.")
    parser.add_argument("--repairs", default=str(SCRIPT_DIR / "repairs.json"), help="Path to repairs.json.")
    parser.add_argument("--solutions-dir", default=None, help="Optional MinerU solutions directory.")
    parser.add_argument("--chapter", default=None, help="Chapter title override (single target only).")
    parser.add_argument("--model-version", default="vlm", choices=["vlm", "pipeline"], help="MinerU model.")
    parser.add_argument("--ocr", default="true", choices=["true", "false"], help="MinerU OCR flag.")
    parser.add_argument("--prefer-chunks", action="store_true", help="Upload PDF chunks directly in MinerU.")
    parser.add_argument("--chunk-max-pages", type=int, default=1, help="Max pages per chunk (default: 1).")
    parser.add_argument("--force-parse", action="store_true", help="Re-run MinerU even if cached.")
    parser.add_argument(
        "--ai-repair",
        action="store_true",
        help="Send ONLY cropped flagged strips to Vision LLM to repair errors & tail boundary.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Audit and crop PNG strips to _audit/ only (overrides --ai-repair).",
    )
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "gemini", "openai", "anthropic"],
        help="Vision LLM provider (default: auto).",
    )
    parser.add_argument("--model", default=None, help="Optional Vision LLM model override.")
    parser.add_argument("--batch-size", type=int, default=5, help="Cropped strips per AI call (default: 5).")
    parser.add_argument(
        "--no-check-tail",
        action="store_true",
        help="Disable unconditional tail boundary check during --ai-repair.",
    )
    parser.add_argument(
        "--no-repairs",
        action="store_true",
        help="Ignore global/local repairs JSON during initial deterministic conversion.",
    )
    parser.add_argument("--no-html", action="store_true", help="Skip generating Question Cafe HTML.")
    parser.add_argument("--no-embed-images", action="store_true", help="Keep relative image paths in HTML.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv(SCRIPT_DIR / ".env")

    pdfs, direct_ocr_dirs = _discover_inputs(args.targets)
    ocr_base_dir = Path(args.ocr_dir).resolve()

    rules = dict(DEFAULT_RULES)
    rules_path = Path(args.rules)
    if rules_path.is_file():
        rules = deep_merge_rules(rules, json.loads(rules_path.read_text(encoding="utf-8")))

    global_repairs: dict[str, Any] = {}
    if not args.no_repairs:
        repairs_path = Path(args.repairs)
        if repairs_path.is_file():
            global_repairs = {
                k.lower(): v for k, v in json.loads(repairs_path.read_text(encoding="utf-8")).items()
            }

    work_items: list[tuple[Path, Path | None]] = []
    for pdf in pdfs:
        ocr_dir = _run_mineru_parse(
            pdf_path=pdf,
            ocr_base_dir=ocr_base_dir,
            model_version=args.model_version,
            ocr_flag=args.ocr,
            prefer_chunks=args.prefer_chunks,
            chunk_max_pages=args.chunk_max_pages,
            force_parse=args.force_parse,
        )
        work_items.append((ocr_dir, pdf))
    for d in direct_ocr_dirs:
        work_items.append((d, None))

    multi_mode = len(work_items) > 1
    out_root = Path(args.output_dir).resolve() if args.output_dir else (SCRIPT_DIR / "output_quizzy")
    sol_dir = Path(args.solutions_dir).resolve() if args.solutions_dir else None
    apply_ai = bool(args.ai_repair and not args.audit_only)
    check_tail_always = apply_ai and not args.no_check_tail

    summaries: list[dict[str, Any]] = []
    for ocr_dir, explicit_pdf in work_items:
        target_out_dir = (out_root / ocr_dir.name) if (multi_mode or not args.output_dir) else out_root
        chap_ovr = args.chapter if not multi_mode else None

        print(f"\n[STEP 2 CONVERT] {ocr_dir.name} -> {target_out_dir}")
        json_path, quizzy_json, warnings = convert_mineru_dir(
            input_dir=ocr_dir,
            output_dir=target_out_dir,
            rules=rules,
            chapter_override=chap_ovr,
            solutions_dir=sol_dir,
            pdf_path=explicit_pdf,
            repairs=global_repairs if not args.no_repairs else {},
            load_local_repairs=not args.no_repairs,
        )
        html_path: Path | None = None
        if not args.no_html:
            html_path = target_out_dir / f"{json_path.stem}.html"
            write_question_cafe_html(
                quizzy_json,
                html_path,
                asset_base_dir=target_out_dir,
                embed_images=not args.no_embed_images,
            )

        print(f"[STEP 3 AUDIT] Scanning {json_path.name} + cropping flagged strips...")
        audit_res = audit_and_repair_output(
            output_dir=target_out_dir,
            input_dir=ocr_dir,
            rules=rules,
            pdf_path=explicit_pdf,
            solutions_dir=sol_dir,
            chapter_override=chap_ovr,
            global_repairs=global_repairs if not args.no_repairs else {},
            converter_warnings=warnings,
            apply_ai=apply_ai,
            provider=args.provider,
            model=args.model,
            batch_size=args.batch_size,
            include_tail_always=check_tail_always,
            generate_html=not args.no_html,
            embed_images=not args.no_embed_images,
        )

        before = audit_res["before"]
        after = audit_res["after"]
        tok = audit_res["token_usage"]
        summaries.append(
            {
                "chapter": after["chapter"],
                "questions": after["total_questions"],
                "before_issues": before["issue_count"],
                "after_issues": after["issue_count"],
                "status": audit_res["status"],
                "tokens": tok["total_tokens"],
                "json": str(json_path),
                "html": str(html_path) if html_path else None,
            }
        )

    print("\n=== HYBRID PIPELINE SUMMARY ===")
    for row in summaries:
        print(
            f"  - {row['chapter']}: {row['questions']} Qs | "
            f"issues {row['before_issues']} -> {row['after_issues']} | "
            f"status={row['status']} | ai_tokens={row['tokens']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
