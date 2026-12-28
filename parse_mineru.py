"""Batch document parser using the MinerU v4 Cloud API with chunked upload fallback."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import fitz
import requests

BASE_URL = "https://mineru.net/api/v4"
SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".doc", ".docx", ".ppt", ".pptx"}
TERMINAL_STATES = {"done", "failed"}
MAX_BATCH_FILES = 200


def load_api_key(env_path: Path) -> str:
    """Load MINERU_API_KEY from environment or a local .env file."""
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip() == "MINERU_API_KEY":
                cleaned = value.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned

    env_val = os.environ.get("MINERU_API_KEY", "").strip()
    if env_val:
        return env_val

    raise RuntimeError(
        "MINERU_API_KEY not found. Set it in .env or as an environment variable."
    )


def detect_needs_ocr(file_path: Path) -> bool:
    """Heuristically determine whether a PDF consists primarily of scanned pages."""
    if file_path.suffix.lower() != ".pdf":
        return False

    doc = fitz.open(file_path)
    try:
        total_pages = len(doc)
        if total_pages == 0:
            return False
        low_text_pages = 0
        total_chars = 0
        for page in doc:
            text_len = len(page.get_text().strip())
            total_chars += text_len
            if text_len < 30:
                low_text_pages += 1

        avg_chars = total_chars / total_pages
        return (low_text_pages / total_pages) > 0.2 or avg_chars < 80
    finally:
        doc.close()


def resolve_input_files(targets: list[str]) -> list[Path]:
    """Expand file and directory paths into a sorted, deduplicated list of inputs."""
    files: list[Path] = []
    seen: set[Path] = set()

    for raw_target in targets:
        target = Path(raw_target).resolve()
        if target.is_file():
            if target.suffix.lower() in SUPPORTED_EXTENSIONS and target not in seen:
                seen.add(target)
                files.append(target)
        elif target.is_dir():
            for child in sorted(target.iterdir()):
                if (
                    child.is_file()
                    and child.suffix.lower() in SUPPORTED_EXTENSIONS
                    and child not in seen
                ):
                    seen.add(child)
                    files.append(child)
        else:
            raise FileNotFoundError(f"Input path does not exist: {raw_target}")

    if not files:
        raise ValueError("No supported files found in the provided input paths.")
    return files


def resolve_is_ocr(file_path: Path, ocr_mode: str) -> bool:
    """Resolve boolean is_ocr setting for a single file."""
    if ocr_mode == "true":
        return True
    if ocr_mode == "false":
        return False
    return detect_needs_ocr(file_path)


def build_file_entries(
    files: list[Path],
    ocr_mode: str,
    enable_formula: bool,
    enable_table: bool,
    language: str,
    forced_ocr: bool | None = None,
) -> list[dict[str, Any]]:
    """Build per-file metadata payloads for /file-urls/batch."""
    entries: list[dict[str, Any]] = []
    for idx, file_path in enumerate(files):
        is_ocr = forced_ocr if forced_ocr is not None else resolve_is_ocr(file_path, ocr_mode)
        print(f"  - {file_path.name} (is_ocr={is_ocr})")
        entries.append(
            {
                "name": file_path.name,
                "is_ocr": is_ocr,
                "data_id": f"doc_{idx}_{file_path.stem[:40]}",
                "enable_formula": enable_formula,
                "enable_table": enable_table,
                "language": language,
            }
        )
    return entries


def request_upload_urls(
    headers: dict[str, str],
    file_entries: list[dict[str, Any]],
    model_version: str,
) -> tuple[str, list[str]]:
    """Request pre-signed upload URLs and return (batch_id, upload_urls)."""
    payload = {
        "files": file_entries,
        "model_version": model_version,
    }
    for attempt in range(1, 7):
        try:
            resp = requests.post(
                f"{BASE_URL}/file-urls/batch",
                headers=headers,
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            body = resp.json()
            break
        except requests.RequestException as exc:
            if attempt == 6:
                raise
            wait_s = min(30, 5 * attempt)
            print(f"  Batch init attempt {attempt} failed ({exc}); retrying in {wait_s}s...")
            time.sleep(wait_s)
    if body.get("code") != 0:
        raise RuntimeError(f"MinerU API error on batch init: {body.get('msg')} ({body})")

    data = body["data"]
    return data["batch_id"], data["file_urls"]


class _ProgressBytesReader(io.BytesIO):
    """BytesIO wrapper that prints upload progress during chunked requests.put."""

    def __init__(self, data: bytes, label: str) -> None:
        super().__init__(data)
        self._total = len(data)
        self._label = label
        self._start = time.monotonic()
        self._last_report = self._start

    def read(self, size: int = -1) -> bytes:
        chunk = super().read(size)
        now = time.monotonic()
        pos = self.tell()
        if pos > 0 and (now - self._last_report >= 5.0 or pos >= self._total) and self._total > 0:
            elapsed = max(now - self._start, 0.001)
            pct = min(100.0, (pos / self._total) * 100.0)
            rate_kb = (pos / 1024.0) / elapsed
            print(
                f"  [{self._label}] {pct:5.1f}% ({pos:,}/{self._total:,} bytes, {rate_kb:.1f} KB/s)"
            )
            self._last_report = now
        return chunk


def upload_single_file(file_path: Path, put_url: str, max_retries: int = 3) -> None:
    """Upload one local file to its MinerU pre-signed URL with retries."""
    payload = file_path.read_bytes()
    print(f"Uploading {file_path.name} ({len(payload):,} bytes)...")
    for attempt in range(1, max_retries + 1):
        try:
            reader = _ProgressBytesReader(payload, file_path.name)
            # No custom headers: OSS pre-signed URLs fail signature checks if extra headers are sent.
            resp = requests.put(put_url, data=reader, timeout=(30, 300))
            if resp.status_code in (200, 201):
                return
            raise RuntimeError(f"HTTP {resp.status_code} - {resp.text}")
        except (requests.RequestException, RuntimeError) as exc:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Upload failed for {file_path.name} after {max_retries} attempts: {exc}"
                ) from exc
            wait_s = min(30, 5 * attempt)
            print(f"  Upload attempt {attempt} failed ({exc}); retrying in {wait_s}s...")
            time.sleep(wait_s)


def upload_files(files: list[Path], upload_urls: list[str], max_retries: int = 3) -> None:
    """Upload local files directly to MinerU pre-signed storage URLs."""
    if len(files) != len(upload_urls):
        raise RuntimeError(
            f"Mismatch between file count ({len(files)}) and upload URLs ({len(upload_urls)})."
        )
    for file_path, put_url in zip(files, upload_urls):
        upload_single_file(file_path, put_url, max_retries=max_retries)


def poll_batch_results(
    headers: dict[str, str],
    batch_id: str,
    poll_interval: int,
    timeout_seconds: int,
) -> list[dict[str, Any]]:
    """Poll MinerU until all tasks in the batch reach a terminal state."""
    url = f"{BASE_URL}/extract-results/batch/{batch_id}"
    deadline = time.monotonic() + timeout_seconds

    while time.monotonic() < deadline:
        try:
            resp = requests.get(url, headers=headers, timeout=60)
            resp.raise_for_status()
            body = resp.json()
        except requests.RequestException as exc:
            print(f"Polling warning ({exc}); retrying in {poll_interval}s...")
            time.sleep(poll_interval)
            continue
        if body.get("code") != 0:
            raise RuntimeError(f"MinerU API error while polling: {body.get('msg')} ({body})")

        data = body.get("data", {})
        results = data.get("extract_result")
        if not isinstance(results, list):
            raise RuntimeError(f"Unexpected extract-results payload: {body}")

        summary_parts = []
        all_done = len(results) > 0
        for item in results:
            state = item.get("state", "unknown")
            progress = item.get("extract_progress") or {}
            prog_txt = ""
            if isinstance(progress, dict) and "extracted_pages" in progress:
                prog_txt = (
                    f" ({progress.get('extracted_pages')}/{progress.get('total_pages')})"
                )
            summary_parts.append(f"{item.get('file_name')}: {state}{prog_txt}")
            if state not in TERMINAL_STATES:
                all_done = False

        print("Status -> " + " | ".join(summary_parts))
        if all_done:
            return results

        time.sleep(poll_interval)

    raise TimeoutError(f"Timed out after {timeout_seconds}s waiting for batch {batch_id}.")


def safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Safely extract a zip archive into target_dir, guarding against path traversal."""
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = target_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            dest_path = (resolved_root / member.filename).resolve()
            try:
                dest_path.relative_to(resolved_root)
            except ValueError as exc:
                raise RuntimeError(f"Unsafe zip member path detected: {member.filename}") from exc
        zf.extractall(resolved_root)


def download_results(results: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    """Download and unzip completed MinerU result packages, returning extracted dirs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted_dirs: list[Path] = []

    for item in results:
        file_name = item.get("file_name", "unknown")
        state = item.get("state")
        if state != "done":
            print(f"[FAILED] {file_name}: {item.get('err_msg', 'Unknown error')}")
            continue

        zip_url = item.get("full_zip_url")
        if not zip_url:
            print(f"[WARNING] {file_name} finished without full_zip_url: {item}")
            continue

        stem = Path(file_name).stem
        zip_path = output_dir / f"{stem}.zip"
        extract_dir = output_dir / stem

        print(f"Downloading {file_name} -> {zip_path.name}...")
        for attempt in range(1, 7):
            try:
                with requests.get(zip_url, stream=True, timeout=300) as resp:
                    resp.raise_for_status()
                    with zip_path.open("wb") as f:
                        for chunk in resp.iter_content(chunk_size=65536):
                            if chunk:
                                f.write(chunk)
                break
            except requests.RequestException as exc:
                if attempt == 6:
                    raise
                wait_s = min(30, 5 * attempt)
                print(f"  Download attempt {attempt} failed ({exc}); retrying in {wait_s}s...")
                time.sleep(wait_s)

        safe_extract_zip(zip_path, extract_dir)
        print(f"[OK] Extracted to {extract_dir}")
        extracted_dirs.append(extract_dir)

    return extracted_dirs


def _save_pdf_slice(
    src_doc: fitz.Document,
    start_page: int,
    end_page: int,
    dest_path: Path,
    optimize_dpi: int | None = None,
    jpg_quality: int = 75,
) -> int:
    """Save a slice [start_page, end_page) of src_doc and return file size in bytes."""
    chunk_doc = fitz.open()
    try:
        if optimize_dpi:
            for page_idx in range(start_page, end_page):
                page = src_doc[page_idx]
                pix = page.get_pixmap(dpi=optimize_dpi)
                img_bytes = pix.tobytes("jpeg", jpg_quality=jpg_quality)
                new_page = chunk_doc.new_page(width=page.rect.width, height=page.rect.height)
                new_page.insert_image(new_page.rect, stream=img_bytes)
            chunk_doc.save(str(dest_path), deflate=True, garbage=4)
        else:
            chunk_doc.insert_pdf(src_doc, from_page=start_page, to_page=end_page - 1)
            chunk_doc.save(str(dest_path), deflate=True, garbage=4)
    finally:
        chunk_doc.close()
    return dest_path.stat().st_size


def split_pdf_into_chunks(
    pdf_path: Path,
    temp_dir: Path,
    max_chunk_mb: float,
    max_chunk_pages: int,
    optimize_dpi: int,
) -> list[tuple[Path, int, int]]:
    """Split a PDF into size-bounded chunks, optimizing oversized single pages if needed.

    Returns a list of (chunk_path, start_page_0idx, end_page_0idx).
    """
    max_bytes = int(max_chunk_mb * 1024 * 1024)
    src_doc = fitz.open(pdf_path)
    chunks: list[tuple[Path, int, int]] = []

    try:
        total_pages = len(src_doc)
        start = 0
        chunk_idx = 0

        while start < total_pages:
            end = min(start + max_chunk_pages, total_pages)
            chunk_path = temp_dir / f"{pdf_path.stem}__chunk_{chunk_idx:03d}.pdf"

            # Shrink page span until the chunk fits max_bytes (or down to 1 page).
            while True:
                size_bytes = _save_pdf_slice(src_doc, start, end, chunk_path)
                if size_bytes <= max_bytes or (end - start) == 1:
                    break
                span = max(1, (end - start) // 2)
                end = start + span

            # If a single page still exceeds max_bytes, re-encode it at optimize_dpi.
            if size_bytes > max_bytes and optimize_dpi > 0:
                opt_size = _save_pdf_slice(
                    src_doc, start, end, chunk_path, optimize_dpi=optimize_dpi
                )
                print(
                    f"  Optimized oversized page {start + 1}: "
                    f"{size_bytes:,} -> {opt_size:,} bytes ({optimize_dpi} DPI)"
                )

            print(
                f"  Chunk {chunk_idx + 1}: pages {start + 1}-{end} "
                f"({chunk_path.stat().st_size:,} bytes)"
            )
            chunks.append((chunk_path, start, end))
            start = end
            chunk_idx += 1
    finally:
        src_doc.close()

    return chunks


def merge_chunk_outputs(
    original_pdf: Path,
    chunk_records: list[tuple[Path, int, int, Path]],
    output_dir: Path,
) -> Path:
    """Merge extracted chunk folders into output_dir/<original_stem>/."""
    final_dir = output_dir / original_pdf.stem
    final_images = final_dir / "images"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_images.mkdir(parents=True, exist_ok=True)

    merged_blocks: list[dict[str, Any]] = []
    md_parts: list[str] = []

    for chunk_path, start_page, _end_page, extract_dir in chunk_records:
        chunk_imgs = extract_dir / "images"
        if chunk_imgs.is_dir():
            for img_file in chunk_imgs.iterdir():
                if img_file.is_file():
                    dest_img = final_images / img_file.name
                    if not dest_img.exists():
                        shutil.copy2(img_file, dest_img)

        cl_files = sorted(extract_dir.glob("*_content_list.json"))
        if cl_files:
            blocks = json.loads(cl_files[0].read_text(encoding="utf-8"))
            for block in blocks:
                if isinstance(block, dict):
                    if isinstance(block.get("page_idx"), int):
                        block["page_idx"] += start_page
                    merged_blocks.append(block)

        md_file = extract_dir / "full.md"
        if md_file.is_file():
            md_text = md_file.read_text(encoding="utf-8").strip()
            if md_text:
                md_parts.append(md_text)

    (final_dir / f"{original_pdf.stem}_content_list.json").write_text(
        json.dumps(merged_blocks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (final_dir / "full.md").write_text("\n\n".join(md_parts) + "\n", encoding="utf-8")
    (final_dir / "merge_info.json").write_text(
        json.dumps(
            {
                "source_pdf": original_pdf.name,
                "chunks": [
                    {"chunk": cp.name, "start_page": s, "end_page": e}
                    for cp, s, e, _ in chunk_records
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    origin_copy = final_dir / f"{original_pdf.stem}_origin.pdf"
    if not origin_copy.exists() and original_pdf.is_file():
        shutil.copy2(original_pdf, origin_copy)
    print(f"[MERGED] {len(chunk_records)} chunks -> {final_dir} ({len(merged_blocks)} blocks)")
    return final_dir


def run_batch_and_download(
    files: list[Path],
    headers: dict[str, str],
    model_version: str,
    ocr_mode: str,
    enable_formula: bool,
    enable_table: bool,
    language: str,
    output_dir: Path,
    poll_interval: int,
    timeout_seconds: int,
    upload_attempts: int,
    forced_ocr: bool | None = None,
) -> list[Path]:
    """Run one batch upload -> poll -> download cycle for up to MAX_BATCH_FILES files."""
    extracted: list[Path] = []
    for offset in range(0, len(files), MAX_BATCH_FILES):
        slice_files = files[offset : offset + MAX_BATCH_FILES]
        entries = build_file_entries(
            files=slice_files,
            ocr_mode=ocr_mode,
            enable_formula=enable_formula,
            enable_table=enable_table,
            language=language,
            forced_ocr=forced_ocr,
        )
        batch_id, upload_urls = request_upload_urls(
            headers=headers,
            file_entries=entries,
            model_version=model_version,
        )
        print(f"Batch ID: {batch_id}")
        upload_files(slice_files, upload_urls, max_retries=upload_attempts)
        results = poll_batch_results(
            headers=headers,
            batch_id=batch_id,
            poll_interval=poll_interval,
            timeout_seconds=timeout_seconds,
        )
        extracted.extend(download_results(results, output_dir))
    return extracted


def process_pdf_in_chunks(
    pdf_path: Path,
    headers: dict[str, str],
    model_version: str,
    ocr_mode: str,
    enable_formula: bool,
    enable_table: bool,
    language: str,
    output_dir: Path,
    poll_interval: int,
    timeout_seconds: int,
    upload_attempts: int,
    chunk_max_mb: float,
    chunk_max_pages: int,
    optimize_dpi: int,
) -> Path:
    """Split an oversized/failing PDF into chunks, parse each (resumable), and merge outputs."""
    is_ocr = resolve_is_ocr(pdf_path, ocr_mode)
    print(
        f"\n[CHUNK FALLBACK] Splitting {pdf_path.name} into chunks "
        f"(max {chunk_max_mb} MB / {chunk_max_pages} pages, is_ocr={is_ocr})..."
    )

    cache_dir = output_dir / "_chunks_cache" / pdf_path.stem
    chunks_extract_dir = cache_dir / "extracted"
    sig_file = cache_dir / ".chunk_sig"
    sig_val = f"{chunk_max_mb}:{chunk_max_pages}:{optimize_dpi}:{pdf_path.stat().st_size}"
    if cache_dir.exists() and (not sig_file.is_file() or sig_file.read_text(encoding="utf-8").strip() != sig_val):
        shutil.rmtree(cache_dir, ignore_errors=True)
    chunks_extract_dir.mkdir(parents=True, exist_ok=True)
    sig_file.write_text(sig_val, encoding="utf-8")
    chunks = split_pdf_into_chunks(
        pdf_path=pdf_path,
        temp_dir=cache_dir,
        max_chunk_mb=chunk_max_mb,
        max_chunk_pages=chunk_max_pages,
        optimize_dpi=optimize_dpi,
    )

    chunk_records: list[tuple[Path, int, int, Path]] = []
    for chunk_path, start_page, end_page in chunks:
        existing_extract = chunks_extract_dir / chunk_path.stem
        if (existing_extract / "full.md").is_file():
            print(f"  [SKIP CHUNK] Already extracted: {chunk_path.name}")
            chunk_records.append((chunk_path, start_page, end_page, existing_extract))
            continue

        per_chunk_timeout = min(timeout_seconds, 600)
        max_chunk_attempts = 3
        extracted_list: list[Path] = []
        for attempt in range(1, max_chunk_attempts + 1):
            try:
                extracted_list = run_batch_and_download(
                    files=[chunk_path],
                    headers=headers,
                    model_version=model_version,
                    ocr_mode=ocr_mode,
                    enable_formula=enable_formula,
                    enable_table=enable_table,
                    language=language,
                    output_dir=chunks_extract_dir,
                    poll_interval=poll_interval,
                    timeout_seconds=per_chunk_timeout,
                    upload_attempts=upload_attempts,
                    forced_ocr=is_ocr,
                )
                if not extracted_list:
                    raise RuntimeError(f"Chunk parsing returned no output for {chunk_path.name}")
                break
            except (TimeoutError, requests.RequestException, RuntimeError) as exc:
                if attempt == max_chunk_attempts:
                    raise RuntimeError(
                        f"Chunk parsing failed for {chunk_path.name} after {max_chunk_attempts} attempts: {exc}"
                    ) from exc
                wait_s = min(30, 5 * attempt)
                print(
                    f"  [CHUNK RETRY] {chunk_path.name} attempt {attempt}/{max_chunk_attempts} failed "
                    f"({exc}); retrying in {wait_s}s..."
                )
                time.sleep(wait_s)
        chunk_records.append((chunk_path, start_page, end_page, extracted_list[0]))

    merged_dir = merge_chunk_outputs(pdf_path, chunk_records, output_dir)
    shutil.rmtree(cache_dir, ignore_errors=True)
    return merged_dir


def trim_non_conceptual_solutions(pdf_path: Path, temp_dir: Path) -> Path:
    """If a PDF has trailing solutions appended at the end, keep only Conceptual solutions.

    Saves a trimmed copy with the original filename inside temp_dir when non-conceptual
    solution pages are detected; otherwise returns pdf_path unchanged.
    """
    if pdf_path.suffix.lower() != ".pdf":
        return pdf_path

    doc = fitz.open(pdf_path)
    try:
        ex1_hits: list[tuple[int, float]] = []
        ex_other_hits: list[tuple[int, float]] = []
        ak_pages: list[int] = []
        sol_banner_hits: list[tuple[int, float]] = []

        for p_idx, page in enumerate(doc):
            txt = page.get_text()
            if re.search(r"ANSWER\s+KEY", txt, re.IGNORECASE):
                ak_pages.append(p_idx)
            for b in page.get_text("blocks"):
                btxt = re.sub(r"\s+", " ", b[4]).strip()
                if not btxt:
                    continue
                if re.search(r"EXERCISE[-\s]*I\b[^A-Za-z]*\(?\s*Conceptual", btxt, re.IGNORECASE):
                    ex1_hits.append((p_idx, float(b[1])))
                elif re.search(r"EXERCISE[-\s]*(?:II|III|IV)\b", btxt, re.IGNORECASE):
                    ex_other_hits.append((p_idx, float(b[1])))
                elif re.match(r"^(?:HINTS\s*&\s*EXPLANATIONS|SOLUTIONS|DETAILED\s+SOLUTIONS)\b", btxt, re.IGNORECASE):
                    sol_banner_hits.append((p_idx, float(b[1])))

        if not ak_pages:
            return pdf_path
        last_ak = ak_pages[-1]

        # Look for Conceptual solution section starting after (or on) the last Answer Key page
        sol_ex1 = next(((p, y) for p, y in ex1_hits if p > last_ak or (len(ex1_hits) > 1 and p >= last_ak)), None)
        if not sol_ex1 and sol_banner_hits:
            sol_banner = next(((p, y) for p, y in sol_banner_hits if p >= last_ak), None)
            if sol_banner:
                sol_ex1 = sol_banner
        if not sol_ex1:
            return pdf_path

        sol_start_pg, _ = sol_ex1
        # Find where non-conceptual solutions start AFTER sol_ex1
        next_other = next(
            ((p, y) for p, y in ex_other_hits if p > sol_start_pg or (p == sol_start_pg and y > sol_ex1[1] + 20)),
            None,
        )
        if not next_other:
            return pdf_path

        end_pg, end_y = next_other
        kept_last_pg = end_pg if end_y > 80 else (end_pg - 1)
        if kept_last_pg >= len(doc) - 1 and end_y <= 80:
            return pdf_path

        trimmed = fitz.open()
        try:
            # Keep all pages through the end of questions/answer keys + conceptual solutions
            # (skipping any gap pages between last_ak and sol_start_pg only if needed? No, keep 0..kept_last_pg)
            trimmed.insert_pdf(doc, from_page=0, to_page=kept_last_pg)
            if end_y > 80 and kept_last_pg == end_pg:
                last_page = trimmed[-1]
                last_page.set_cropbox(fitz.Rect(0, 0, last_page.rect.width, max(50.0, end_y - 4.0)))
            out_path = temp_dir / pdf_path.name
            trimmed.save(str(out_path), deflate=True, garbage=4)
            print(
                f"[TRIMMED] {pdf_path.name}: kept pages 1-{kept_last_pg + 1} of {len(doc)} "
                f"(skipped non-conceptual solutions)"
            )
            return out_path
        finally:
            trimmed.close()
    finally:
        doc.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse local PDFs/images using the MinerU v4 Cloud API."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="PDF/image files or directories containing files to parse.",
    )
    parser.add_argument(
        "--model-version",
        default="vlm",
        choices=["vlm", "pipeline", "MinerU-HTML"],
        help="MinerU extraction backend (default: vlm).",
    )
    parser.add_argument(
        "--ocr",
        default="auto",
        choices=["auto", "true", "false"],
        help="OCR mode: auto-detect scanned PDFs, force true, or force false (default: auto).",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Document language hint for MinerU (default: en).",
    )
    parser.add_argument(
        "--no-formula",
        action="store_true",
        help="Disable formula-to-LaTeX extraction.",
    )
    parser.add_argument(
        "--no-table",
        action="store_true",
        help="Disable table extraction.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "output"),
        help="Directory where ZIPs and extracted results are saved.",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=5,
        help="Seconds between status checks (default: 5).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Maximum polling timeout in seconds (default: 1800).",
    )
    parser.add_argument(
        "--upload-attempts",
        type=int,
        default=3,
        help="Full-file upload attempts before falling back to chunked upload (default: 3).",
    )
    parser.add_argument(
        "--no-chunk-fallback",
        action="store_true",
        help="Disable automatic PDF chunk splitting if full upload fails.",
    )
    parser.add_argument(
        "--chunk-max-mb",
        type=float,
        default=1.2,
        help="Target max size in MB per fallback PDF chunk (default: 1.2).",
    )
    parser.add_argument(
        "--chunk-max-pages",
        type=int,
        default=2,
        help="Maximum pages per fallback PDF chunk (default: 2).",
    )
    parser.add_argument(
        "--optimize-dpi",
        type=int,
        default=0,
        help="Optional DPI cap when re-encoding an oversized chunk; 0 disables DPI reduction (default: 0).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files whose extracted output directory already contains full.md.",
    )
    parser.add_argument(
        "--conceptual-solutions-only",
        action="store_true",
        help="Trim trailing non-conceptual solution pages from PDFs before uploading.",
    )
    parser.add_argument(
        "--per-file",
        action="store_true",
        help="Upload and extract files 1-by-1 instead of all in one batch (better for slow/unstable connections).",
    )
    parser.add_argument(
        "--prefer-chunks",
        action="store_true",
        help="In --per-file mode, start directly with resumable lossless PDF chunks instead of attempting full-file upload first.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    api_key = load_api_key(script_dir / ".env")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    output_dir = Path(args.output_dir)
    files = resolve_input_files(args.paths)
    if args.skip_existing:
        filtered = []
        for f in files:
            if (output_dir / f.stem / "full.md").is_file():
                print(f"[SKIP] Already extracted: {f.name}")
            else:
                filtered.append(f)
        files = filtered
        if not files:
            print("All target files are already extracted.")
            return 0

    print(f"Preparing {len(files)} file(s) with model_version={args.model_version}:")
    with tempfile.TemporaryDirectory(prefix="mineru_trim_") as trim_tmp:
        if args.conceptual_solutions_only:
            files = [trim_non_conceptual_solutions(f, Path(trim_tmp)) for f in files]

        if not args.per_file and not args.prefer_chunks:
            try:
                run_batch_and_download(
                    files=files,
                    headers=headers,
                    model_version=args.model_version,
                    ocr_mode=args.ocr,
                    enable_formula=not args.no_formula,
                    enable_table=not args.no_table,
                    language=args.language,
                    output_dir=output_dir,
                    poll_interval=args.poll_interval,
                    timeout_seconds=args.timeout,
                    upload_attempts=args.upload_attempts,
                )
                return 0
            except Exception as exc:
                if args.no_chunk_fallback:
                    raise
                print(f"\nFull-PDF batch upload failed ({exc}). Switching to per-file/chunked upload...")

        # Per-file mode (or fallback): upload each file individually, falling back to chunks per file.
        full_upload_unstable = bool(args.prefer_chunks)
        for file_path in files:
            if args.skip_existing and (output_dir / file_path.stem / "full.md").is_file():
                print(f"[SKIP] Already extracted: {file_path.name}")
                continue
            if not (full_upload_unstable and file_path.suffix.lower() == ".pdf" and not args.no_chunk_fallback):
                try:
                    run_batch_and_download(
                        files=[file_path],
                        headers=headers,
                        model_version=args.model_version,
                        ocr_mode=args.ocr,
                        enable_formula=not args.no_formula,
                        enable_table=not args.no_table,
                        language=args.language,
                        output_dir=output_dir,
                        poll_interval=args.poll_interval,
                        timeout_seconds=args.timeout,
                        upload_attempts=args.upload_attempts,
                    )
                    continue
                except Exception as exc:
                    if args.no_chunk_fallback or file_path.suffix.lower() != ".pdf":
                        raise
                    full_upload_unstable = True
                    print(f"\n[PER-FILE FALLBACK] {file_path.name} failed full upload ({exc}); using chunks...")

            process_pdf_in_chunks(
                pdf_path=file_path,
                headers=headers,
                model_version=args.model_version,
                ocr_mode=args.ocr,
                enable_formula=not args.no_formula,
                enable_table=not args.no_table,
                language=args.language,
                output_dir=output_dir,
                poll_interval=args.poll_interval,
                timeout_seconds=args.timeout,
                upload_attempts=max(4, args.upload_attempts),
                chunk_max_mb=args.chunk_max_mb,
                chunk_max_pages=args.chunk_max_pages,
                optimize_dpi=args.optimize_dpi,
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())
