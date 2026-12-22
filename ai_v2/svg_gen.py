"""Strict-validated SVG generator for diagrams tagged k='svg' (falls back to 300-DPI PNG crop)."""

from __future__ import annotations

import base64
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from ai_v2.router import MultiProviderRouter


def is_valid_svg(svg_text: str) -> bool:
    s = (svg_text or "").strip()
    if "<svg" not in s or "</svg>" not in s:
        return False
    start = s.find("<svg")
    end = s.rfind("</svg>") + 6
    snippet = s[start:end]
    try:
        root = ET.fromstring(snippet)
    except ET.ParseError:
        return False
    return root.tag.endswith("svg")


def _extract_svg_fragment(svg_text: str) -> str:
    s = (svg_text or "").strip()
    start = s.find("<svg")
    end = s.rfind("</svg>") + 6
    if start == -1 or end <= start:
        return ""
    frag = s[start:end]
    if "xmlns=" not in frag[:160]:
        frag = frag.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    return frag


def svg_to_data_uri(svg_text: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg_text.encode("utf-8")).decode("ascii")


def generate_svgs_for_items(
    router: MultiProviderRouter,
    svg_tasks: list[dict[str, Any]],
    batch_size: int = 4,
) -> tuple[dict[str, str], int, int]:
    """Generate clean vector SVGs from cropped 300-DPI PNGs.

    Each task dict must have: `id`, `png_path` (Path), `context` (short str).
    Returns: (id -> data_uri_svg, converted_count, fallback_png_count).
    """
    result_uris: dict[str, str] = {}
    converted = 0
    fallbacks = 0
    if not svg_tasks:
        return result_uris, converted, fallbacks

    for i in range(0, len(svg_tasks), max(1, batch_size)):
        batch = svg_tasks[i : i + max(1, batch_size)]
        img_paths = [t["png_path"] for t in batch]
        desc_lines = [
            f"- idx={idx} id={t['id']}: {t.get('context', 'diagram')[:140]}"
            for idx, t in enumerate(batch)
        ]
        prompt = (
            "Convert each attached cropped textbook diagram/graph/branched-formula image into a "
            "clean, publication-grade standalone inline SVG that reproduces it EXACTLY.\n\n"
            "Attached images in order:\n" + "\n".join(desc_lines) + "\n\n"
            "Rules:\n"
            "1. Use `<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 W H\" width=\"W\" height=\"H\" "
            "style=\"background:#fff;font-family:Arial,Helvetica,sans-serif\">` with a white `<rect>` background.\n"
            "2. Preserve EVERY axis label, tick number, arrow, dashed drop-line, hatched region, angle, "
            "point name, bond order (single/double/triple), and subscript accurately.\n"
            "3. For 2D inclined planes / wedges with blocks, wrap the block and its parallel/normal arrows (N, friction f, applied F) inside `<g transform=\"rotate(ANGLE CX CY)\">...</g>` instead of calculating tilted coordinates manually — keep vertical arrows like `mg` outside the rotated group.\n"
            "4. Keep strokes crisp (`#111827`, stroke-width `1.5–2.2`), valid strict XML (escape `&`, `<`, `>`).\n"
            "5. If an image is actually too complex/illustrated to draw accurately as clean SVG, return `\"\"` for its `svg` value so the 300-DPI crop is kept instead.\n\n"
            "Return STRICT JSON ONLY:\n"
            '{"svgs": {"<id>": "<svg ...>...</svg>"}}'
        )
        try:
            raw = router.generate_json(
                prompt,
                img_paths,
                tier="strong",
                label=f"svg_batch_{i // batch_size + 1}",
                max_tokens=8192,
            )
            svg_map = raw.get("svgs") or {}
        except Exception:
            svg_map = {}

        for t in batch:
            tid = t["id"]
            cand = str(svg_map.get(tid) or "").strip()
            if cand and is_valid_svg(cand):
                result_uris[tid] = svg_to_data_uri(_extract_svg_fragment(cand))
                converted += 1
            else:
                fallbacks += 1

    return result_uris, converted, fallbacks
