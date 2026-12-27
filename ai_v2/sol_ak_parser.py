"""Pure-Python parser for Answer Key and Solutions PDFs (via MinerU content_list.json).

Handles all 3 real-world layouts:
1. Dedicated Answer Key PDF (HTML table or grid text like `1. (a)` / `1-b` / `Que. 1 2 3`).
2. Solutions PDF with an Answer Key table on page 1 (or any page).
3. Solutions PDF with NO Answer Key table — inline answer per solution like `1] a ...`,
   `1. (b) ...`, `Q.1 Ans: (c) ...`, or `Ans. (2)` inside the solution block.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

OPT_MAP = {
    "a": 0, "b": 1, "c": 2, "d": 3,
    "1": 0, "2": 1, "3": 2, "4": 3,
}

# Matches solution/question headers at the start of a line:
#   "1] a ..."   "1. (b) ..."   "1) c ..."   "Q.1 ..."   "Q1 ..."   "Sol. 1 ..."
SOL_HEADER_RE = re.compile(
    r"^\s*(?:(?:Q|Que|Question|Sol|Solution)\s*\.?\s*)?(\d{1,3})\s*[\].:)\-]\s*(.*)$",
    re.IGNORECASE,
)

# Leading inline answer immediately after header, e.g. "(a)", "a", "[b]", "Ans: (2)", "a)"
LEADING_ANS_RE = re.compile(
    r"^\s*(?:(?:ans(?:wer)?|correct(?:\s+opt(?:ion)?)?)\s*[:.\-]?\s*)?"
    r"[\(\[]?\s*([a-d1-4])\s*[\)\]]?(?=\s|$|[,.:;\-])",
    re.IGNORECASE,
)

# Inline "Ans: (a)" / "Answer: 2" / "Correct Option: (c)" anywhere inside a solution block
INLINE_ANS_RE = re.compile(
    r"(?:ans(?:wer)?|correct(?:\s+opt(?:ion)?)?)\s*[:.\-]\s*[\(\[]?\s*([a-d1-4])\s*[\)\]]?(?=\s|$|[,.:;])",
    re.IGNORECASE,
)

# Answer key pairs in plain text: "1. (a)", "1-b", "1] c", "1) 2"
AK_PAIR_RE = re.compile(
    r"(?:^|[\s,;|])(\d{1,3})\s*[\].:)\-]\s*[\(\[]?\s*([a-d1-4])\s*[\)\]]?(?=$|[\s,;|])",
    re.IGNORECASE,
)

TD_TH_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
TR_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")


def _to_opt_idx(token: str) -> int | None:
    s = (token or "").strip().lower().strip("().[]")
    return OPT_MAP.get(s)


def _strip_tags(s: str) -> str:
    return TAG_RE.sub("", s or "").strip()


def _parse_ak_from_html_table(table_html: str) -> dict[int, int]:
    """Parse horizontal (`Que. 1 2 3 / Ans. a b c`) or vertical (`1 | a | 2 | b`) AK tables."""
    ak: dict[int, int] = {}
    rows: list[list[str]] = []
    for rm in TR_RE.finditer(table_html or ""):
        cells = [_strip_tags(cm.group(1)) for cm in TD_TH_RE.finditer(rm.group(1))]
        if cells:
            rows.append(cells)
    if not rows:
        return ak

    # 1. Horizontal paired rows: row[i] has numbers, row[i+1] has a-d/1-4
    for i in range(len(rows) - 1):
        r_num = rows[i]
        r_ans = rows[i + 1]
        if len(r_num) != len(r_ans):
            continue
        pairs: dict[int, int] = {}
        for c1, c2 in zip(r_num, r_ans):
            if c1.isdigit():
                qn = int(c1)
                ci = _to_opt_idx(c2)
                if 1 <= qn <= 500 and ci is not None:
                    pairs[qn] = ci
        if len(pairs) >= 2:
            ak.update(pairs)

    # 2. Same-row horizontal pairs: `1 | (a) | 2 | (b)`
    for r in rows:
        for j in range(0, len(r) - 1, 2):
            c1, c2 = r[j], r[j + 1]
            if c1.isdigit():
                qn = int(c1)
                ci = _to_opt_idx(c2)
                if 1 <= qn <= 500 and ci is not None:
                    ak.setdefault(qn, ci)
    return ak


def _load_mineru_blocks(ocr_dir: Path | None) -> tuple[list[dict[str, Any]], Path | None]:
    if ocr_dir is None or not ocr_dir.is_dir():
        return [], None
    cl_files = sorted(ocr_dir.glob("*_content_list.json"))
    if not cl_files:
        return [], None
    try:
        blocks = json.loads(cl_files[0].read_text(encoding="utf-8"))
        return (blocks if isinstance(blocks, list) else []), cl_files[0].parent
    except (OSError, json.JSONDecodeError):
        return [], None


def parse_answer_key_from_mineru(ocr_dir: Path | None) -> dict[int, int]:
    """Extract `{q_num: 0..3}` from a dedicated Answer Key PDF's MinerU output."""
    blocks, _base = _load_mineru_blocks(ocr_dir)
    ak: dict[int, int] = {}
    for b in blocks:
        bt = b.get("type")
        if bt == "table":
            ak.update(_parse_ak_from_html_table(str(b.get("table_body") or "")))
        elif bt == "text":
            txt = str(b.get("text") or "").strip()
            for m in AK_PAIR_RE.finditer(txt):
                qn = int(m.group(1))
                ci = _to_opt_idx(m.group(2))
                if 1 <= qn <= 500 and ci is not None:
                    ak.setdefault(qn, ci)
    return ak


def parse_solutions_from_mineru(
    ocr_dir: Path | None,
) -> tuple[dict[int, int], dict[int, str], dict[int, str]]:
    """Extract `(ak_map, sol_text_map, sol_img_map)` from a Solutions PDF's MinerU output.

    Supports:
    - Answer Key table on page 1 (or any page)
    - Per-question inline answers like `1] a ...`, `1. (b) ...`, `Q.1 Ans: (c) ...`
    - Solution images linked to the active question number
    """
    blocks, base_dir = _load_mineru_blocks(ocr_dir)
    if not blocks:
        return {}, {}, {}

    ak_from_table: dict[int, int] = {}
    ak_from_inline: dict[int, int] = {}
    sol_lines: dict[int, list[str]] = {}
    sol_imgs: dict[int, str] = {}
    cur_q: int | None = None

    for b in blocks:
        bt = b.get("type")
        if bt == "table":
            tb = str(b.get("table_body") or "")
            parsed_tbl = _parse_ak_from_html_table(tb)
            if len(parsed_tbl) >= 3:
                ak_from_table.update(parsed_tbl)
            elif cur_q is not None and tb.strip():
                sol_lines.setdefault(cur_q, []).append(tb.strip())
            continue

        if bt == "image":
            if cur_q is not None and cur_q not in sol_imgs and base_dir is not None:
                rel = str(b.get("img_path") or "").strip()
                if rel:
                    cand = (base_dir / rel).resolve()
                    if cand.is_file():
                        sol_imgs[cur_q] = str(cand)
            continue

        if bt not in ("text", "equation"):
            continue
        raw_txt = str(b.get("text") or "").strip()
        if not raw_txt:
            continue

        # Skip lone heading lines like "ANSWER KEY" or "HINTS & SOLUTIONS"
        if re.match(r"^\s*(?:answer\s+keys?|hints?\s*(?:&|and)?\s*solutions?|solutions?)\s*$", raw_txt, re.IGNORECASE):
            continue

        # Check if this text block is a compact Answer Key grid (e.g. "1. (a) 2. (b) 3. (c)...")
        ak_hits = AK_PAIR_RE.findall(raw_txt)
        if len(ak_hits) >= 4 and len(raw_txt) < 40 * len(ak_hits):
            for q_s, a_s in ak_hits:
                qn = int(q_s)
                ci = _to_opt_idx(a_s)
                if 1 <= qn <= 500 and ci is not None:
                    ak_from_table.setdefault(qn, ci)
            continue

        for line in raw_txt.splitlines():
            ln = line.strip()
            if not ln:
                continue
            hm = SOL_HEADER_RE.match(ln)
            if hm:
                cand_q = int(hm.group(1))
                rest = hm.group(2).strip()
                if 1 <= cand_q <= 500:
                    cur_q = cand_q
                    sol_lines.setdefault(cur_q, [])
                    # Check leading inline answer right after `1]`, `1.`, `Q.1`
                    lm = LEADING_ANS_RE.match(rest)
                    if lm:
                        ci = _to_opt_idx(lm.group(1))
                        if ci is not None and cur_q not in ak_from_inline:
                            ak_from_inline[cur_q] = ci
                        rest_after = rest[lm.end() :].lstrip(" ,.:;-)")
                        if rest_after:
                            sol_lines[cur_q].append(rest_after)
                    elif rest:
                        sol_lines[cur_q].append(rest)
                    continue

            if cur_q is not None:
                sol_lines.setdefault(cur_q, []).append(ln)
                if cur_q not in ak_from_inline:
                    im = INLINE_ANS_RE.search(ln)
                    if im:
                        ci = _to_opt_idx(im.group(1))
                        if ci is not None:
                            ak_from_inline[cur_q] = ci

    # Table AK takes precedence over inline solution AK
    merged_ak = dict(ak_from_inline)
    merged_ak.update(ak_from_table)

    sol_text_map: dict[int, str] = {}
    for qn, ls in sol_lines.items():
        joined = "<br>".join(x for x in ls if x.strip()).strip()
        if joined:
            sol_text_map[qn] = joined
    return merged_ak, sol_text_map, sol_imgs


def parse_answer_key_from_image(image_path: Path, router: Any) -> dict[int, int]:
    """Extract `{q_num: 0..3}` from an Answer Key image using a single Gemini Vision call."""
    if router is None or not image_path.is_file():
        return {}
    prompt = (
        "Read the ENTIRE Answer Key in this image carefully.\n"
        "Map every question number to 0-based index: a/1→0, b/2→1, c/3→2, d/4→3.\n"
        "Return STRICT JSON ONLY:\n"
        '{"ak": {"1": 0, "2": 1, "3": 2}}'
    )
    try:
        raw = router.generate_json(prompt, [image_path], tier="strong", label="ak_image", max_tokens=4096)
    except Exception:
        return {}
    ak: dict[int, int] = {}
    src = raw.get("ak") if isinstance(raw, dict) and isinstance(raw.get("ak"), dict) else (raw if isinstance(raw, dict) else {})
    for k, v in src.items():
        if not str(k).strip().isdigit():
            continue
        qn = int(str(k).strip())
        if isinstance(v, int) and 0 <= v <= 3:
            ak[qn] = v
        else:
            ci = _to_opt_idx(str(v))
            if ci is not None:
                ak[qn] = ci
    return ak


def merge_ak_and_solutions_into_quizzy(
    quizzy_json: dict[str, Any],
    ak_from_ak_pdf: dict[int, int] | None,
    ak_from_sol_pdf: dict[int, int] | None,
    sol_text_map: dict[int, str] | None,
    sol_img_map: dict[int, str] | None,
    out_dir: Path,
) -> tuple[int, int]:
    """Apply Answer Key & Solutions onto `quizzy_json` in place.

    Priority for `correct`: AK PDF > existing AK from Question Paper > AK from Solutions PDF.
    Returns (answers_applied, solutions_applied).
    """
    imgs_dir = out_dir / "images"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    ans_applied = 0
    sol_applied = 0

    for ch in quizzy_json.get("chapters") or []:
        for t in ch.get("topics") or []:
            for q in t.get("questions") or []:
                qn = int(q.get("originalNumber") or 0)
                if qn <= 0:
                    continue

                if ak_from_ak_pdf and qn in ak_from_ak_pdf:
                    q["correct"] = int(ak_from_ak_pdf[qn])
                    ans_applied += 1
                elif q.get("correct") not in (0, 1, 2, 3) and ak_from_sol_pdf and qn in ak_from_sol_pdf:
                    q["correct"] = int(ak_from_sol_pdf[qn])
                    ans_applied += 1

                if sol_text_map and qn in sol_text_map and not (q.get("explanation") or "").strip():
                    q["explanation"] = sol_text_map[qn]
                    sol_applied += 1

                if sol_img_map and qn in sol_img_map and not q.get("explanation_image"):
                    src = Path(sol_img_map[qn])
                    if src.is_file():
                        dest_name = f"sol_q{qn:03d}{src.suffix.lower() or '.jpg'}"
                        shutil.copy2(src, imgs_dir / dest_name)
                        q["explanation_image"] = f"images/{dest_name}"
                        if not (q.get("explanation") or "").strip():
                            sol_applied += 1

    return ans_applied, sol_applied
