"""Deterministic MinerU -> Draft Quizzy JSON builder and v3 patch-diff applier."""

from __future__ import annotations

import base64
import json
import re
import uuid
from pathlib import Path
from typing import Any

UUID_NS = uuid.UUID("7f3b9a10-3d84-4a9c-9a51-5d91b8f0a214")

_NOISE_HEADER_RE = re.compile(
    r"^(?:allen|akash|aakash|resonance|motion|pw|physics\s*wallah|career\s*institute|pre[-\s]*medical|"
    r"page\s*\d+|target\s*:|nurture|enthusiast|leader|achiever|exercise[-\s]*[ivx0-9]*\s*$|"
    r"copyright|all\s*rights\s*reserved|\d+\s*$)",
    re.IGNORECASE,
)
_STOP_SECTION_RE = re.compile(
    r"^\s*(?:#+\s*)?(?:answer\s*key|answers?\s*$|hints?\s*&\s*explanations?|detailed\s+solutions?|solutions?\s*$)",
    re.IGNORECASE,
)
_Q_START_RE = re.compile(r"^\s*(?:Q\.?\s*)?(\d{1,3})\s*[.)]\s+(.*)$", re.DOTALL)
_OPT_INLINE_RE = re.compile(
    r"(?:^|[\s\n])(?:\(([a-dA-D1-4])\)|([a-dA-D1-4])\))\s+"
)
_OPT_MAP = {"a": 0, "b": 1, "c": 2, "d": 3, "1": 0, "2": 1, "3": 2, "4": 3}


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return s or "chapter"


def _strip_tags(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").strip()


def _is_noise_line(text: str) -> bool:
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t or len(t) <= 1:
        return True
    if _NOISE_HEADER_RE.match(t):
        return True
    if "www." in t.lower() or ".ac.in" in t.lower() or ".com" in t.lower() and len(t) < 60:
        return True
    return False


def _is_topic_heading(block: dict[str, Any], text: str) -> bool:
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t or _is_noise_line(t):
        return False
    if _Q_START_RE.match(t):
        return False
    if re.match(r"^\s*\([a-dA-D1-4]\)", t):
        return False
    if len(t) > 90:
        return False
    if t.endswith((".", "?", ";", ",")):
        return False
    level = block.get("text_level")
    if isinstance(level, int) and level > 0:
        return True
    # Uppercase short headings (e.g. "SIMPLE HARMONIC MOTION")
    letters = [c for c in t if c.isalpha()]
    if len(letters) >= 4 and sum(c.isupper() for c in letters) / len(letters) >= 0.85:
        return True
    return False


def _split_question_and_options(text: str) -> tuple[str, list[str]]:
    """Split a combined question block into (stem, options[0..4])."""
    if not text:
        return "", []
    matches = list(_OPT_INLINE_RE.finditer(text))
    if not matches:
        return text.strip(), []

    # Find the last ordered sequence starting with (a)/(1)
    start_idx = None
    for i, m in enumerate(matches):
        lbl = (m.group(1) or m.group(2) or "").lower()
        if lbl in ("a", "1"):
            found = {_OPT_MAP[lbl]}
            for j in range(i + 1, len(matches)):
                lbl2 = (matches[j].group(1) or matches[j].group(2) or "").lower()
                if lbl2 in _OPT_MAP:
                    found.add(_OPT_MAP[lbl2])
            if len(found) >= 2:
                start_idx = i
                if len(found) == 4:
                    break
    if start_idx is None:
        return text.strip(), []

    chosen = matches[start_idx:]
    # Keep first occurrence of each option index in increasing order
    ordered: list[tuple[int, int, int]] = []
    seen: set[int] = set()
    for m in chosen:
        lbl = (m.group(1) or m.group(2) or "").lower()
        idx = _OPT_MAP.get(lbl)
        if idx is None or idx in seen:
            continue
        if ordered and idx < ordered[-1][0]:
            break
        seen.add(idx)
        ordered.append((idx, m.start(), m.end()))
    if len(ordered) < 2:
        return text.strip(), []

    stem = text[: ordered[0][1]].strip()
    opts = ["", "", "", ""]
    for pos, (oidx, _ms, me) in enumerate(ordered):
        end_pos = ordered[pos + 1][1] if pos + 1 < len(ordered) else len(text)
        opts[oidx] = text[me:end_pos].strip()
    return stem, opts


def parse_mineru_to_draft(
    raw_cl: Any,
    chapter_title: str,
    ak_map: dict[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Convert MinerU content_list JSON into a clean draft list of question dicts.
    Returns items with keys: n, t, q, o, a, image_url, images, page_idx."""
    if not isinstance(raw_cl, list):
        return []
    ak = ak_map or {}
    qs: list[dict[str, Any]] = []
    cur_topic = chapter_title.strip() or "General"
    cur_q: dict[str, Any] | None = None
    cur_buf: list[str] = []
    cur_imgs: list[str] = []
    cur_page: int = 1
    seen_q_nums: set[int] = set()

    def _flush() -> None:
        nonlocal cur_q, cur_buf, cur_imgs
        if cur_q is None:
            cur_buf = []
            cur_imgs = []
            return
        combined = "\n".join(p for p in cur_buf if p.strip()).strip()
        stem, opts = _split_question_and_options(combined)
        while len(opts) < 4:
            opts.append("")
        cur_q["q"] = stem
        cur_q["o"] = opts[:4]
        if cur_imgs:
            cur_q["image_url"] = cur_imgs[0]
            cur_q["images"] = cur_imgs if len(cur_imgs) > 1 else None
        else:
            cur_q["image_url"] = None
            cur_q["images"] = None
        cur_q["a"] = ak.get(cur_q["n"], cur_q.get("a"))
        qs.append(cur_q)
        seen_q_nums.add(cur_q["n"])
        cur_q = None
        cur_buf = []
        cur_imgs = []

    for block in raw_cl:
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "").lower()
        pidx = block.get("page_idx")
        page_1 = (pidx + 1) if isinstance(pidx, int) else cur_page
        cur_page = page_1

        if btype == "text":
            raw_txt = str(block.get("text") or "").strip()
            if not raw_txt or _is_noise_line(raw_txt):
                continue
            if _STOP_SECTION_RE.match(raw_txt) and qs:
                _flush()
                break
            m = _Q_START_RE.match(raw_txt)
            if m:
                qnum = int(m.group(1))
                # Guard against weird jumps or duplicate header numbers
                if qnum > 0 and qnum not in seen_q_nums:
                    _flush()
                    cur_q = {
                        "n": qnum,
                        "t": cur_topic,
                        "q": "",
                        "o": ["", "", "", ""],
                        "a": ak.get(qnum),
                        "image_url": None,
                        "images": None,
                        "page": page_1,
                    }
                    rest = m.group(2).strip()
                    if rest:
                        cur_buf.append(rest)
                    continue
            if _is_topic_heading(block, raw_txt):
                # Only update topic if it's clearly a new section heading
                if cur_q is None or len(cur_buf) > 0:
                    _flush()
                    cur_topic = re.sub(r"\s+", " ", raw_txt).strip(" :–-")
                    continue
            if cur_q is not None:
                cur_buf.append(raw_txt)
        elif btype == "table":
            html_body = str(block.get("table_body") or block.get("html") or "").strip()
            if not html_body:
                continue
            if cur_q is not None:
                cur_buf.append(html_body)
        elif btype in ("image", "chart", "figure"):
            img_path = str(block.get("img_path") or "").strip()
            if not img_path:
                continue
            norm_img = img_path if img_path.startswith("images/") else f"images/{Path(img_path).name}"
            if cur_q is not None and norm_img not in cur_imgs:
                cur_imgs.append(norm_img)

    _flush()
    qs.sort(key=lambda x: int(x.get("n") or 0))
    return qs


def collect_topics(qs: list[dict[str, Any]]) -> list[str]:
    """Return ordered unique topic names."""
    seen: set[str] = set()
    out: list[str] = []
    for q in qs:
        t = str(q.get("t") or "").strip()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def build_draft_payload(
    chapter_title: str,
    qs: list[dict[str, Any]],
    ak_map: dict[int, int] | None = None,
    instructions: str = "",
    output_mode: str = "quizzy",
    chunk_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the clean v3 draft JSON payload sent to Gemini for proofreading."""
    topics = collect_topics(qs)
    payload: dict[str, Any] = {}
    if instructions:
        payload["instructions"] = instructions
    if chunk_info:
        payload["chunk_info"] = chunk_info
    payload.update(
        {
            "format": "minerunet_v3_draft",
            "output_mode": output_mode,
            "chapter": chapter_title,
            "question_count": len(qs),
            "topic_count": len(topics),
            "topics": topics,
            "ak": {str(k): int(v) for k, v in sorted((ak_map or {}).items()) if v in (0, 1, 2, 3)},
            "qs": qs,
        }
    )
    return payload


def parse_patch_box(text: str) -> dict[str, Any]:
    """Parse a single copy-pasted v3 patch box (raw JSON or ```json ... ``` fenced block)."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Empty text.")
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL | re.IGNORECASE)
    if m:
        raw = m.group(1).strip()
    data = json.loads(raw)
    if isinstance(data, list):
        return {"chunk": 1, "box": 1, "patches": data}
    if isinstance(data, dict) and isinstance(data.get("patches"), list):
        return data
    raise ValueError("Expected JSON with a `patches` array.")


def _svg_to_data_uri(svg_text: str) -> str:
    raw = (svg_text or "").strip()
    b64 = base64.b64encode(raw.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def _replace_with_occurrence(text: str, find: str, repl: str, occurrence: int | None) -> tuple[str | None, str]:
    """Replace `find` with `repl` safely.
    Returns (new_text, status_msg). Returns (None, reason) if ambiguous or not found."""
    if not find:
        return None, "empty `find` string"
    count = text.count(find)
    if count == 0:
        return None, f"`find` not found: {find[:60]!r}"
    if count == 1:
        return text.replace(find, repl, 1), "ok"
    if isinstance(occurrence, int) and 1 <= occurrence <= count:
        idx = -1
        start = 0
        for _ in range(occurrence):
            idx = text.find(find, start)
            if idx < 0:
                break
            start = idx + len(find)
        if idx >= 0:
            return text[:idx] + repl + text[idx + len(find) :], "ok"
    return None, f"ambiguous (`find` matched {count} times without valid `occurrence`)"


def _attach_image_to_q(q_obj: dict[str, Any], img_val: str, target: str = "question", opt_idx: int | None = None) -> None:
    if target == "option" and isinstance(opt_idx, int) and 0 <= opt_idx < 4:
        oi = list(q_obj.get("optionImages") or [None, None, None, None])
        while len(oi) < 4:
            oi.append(None)
        oi[opt_idx] = img_val
        q_obj["optionImages"] = oi
        return
    cur_list: list[str] = []
    if q_obj.get("images") and isinstance(q_obj["images"], list):
        cur_list = [str(x) for x in q_obj["images"] if x]
    elif q_obj.get("image_url"):
        cur_list = [str(q_obj["image_url"])]
    if img_val not in cur_list:
        cur_list.append(img_val)
    q_obj["image_url"] = cur_list[0]
    q_obj["images"] = cur_list if len(cur_list) > 1 else None


def _remove_image_from_q(q_obj: dict[str, Any], img_val: str) -> bool:
    changed = False
    cur_list: list[str] = []
    if q_obj.get("images") and isinstance(q_obj["images"], list):
        cur_list = [str(x) for x in q_obj["images"] if x]
    elif q_obj.get("image_url"):
        cur_list = [str(q_obj["image_url"])]
    new_list = [x for x in cur_list if x != img_val and Path(x).name != Path(img_val).name]
    if len(new_list) != len(cur_list):
        changed = True
        q_obj["image_url"] = new_list[0] if new_list else None
        q_obj["images"] = new_list if len(new_list) > 1 else None
    return changed


def apply_v3_patches(
    draft_qs: list[dict[str, Any]],
    patches: list[dict[str, Any]],
    ak_map: dict[int, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[int, int], dict[str, Any]]:
    """Apply all v3 patch operations deterministically to draft_qs.
    Returns (updated_qs, updated_ak, audit)."""
    by_q: dict[int, dict[str, Any]] = {}
    for q in draft_qs:
        try:
            qn = int(q.get("n") or q.get("originalNumber") or 0)
        except (TypeError, ValueError):
            continue
        if qn > 0:
            copy_q = dict(q)
            copy_q["n"] = qn
            opts = list(copy_q.get("o") or copy_q.get("options") or ["", "", "", ""])
            while len(opts) < 4:
                opts.append("")
            copy_q["o"] = opts[:4]
            by_q[qn] = copy_q

    ak: dict[int, int] = {int(k): int(v) for k, v in (ak_map or {}).items() if str(k).isdigit() and v in (0, 1, 2, 3)}
    applied: list[str] = []
    skipped: list[str] = []
    svg_parts: dict[tuple[int, str, int | None], dict[str, Any]] = {}

    for p in patches:
        if not isinstance(p, dict):
            continue
        op = str(p.get("op") or "").strip().lower()
        qnum = p.get("q")
        try:
            qn = int(qnum) if qnum is not None else 0
        except (TypeError, ValueError):
            qn = 0

        if op == "rename_topic":
            old_t = str(p.get("old") or p.get("find") or "").strip()
            new_t = str(p.get("new") or p.get("replace") or p.get("value") or "").strip()
            if not old_t or not new_t:
                skipped.append(f"rename_topic: missing old/new ({p})")
                continue
            count = 0
            target_qs = p.get("qs") if isinstance(p.get("qs"), list) else None
            target_set = {int(x) for x in target_qs if str(x).isdigit()} if target_qs else None
            for k, q_obj in by_q.items():
                if target_set is not None and k not in target_set:
                    continue
                if str(q_obj.get("t") or "").strip().lower() == old_t.lower():
                    q_obj["t"] = new_t
                    count += 1
            if count:
                applied.append(f"Topics: renamed '{old_t}' → '{new_t}' ({count} Qs)")
            else:
                skipped.append(f"rename_topic: no questions matched '{old_t}'")
            continue

        if op == "add_missing":
            data = p.get("data")
            if not isinstance(data, dict):
                skipped.append(f"Q{qn}: add_missing missing `data`")
                continue
            n_val = int(data.get("n") or data.get("originalNumber") or qn or 0)
            if n_val <= 0:
                skipped.append("add_missing: invalid question number")
                continue
            opts = list(data.get("o") or data.get("options") or ["", "", "", ""])
            while len(opts) < 4:
                opts.append("")
            corr = data.get("a", data.get("correct"))
            by_q[n_val] = {
                "n": n_val,
                "t": str(data.get("t") or data.get("topic") or "").strip() or "General",
                "q": str(data.get("q") or data.get("question") or ""),
                "o": opts[:4],
                "a": corr if corr in (0, 1, 2, 3) else ak.get(n_val),
                "image_url": data.get("image_url"),
                "images": data.get("images"),
                "optionImages": data.get("optionImages"),
                "explanation": str(data.get("explanation") or ""),
            }
            if corr in (0, 1, 2, 3):
                ak[n_val] = int(corr)
            applied.append(f"Q{n_val}: added missing question")
            continue

        if op == "delete_question":
            if qn in by_q:
                del by_q[qn]
                ak.pop(qn, None)
                applied.append(f"Q{qn}: deleted")
            else:
                skipped.append(f"Q{qn}: delete_question not found")
            continue

        q_obj = by_q.get(qn)
        if q_obj is None:
            skipped.append(f"Q{qn}: question not found for op={op}")
            continue

        if op == "replace":
            field = str(p.get("field") or "question").strip().lower()
            find = str(p.get("find") or "")
            repl = str(p.get("replace") or "")
            occ = p.get("occurrence")
            if field in ("question", "q", "stem"):
                new_val, st = _replace_with_occurrence(str(q_obj.get("q") or ""), find, repl, occ)
                if new_val is not None:
                    q_obj["q"] = new_val
                    applied.append(f"Q{qn}: stem replace")
                else:
                    skipped.append(f"Q{qn}: stem replace skipped — {st}")
            elif field in ("option", "o", "opt"):
                idx = int(p.get("idx", -1))
                if not (0 <= idx < 4):
                    skipped.append(f"Q{qn}: invalid option idx={idx}")
                    continue
                new_val, st = _replace_with_occurrence(str(q_obj["o"][idx] or ""), find, repl, occ)
                if new_val is not None:
                    q_obj["o"][idx] = new_val
                    applied.append(f"Q{qn}: option {idx} replace")
                else:
                    skipped.append(f"Q{qn}: option {idx} replace skipped — {st}")
            elif field in ("topic", "t"):
                new_val, st = _replace_with_occurrence(str(q_obj.get("t") or ""), find, repl, occ)
                if new_val is not None:
                    q_obj["t"] = new_val
                    applied.append(f"Q{qn}: topic replace")
                else:
                    skipped.append(f"Q{qn}: topic replace skipped — {st}")
            elif field in ("explanation", "exp"):
                new_val, st = _replace_with_occurrence(str(q_obj.get("explanation") or ""), find, repl, occ)
                if new_val is not None:
                    q_obj["explanation"] = new_val
                    applied.append(f"Q{qn}: explanation replace")
                else:
                    skipped.append(f"Q{qn}: explanation replace skipped — {st}")
            else:
                skipped.append(f"Q{qn}: unknown replace field '{field}'")

        elif op == "set_question":
            q_obj["q"] = str(p.get("value") or "")
            applied.append(f"Q{qn}: set_question")

        elif op == "set_option":
            idx = int(p.get("idx", -1))
            if 0 <= idx < 4:
                q_obj["o"][idx] = str(p.get("value") or "")
                applied.append(f"Q{qn}: set_option {idx}")
            else:
                skipped.append(f"Q{qn}: invalid option idx={idx}")

        elif op == "set_options":
            opts = p.get("options") or p.get("value")
            if isinstance(opts, list) and len(opts) >= 2:
                norm = [str(x) for x in opts[:4]]
                while len(norm) < 4:
                    norm.append("")
                q_obj["o"] = norm
                applied.append(f"Q{qn}: set_options")
            else:
                skipped.append(f"Q{qn}: set_options invalid list")

        elif op == "set_topic":
            val = str(p.get("value") or "").strip()
            if val:
                q_obj["t"] = val
                applied.append(f"Q{qn}: topic → '{val}'")
            else:
                skipped.append(f"Q{qn}: empty set_topic")

        elif op == "set_correct":
            val = p.get("value")
            if isinstance(val, str) and val.strip().lower() in _OPT_MAP:
                val = _OPT_MAP[val.strip().lower()]
            if val in (0, 1, 2, 3):
                q_obj["a"] = int(val)
                ak[qn] = int(val)
                applied.append(f"Q{qn}: answer → {val}")
            else:
                skipped.append(f"Q{qn}: invalid set_correct={val}")

        elif op == "set_table":
            ttype = str(p.get("table_type") or "stem_table").strip().lower()
            html_tbl = str(p.get("html") or "").strip()
            if ttype == "per_option_table":
                opts = p.get("options")
                if isinstance(opts, list) and len(opts) >= 4:
                    q_obj["o"] = [str(x) for x in opts[:4]]
                    applied.append(f"Q{qn}: set per_option_table")
                else:
                    skipped.append(f"Q{qn}: per_option_table needs 4 options")
            elif ttype == "option_matrix":
                if not html_tbl:
                    skipped.append(f"Q{qn}: option_matrix missing html")
                    continue
                stem_base = re.sub(r"<table\b.*?</table>", "", str(q_obj.get("q") or ""), flags=re.DOTALL | re.IGNORECASE).strip()
                q_obj["q"] = f"{stem_base}\n{html_tbl}".strip() if stem_base else html_tbl
                opts = p.get("options")
                if isinstance(opts, list) and len(opts) == 4:
                    q_obj["o"] = [str(x) for x in opts]
                else:
                    q_obj["o"] = ["A", "B", "C", "D"]
                applied.append(f"Q{qn}: set option_matrix (table at end)")
            else:
                if not html_tbl:
                    skipped.append(f"Q{qn}: stem_table missing html")
                    continue
                cur_q_txt = str(q_obj.get("q") or "")
                if re.search(r"<table\b.*?</table>", cur_q_txt, flags=re.DOTALL | re.IGNORECASE):
                    q_obj["q"] = re.sub(r"<table\b.*?</table>", html_tbl, cur_q_txt, count=1, flags=re.DOTALL | re.IGNORECASE)
                else:
                    q_obj["q"] = f"{cur_q_txt}\n{html_tbl}".strip()
                if isinstance(p.get("options"), list) and len(p["options"]) == 4:
                    q_obj["o"] = [str(x) for x in p["options"]]
                applied.append(f"Q{qn}: set stem_table")

        elif op in ("image", "image_check"):
            action = str(p.get("action") or "").strip().lower()
            img_ref = str(p.get("image") or "").strip()
            target = str(p.get("target") or "question").strip().lower()
            opt_idx = p.get("idx")
            if isinstance(opt_idx, str) and opt_idx.isdigit():
                opt_idx = int(opt_idx)

            if action == "keep_image":
                applied.append(f"Q{qn}: keep_image verified")
            elif action == "attach" and img_ref:
                _attach_image_to_q(q_obj, img_ref, target=target, opt_idx=opt_idx)
                applied.append(f"Q{qn}: attached {img_ref}")
            elif action == "remove" and img_ref:
                if _remove_image_from_q(q_obj, img_ref):
                    applied.append(f"Q{qn}: removed {img_ref}")
                else:
                    skipped.append(f"Q{qn}: image {img_ref} not found to remove")
            elif action == "move" and img_ref:
                from_q_val = int(p.get("from_q") or 0)
                if from_q_val in by_q:
                    _remove_image_from_q(by_q[from_q_val], img_ref)
                _attach_image_to_q(q_obj, img_ref, target=target, opt_idx=opt_idx)
                applied.append(f"Q{qn}: moved {img_ref} from Q{from_q_val}")
            elif action == "to_svg":
                svg_raw = str(p.get("svg") or "").strip()
                if "<svg" in svg_raw.lower():
                    _attach_image_to_q(q_obj, _svg_to_data_uri(svg_raw), target=target, opt_idx=opt_idx)
                    applied.append(f"Q{qn}: applied inline SVG")
                else:
                    skipped.append(f"Q{qn}: to_svg missing valid <svg>")
            elif action == "to_svg_part":
                part_no = int(p.get("part") or 0)
                total_parts = int(p.get("total_parts") or 0)
                chunk_txt = str(p.get("svg_chunk") or "")
                if part_no <= 0 or total_parts <= 0 or not chunk_txt:
                    skipped.append(f"Q{qn}: invalid to_svg_part")
                    continue
                key = (qn, target, opt_idx if isinstance(opt_idx, int) else None)
                entry = svg_parts.setdefault(key, {"total": total_parts, "parts": {}})
                entry["total"] = max(entry["total"], total_parts)
                entry["parts"][part_no] = chunk_txt
            else:
                skipped.append(f"Q{qn}: unknown image action '{action}'")
        else:
            skipped.append(f"Q{qn}: unknown op '{op}'")

    # Stitch all multi-part SVGs
    for (qn, target, opt_idx), entry in svg_parts.items():
        total = entry["total"]
        parts_map = entry["parts"]
        missing_parts = [i for i in range(1, total + 1) if i not in parts_map]
        if missing_parts:
            skipped.append(f"Q{qn}: SVG incomplete — missing part(s) {missing_parts} of {total}")
            continue
        full_svg = "".join(parts_map[i] for i in range(1, total + 1)).strip()
        if "<svg" not in full_svg.lower():
            skipped.append(f"Q{qn}: stitched SVG missing <svg> tag")
            continue
        if qn in by_q:
            _attach_image_to_q(by_q[qn], _svg_to_data_uri(full_svg), target=target, opt_idx=opt_idx)
            applied.append(f"Q{qn}: stitched {total}-part SVG")

    ordered_qs = [by_q[k] for k in sorted(by_q.keys())]
    audit = {
        "applied_count": len(applied),
        "skipped_count": len(skipped),
        "applied": applied,
        "skipped": skipped,
        "topics": collect_topics(ordered_qs),
    }
    return ordered_qs, ak, audit


def draft_to_quizzy_json(
    qs: list[dict[str, Any]],
    ak_map: dict[int, int] | None,
    chapter_title: str,
) -> dict[str, Any]:
    """Convert patched draft question list into standard Quizzy Chapter JSON."""
    ak = ak_map or {}
    slug = _slugify(chapter_title)
    topic_order: list[str] = []
    topic_buckets: dict[str, list[dict[str, Any]]] = {}

    for q in sorted(qs, key=lambda x: int(x.get("n") or x.get("originalNumber") or 0)):
        qn = int(q.get("n") or q.get("originalNumber") or 0)
        tname = str(q.get("t") or q.get("topic") or chapter_title).strip() or chapter_title
        opts = list(q.get("o") or q.get("options") or ["", "", "", ""])
        while len(opts) < 4:
            opts.append("")
        corr = ak.get(qn, q.get("a", q.get("correct")))
        q_obj: dict[str, Any] = {
            "id": str(uuid.uuid5(UUID_NS, f"{chapter_title}::{qn}")),
            "originalNumber": qn,
            "originalOrder": qn,
            "type": "mcq",
            "chapter": chapter_title,
            "category": chapter_title,
            "topic": tname,
            "subtopic": tname,
            "sub_category": tname,
            "exam_name": None,
            "question": str(q.get("q") or q.get("question") or ""),
            "image_url": q.get("image_url"),
            "images": q.get("images"),
            "options": opts[:4],
            "correct": corr if corr in (0, 1, 2, 3) else None,
            "answer": None,
            "explanation": str(q.get("explanation") or ""),
        }
        if q.get("optionImages"):
            q_obj["optionImages"] = q["optionImages"]
        if tname not in topic_buckets:
            topic_order.append(tname)
            topic_buckets[tname] = []
        topic_buckets[tname].append(q_obj)

    total_q = sum(len(v) for v in topic_buckets.values())
    return {
        "id": slug,
        "name": chapter_title,
        "displayName": chapter_title,
        "description": f"{chapter_title} · {total_q} Questions",
        "chapters": [
            {
                "id": slug,
                "name": chapter_title,
                "topics": [{"topic": tn, "questions": topic_buckets[tn]} for tn in topic_order],
            }
        ],
    }
