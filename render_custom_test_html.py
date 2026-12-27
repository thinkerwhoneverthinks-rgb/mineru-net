"""Standalone Custom Test HTML renderer matching the Quizzy Test Cafe Design System."""

from __future__ import annotations

import base64
import html as _html
import json
import mimetypes
import re
from pathlib import Path
from typing import Any


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "custom-test").lower()).strip("-")
    return s or "custom-test"


def _guess_section_icon(name: str) -> str:
    low = (name or "").lower()
    if any(k in low for k in ("phys", "mechanic", "optic", "electro", "kinemat")):
        return "🔭"
    if any(k in low for k in ("chem", "organic", "inorganic", "mole", "redox")):
        return "🧪"
    if any(k in low for k in ("bio", "botan", "zool", "cell", "gene", "living")):
        return "🧬"
    if any(k in low for k in ("math", "calc", "algebra", "geom")):
        return "📐"
    return "📘"


def _embed_local_images_in_test(data: dict[str, Any], asset_base_dir: Path | None) -> dict[str, Any]:
    if asset_base_dir is None or not asset_base_dir.is_dir():
        return data

    def _maybe_data_uri(val: Any) -> Any:
        if not val or not isinstance(val, str):
            return val
        s = val.strip()
        if s.startswith(("data:", "http://", "https://")):
            return s
        cand = (asset_base_dir / s).resolve()
        if not cand.is_file():
            return s
        mime, _ = mimetypes.guess_type(cand.name)
        if not mime:
            mime = "image/png"
        b64 = base64.b64encode(cand.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"

    cloned = json.loads(json.dumps(data, ensure_ascii=False))
    for sec in cloned.get("sections") or []:
        for q in sec.get("questions") or []:
            if q.get("image_url"):
                q["image_url"] = _maybe_data_uri(q["image_url"])
            if isinstance(q.get("images"), list):
                q["images"] = [_maybe_data_uri(x) for x in q["images"]]
            if isinstance(q.get("optionImages"), list):
                q["optionImages"] = [_maybe_data_uri(x) if x else None for x in q["optionImages"]]
            if q.get("explanation_image"):
                q["explanation_image"] = _maybe_data_uri(q["explanation_image"])
    return cloned


def quizzy_json_to_custom_test_data(
    quizzy_json: dict[str, Any],
    test_name: str | None = None,
    duration_min: int | None = None,
    correct_mark: int = 4,
    incorrect_mark: int = -1,
) -> dict[str, Any]:
    """Convert a standard Quizzy chapter JSON into `window.CUSTOM_TEST_DATA` schema."""
    title = (test_name or quizzy_json.get("displayName") or quizzy_json.get("name") or "Custom Test").strip()
    slug = _slugify(title)

    # If already in Custom Test schema, normalize metadata and return
    if isinstance(quizzy_json.get("sections"), list) and quizzy_json["sections"]:
        out = json.loads(json.dumps(quizzy_json, ensure_ascii=False))
        out["id"] = slug
        out["name"] = title
        out["displayName"] = title
        if duration_min:
            out["duration"] = int(duration_min)
        return out

    sections: list[dict[str, Any]] = []
    syllabus_lines: list[str] = []
    total_qs = 0
    g_num = 1

    for ch in quizzy_json.get("chapters") or []:
        sec_name = str(ch.get("name") or title).strip()
        sec_qs: list[dict[str, Any]] = []
        topic_names: list[str] = []
        for t in ch.get("topics") or []:
            tname = str(t.get("topic") or sec_name).strip()
            if tname and tname not in topic_names:
                topic_names.append(tname)
            for q in t.get("questions") or []:
                qn = int(q.get("originalNumber") or g_num)
                opts = list(q.get("options") or ["A", "B", "C", "D"])
                while len(opts) < 4:
                    opts.append("")
                q_obj: dict[str, Any] = {
                    "id": str(q.get("id") or f"{slug}-q{qn}"),
                    "question_number": g_num,
                    "type": str(q.get("type") or "mcq"),
                    "question": str(q.get("question") or ""),
                    "options": opts[:4],
                    "correct": q.get("correct") if q.get("correct") in (0, 1, 2, 3) else 0,
                    "marking": {"correct": correct_mark, "incorrect": incorrect_mark},
                    "sub_category": tname,
                    "source": title,
                    "image_url": q.get("image_url"),
                    "explanation": str(q.get("explanation") or ""),
                }
                if q.get("images"):
                    q_obj["images"] = q["images"]
                if q.get("optionImages"):
                    q_obj["optionImages"] = q["optionImages"]
                if q.get("explanation_image"):
                    q_obj["explanation_image"] = q["explanation_image"]
                sec_qs.append(q_obj)
                g_num += 1
        if sec_qs:
            total_qs += len(sec_qs)
            sections.append(
                {
                    "name": sec_name,
                    "icon": _guess_section_icon(sec_name),
                    "marking": {"correct": correct_mark, "incorrect": incorrect_mark},
                    "questions": sec_qs,
                }
            )
            syllabus_lines.append(f"📌 {sec_name.upper()} ({len(sec_qs)} Questions)")
            for tn in topic_names[:12]:
                syllabus_lines.append(f"• {tn}")

    if duration_min is None:
        # 1 min per question (rounded to nearest 5, min 10, max 180)
        duration_min = max(10, min(180, ((total_qs + 4) // 5) * 5 or 30))

    max_marks = total_qs * correct_mark
    return {
        "id": slug,
        "name": title,
        "displayName": title,
        "description": f"{title} ({total_qs} Questions · {max_marks} Marks · {duration_min} Minutes)",
        "duration": int(duration_min),
        "marking": {"correct": correct_mark, "incorrect": incorrect_mark},
        "syllabus": {
            "enabled": True,
            "type": "text",
            "title": f"{title} — Syllabus",
            "buttonLabel": "📄 Syllabus",
            "content": "\n".join(syllabus_lines) if syllabus_lines else f"📌 {title} ({total_qs} Questions)",
        },
        "sections": sections,
    }


def write_custom_test_html(
    test_data: dict[str, Any],
    output_path: Path,
    asset_base_dir: Path | None = None,
    embed_images: bool = True,
) -> Path:
    """Write a complete standalone Custom Test HTML file matching Quizzy Test Cafe Design System."""
    if embed_images:
        test_data = _embed_local_images_in_test(test_data, asset_base_dir)

    title = str(test_data.get("displayName") or test_data.get("name") or "Custom Test").strip()
    slug = _slugify(str(test_data.get("id") or title))
    duration_min = int(test_data.get("duration") or 180)
    esc_title = _html.escape(title)
    safe_json = json.dumps(test_data, ensure_ascii=False).replace("</", "<\\/")
    clock_h = duration_min // 60
    clock_m = duration_min % 60
    init_clock = f"{clock_h:02d}:{clock_m:02d}:00"

    html_doc = _HTML_TEMPLATE.replace("__TITLE__", esc_title)
    html_doc = html_doc.replace("__SLUG__", slug)
    html_doc = html_doc.replace("__INIT_CLOCK__", init_clock)
    html_doc = html_doc.replace("__TEST_DATA_JSON__", safe_json)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
    <title>__TITLE__</title>
    <style>
:root {
    --bg-primary: #070a12;
    --bg-secondary: #0f172a;
    --bg-card: rgba(15, 23, 42, 0.88);
    --bg-hover: rgba(30, 41, 59, 0.70);
    --bg-elevated: #1e293b;
    --border: rgba(148, 163, 184, 0.18);
    --border-hover: rgba(0, 191, 165, 0.40);
    --border-strong: rgba(148, 163, 184, 0.35);
    --text-primary: #f8fafc;
    --text-secondary: #cbd5e1;
    --text-muted: #94a3b8;
    --text-subtle: #64748b;
    --accent: #00bfa5;
    --accent-light: #5eead4;
    --accent-dark: #00a892;
    --accent-glow: rgba(0, 191, 165, 0.25);
    --accent-glow-strong: rgba(0, 191, 165, 0.45);
    --error: #f87171;
    --error-bg: rgba(248, 113, 113, 0.10);
    --warning: #fbbf24;
    --warning-bg: rgba(251, 191, 36, 0.10);
    --success: #3dd6c4;
    --success-bg: rgba(61, 214, 196, 0.10);
    --st-green: #22c55e;
    --st-green-bg: rgba(34, 197, 94, 0.14);
    --st-red: #ef4444;
    --st-red-bg: rgba(239, 68, 68, 0.14);
    --st-purple: #a855f7;
    --st-purple-bg: rgba(168, 85, 247, 0.16);
    --st-grey-bg: rgba(255, 255, 255, 0.06);
    --font-main: 'Segoe UI', system-ui, -apple-system, sans-serif;
    --radius-sm: 8px;
    --radius-md: 12px;
    --radius-lg: 16px;
    --transition-fast: 0.15s ease;
    --transition-normal: 0.25s ease;
    --shadow-sm: 0 1px 3px rgba(0,0,0,0.25);
    --shadow-md: 0 4px 16px rgba(0,0,0,0.35);
    --tr-top-h: 60px;
    --tr-foot-h: 66px;
}
[data-theme="light"] {
    --bg-primary: #f2f1ee;
    --bg-secondary: #e8e6e1;
    --bg-card: rgba(255, 255, 255, 0.85);
    --bg-hover: rgba(0, 0, 0, 0.04);
    --bg-elevated: #ffffff;
    --border: rgba(0, 0, 0, 0.08);
    --border-hover: rgba(0, 0, 0, 0.15);
    --border-strong: rgba(0, 0, 0, 0.20);
    --text-primary: #1c1e24;
    --text-secondary: #4a4e58;
    --text-muted: #6f7480;
    --text-subtle: #9ca1ad;
    --accent: #0d9488;
    --accent-light: #14b8a6;
    --accent-dark: #0f766e;
    --accent-glow: rgba(13, 148, 136, 0.15);
    --accent-glow-strong: rgba(13, 148, 136, 0.25);
    --error: #dc2626;
    --error-bg: rgba(220, 38, 38, 0.08);
    --warning: #d97706;
    --warning-bg: rgba(217, 119, 6, 0.08);
    --success: #0d9488;
    --success-bg: rgba(13, 148, 136, 0.08);
    --st-green: #16a34a;
    --st-green-bg: rgba(22, 163, 74, 0.12);
    --st-red: #dc2626;
    --st-red-bg: rgba(220, 38, 38, 0.10);
    --st-purple: #9333ea;
    --st-purple-bg: rgba(147, 51, 234, 0.12);
    --st-grey-bg: rgba(0, 0, 0, 0.05);
    --shadow-sm: 0 1px 3px rgba(0,0,0,0.08);
    --shadow-md: 0 4px 16px rgba(0,0,0,0.10);
}
* { margin: 0; padding: 0; box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
html, body { max-width: 100%; overflow-x: clip; font-family: var(--font-main); background: var(--bg-primary); color: var(--text-primary); min-height: 100vh; }
body.tc-running .navbar { display: none; }
body.tc-running { overflow-x: hidden; }
.navbar { display: flex; justify-content: space-between; align-items: center; padding: 0.85rem 1.5rem; border-bottom: 1px solid var(--border); position: sticky; top: 0; background: var(--bg-primary); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); z-index: 1000; }
.logo { display: inline-flex; align-items: center; gap: 0.6rem; font-size: 1.15rem; font-weight: 800; color: var(--text-primary); text-decoration: none; letter-spacing: -0.3px; }
.logo-badge { width: 32px; height: 32px; border-radius: 10px; background: linear-gradient(135deg, var(--accent-dark), var(--accent)); color: #fff; display: inline-flex; align-items: center; justify-content: center; font-size: 1rem; box-shadow: 0 2px 10px var(--accent-glow); }
.nav-actions { display: flex; align-items: center; gap: 0.6rem; }
.btn { display: inline-flex; align-items: center; justify-content: center; gap: 0.45rem; padding: 0.68rem 1.35rem; border-radius: var(--radius-md); font-family: inherit; font-size: 0.88rem; font-weight: 600; cursor: pointer; border: none; outline: none; text-decoration: none; transition: all var(--transition-fast); }
.btn-primary { background: linear-gradient(135deg, var(--accent-dark), var(--accent)); color: #fff; box-shadow: 0 2px 8px var(--accent-glow), var(--shadow-sm); }
.btn-primary:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 4px 16px var(--accent-glow-strong); }
.btn-ghost { background: var(--bg-card); color: var(--text-secondary); border: 1px solid var(--border); }
.btn-ghost:hover:not(:disabled) { border-color: var(--accent); color: var(--accent); background: var(--bg-hover); }
.btn-sm { padding: 0.45rem 0.9rem; font-size: 0.8rem; border-radius: var(--radius-sm); }
.tc-big-btn { padding: 0.9rem 1.65rem; font-size: 0.95rem; font-weight: 700; }
.syllabus-btn { display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.38rem 0.8rem; font-family: inherit; font-size: 0.78rem; font-weight: 600; border-radius: var(--radius-sm); background: var(--accent-glow); color: var(--accent); border: 1px solid var(--border-hover); cursor: pointer; transition: all var(--transition-fast); }
.syllabus-btn:hover { background: var(--accent); color: #fff; border-color: var(--accent); }
.tc-screen { display: none; }
.tc-screen.active { display: block; }
.tc-wrap { max-width: 900px; margin: 0 auto; padding: 1.25rem 1.25rem 3.5rem; }
.tc-detail-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-lg); padding: 1.75rem; box-shadow: var(--shadow-md); }
.tc-detail-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 1rem; flex-wrap: wrap; }
.tc-detail-card h1 { font-size: 1.55rem; font-weight: 800; color: var(--text-primary); letter-spacing: -0.4px; }
.tc-detail-desc { color: var(--text-muted); font-size: 0.88rem; margin-top: 0.65rem; line-height: 1.6; }
.tc-syllabus-box { margin: 1.25rem 0; background: var(--bg-secondary); border: 1px solid var(--border); border-left: 3px solid var(--accent); border-radius: var(--radius-md); padding: 1rem 1.15rem; }
.tc-syllabus-box-head { display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; margin-bottom: 0.65rem; }
.tc-syllabus-box-title { font-size: 0.82rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.6px; color: var(--accent); }
.tc-syllabus-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.85rem; }
.tc-syl-col { background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 0.75rem 0.9rem; }
.tc-syl-col h4 { font-size: 0.82rem; font-weight: 800; color: var(--text-primary); margin-bottom: 0.45rem; }
.tc-syl-col ul { list-style: none; font-size: 0.8rem; color: var(--text-secondary); line-height: 1.55; }
.tc-syl-col li::before { content: "• "; color: var(--accent); font-weight: 800; }
.tc-detail-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.6rem; margin: 1.25rem 0 0.85rem; }
.tc-detail-stats > div { background: var(--bg-secondary); border: 1px solid var(--border); border-radius: var(--radius-md); padding: 0.9rem 0.5rem; text-align: center; }
.tc-detail-stats .v { display: block; font-size: 1.35rem; font-weight: 800; color: var(--accent); }
.tc-detail-stats .l { display: block; font-size: 0.72rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.4px; margin-top: 0.15rem; }
.tc-duration-picker { display: flex; align-items: center; gap: 0.75rem; flex-wrap: wrap; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: var(--radius-md); padding: 0.85rem 1rem; margin-bottom: 1.35rem; }
.tc-duration-picker label { font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; color: var(--text-muted); }
.tc-duration-controls { display: inline-flex; align-items: center; gap: 0.35rem; margin-left: auto; }
.tc-dur-step { width: 32px; height: 32px; display: inline-flex; align-items: center; justify-content: center; font-family: inherit; font-size: 1.1rem; font-weight: 800; border-radius: var(--radius-sm); background: var(--bg-card); border: 1px solid var(--border); color: var(--text-primary); cursor: pointer; }
.tc-dur-step:hover { border-color: var(--accent); color: var(--accent); }
#tcDurationInput { width: 72px; text-align: center; padding: 0.35rem 0.4rem; font-family: inherit; font-size: 1rem; font-weight: 800; background: var(--bg-primary); border: 1px solid var(--border); border-radius: var(--radius-sm); color: var(--text-primary); outline: none; }
#tcDurationInput:focus { border-color: var(--accent); }
.tc-dur-unit { font-size: 0.82rem; color: var(--text-muted); font-weight: 600; }
.tc-dur-reset { background: none; border: none; color: var(--accent); font-family: inherit; font-size: 0.78rem; font-weight: 700; cursor: pointer; text-decoration: underline; }
.tc-detail-sub { font-size: 0.82rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.5px; color: var(--text-muted); margin-bottom: 0.65rem; }
.tc-detail-sections { display: flex; flex-direction: column; gap: 0.5rem; }
.tc-detail-section { display: flex; align-items: center; gap: 0.75rem; padding: 0.75rem 1rem; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: var(--radius-md); }
.tc-detail-section .s-icon { font-size: 1.15rem; }
.tc-detail-section .s-name { font-weight: 700; font-size: 0.92rem; color: var(--text-primary); flex: 1; }
.tc-detail-section .s-meta { font-size: 0.8rem; font-weight: 700; color: var(--accent); }
.tc-detail-actions { display: flex; gap: 0.75rem; flex-wrap: wrap; margin-top: 1.5rem; }
.tc-detail-actions .tc-big-btn { flex: 1 1 220px; }
.tc-download-bar { margin-top: 1rem; padding: 0.9rem 1rem; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: var(--radius-md); display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; flex-wrap: wrap; }
.tc-download-label { font-size: 0.82rem; font-weight: 700; color: var(--text-secondary); }
.tc-download-btns { display: flex; gap: 0.5rem; flex-wrap: wrap; }
.tc-detail-hint { text-align: center; font-size: 0.78rem; color: var(--text-muted); margin-top: 0.9rem; }
.tc-resume { display: flex; align-items: center; justify-content: space-between; gap: 1rem; flex-wrap: wrap; padding: 1rem 1.25rem; margin: 1.25rem 0 0; background: var(--warning-bg); border: 1px solid var(--warning); border-radius: var(--radius-md); }
.tc-resume-title { font-size: 0.92rem; font-weight: 800; color: var(--text-primary); }
.tc-resume-meta { font-size: 0.78rem; color: var(--text-muted); margin-top: 0.15rem; }
.tc-resume-actions { display: flex; gap: 0.5rem; flex-wrap: wrap; }
.att-list { display: flex; flex-direction: column; gap: 0.5rem; }
.att-row { display: flex; align-items: center; gap: 0.9rem; padding: 0.85rem 1rem; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: var(--radius-md); flex-wrap: wrap; }
.att-badge { width: 40px; height: 40px; flex-shrink: 0; display: flex; align-items: center; justify-content: center; border-radius: 50%; background: var(--accent-glow); color: var(--accent); font-size: 0.8rem; font-weight: 800; }
.att-body { flex: 1 1 160px; min-width: 0; }
.att-score { font-size: 1.02rem; font-weight: 800; color: var(--text-primary); font-variant-numeric: tabular-nums; }
.att-score span { font-size: 0.78rem; font-weight: 600; color: var(--text-muted); }
.att-pct { display: inline-block; margin-left: 0.4rem; font-size: 0.72rem; font-weight: 800; border-radius: 50px; padding: 0.1rem 0.55rem; }
.att-pct.good { color: var(--st-green); background: var(--st-green-bg); }
.att-pct.mid { color: var(--warning); background: var(--warning-bg); }
.att-pct.low { color: var(--st-red); background: var(--st-red-bg); }
.att-meta { font-size: 0.76rem; color: var(--text-secondary); margin-top: 0.15rem; }
.att-actions { display: flex; gap: 0.4rem; }
.tr-shell { display: flex; flex-direction: column; min-height: 100vh; }
.tr-top { position: sticky; top: 0; z-index: 900; display: flex; align-items: center; gap: 0.75rem; height: var(--tr-top-h); padding: 0 1rem; background: var(--bg-primary); border-bottom: 1px solid var(--border); }
.tr-timer { display: inline-flex; align-items: center; gap: 0.4rem; font-size: 1rem; font-weight: 800; font-variant-numeric: tabular-nums; color: var(--text-primary); background: var(--bg-secondary); border: 1px solid var(--border); border-radius: 50px; padding: 0.4rem 0.85rem; flex-shrink: 0; }
.tr-timer.low { color: var(--st-red); border-color: var(--st-red); background: var(--st-red-bg); animation: tcpulse 1.6s ease-in-out infinite; }
@keyframes tcpulse { 50% { opacity: 0.6; } }
.tr-title { flex: 1; min-width: 0; text-align: center; font-size: 0.92rem; font-weight: 700; color: var(--text-primary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.tr-top-actions { display: flex; align-items: center; gap: 0.45rem; flex-shrink: 0; }
.tr-icon-btn { display: inline-flex; align-items: center; justify-content: center; width: 38px; height: 38px; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: var(--radius-sm); color: var(--text-secondary); font-size: 1rem; cursor: pointer; }
.tr-icon-btn:hover { border-color: var(--accent); color: var(--accent); }
.tr-grid-btn { display: none; }
.tr-submit { padding: 0.52rem 1.1rem; background: linear-gradient(135deg, var(--accent-dark), var(--accent)); color: #fff; border: none; border-radius: var(--radius-sm); font-family: inherit; font-size: 0.86rem; font-weight: 700; cursor: pointer; white-space: nowrap; }
.tr-submit:hover { filter: brightness(1.08); }
.tr-submit.ghost { background: var(--bg-secondary); color: var(--text-secondary); border: 1px solid var(--border); }
.tr-submit.ghost:hover { color: var(--accent); border-color: var(--accent); }
.tr-body { flex: 1; width: 100%; max-width: 1240px; margin: 0 auto; padding: 1.25rem 1rem calc(var(--tr-foot-h) + 1.5rem); display: grid; grid-template-columns: minmax(0, 1fr) 330px; gap: 1.25rem; align-items: start; }
.q-card { background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-lg); padding: 1.4rem; }
.q-card-top { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; flex-wrap: wrap; padding-bottom: 0.9rem; border-bottom: 1px solid var(--border); }
.q-no { font-size: 1.05rem; font-weight: 800; color: var(--text-primary); }
.q-top-actions { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }
.q-time-badge { font-size: 0.75rem; font-weight: 700; color: var(--text-secondary); background: var(--bg-secondary); border-radius: 50px; padding: 0.3rem 0.7rem; font-variant-numeric: tabular-nums; }
.q-outcome { font-size: 0.75rem; font-weight: 800; border-radius: 50px; padding: 0.3rem 0.7rem; }
.q-outcome.correct { color: var(--st-green); background: var(--st-green-bg); }
.q-outcome.incorrect { color: var(--st-red); background: var(--st-red-bg); }
.q-outcome.skipped { color: var(--text-muted); background: var(--st-grey-bg); }
.q-mark-btn { display: inline-flex; align-items: center; gap: 0.3rem; font-family: inherit; font-size: 0.76rem; font-weight: 700; color: var(--text-secondary); background: var(--bg-secondary); border: 1px solid var(--border); border-radius: 50px; padding: 0.35rem 0.8rem; cursor: pointer; transition: all var(--transition-fast); }
.q-mark-btn:hover { border-color: var(--st-purple); color: var(--st-purple); }
.q-mark-btn.on { background: var(--st-purple-bg); border-color: var(--st-purple); color: var(--st-purple); }
.q-bm-btn { width: 34px; height: 34px; display: inline-flex; align-items: center; justify-content: center; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: var(--radius-sm); font-size: 0.95rem; cursor: pointer; filter: grayscale(1); opacity: 0.65; transition: all var(--transition-fast); }
.q-bm-btn:hover { opacity: 1; border-color: var(--accent); }
.q-bm-btn.on { filter: none; opacity: 1; border-color: var(--accent); background: var(--accent-glow); }
.q-tags { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; margin: 0.9rem 0 0.85rem; }
.q-section-tag { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; color: var(--accent); background: var(--accent-glow); border-radius: 50px; padding: 0.25rem 0.7rem; }
.q-marks, .q-topic-tag { font-size: 0.72rem; font-weight: 700; color: var(--text-muted); background: var(--bg-secondary); border: 1px solid var(--border); border-radius: 50px; padding: 0.25rem 0.7rem; }
.q-text { font-size: 1rem; line-height: 1.7; color: var(--text-primary); margin-bottom: 1rem; overflow-wrap: break-word; }
.q-text p { margin: 0.35rem 0; }
.q-text table, .opt-text table { border-collapse: collapse; width: 100%; margin: 0.5rem 0; font-size: 0.9rem; }
.q-text th, .q-text td, .opt-text th, .opt-text td { border: 1px solid var(--border-strong); padding: 0.35rem 0.55rem; text-align: left; }
.q-text th, .opt-text th { background: var(--bg-secondary); font-weight: 700; }
.q-image-wrap { margin: 0.75rem 0 1.25rem; text-align: center; display: flex; justify-content: center; align-items: center; position: relative; border-radius: var(--radius-md); }
.q-image-wrap.is-loading, .q-explain-img-wrap.is-loading { min-height: 180px; background: var(--bg-secondary); border: 1px dashed var(--border-strong); overflow: hidden; }
.image-skeleton-shimmer { display: none; }
.is-loading .image-skeleton-shimmer { display: flex; flex-direction: column; align-items: center; justify-content: center; position: absolute; inset: 0; gap: 0.4rem; color: var(--text-muted); font-size: 0.84rem; background: linear-gradient(90deg, rgba(150,150,150,0.04) 0%, rgba(0,191,165,0.10) 50%, rgba(150,150,150,0.04) 100%); background-size: 200% 100%; animation: quizImgShimmer 1.6s ease-in-out infinite; pointer-events: none; }
@keyframes quizImgShimmer { 0% { background-position: 200% 0; } 100% { background-position: -200% 0; } }
.q-image { max-width: 100%; max-height: 46vh; width: auto; height: auto; object-fit: contain; display: block; margin: 0 auto; border-radius: var(--radius-md); cursor: zoom-in; filter: invert(1) hue-rotate(180deg) brightness(1.1); mix-blend-mode: screen; }
.is-loading .q-image, .is-loading .q-explain-img { opacity: 0; }
.q-image.loaded, .q-explain-img.loaded { opacity: 1; }
[data-theme="light"] .q-image, [data-theme="light"] .q-explain-img { filter: none; mix-blend-mode: darken; }
.q-options { display: flex; flex-direction: column; gap: 0.6rem; }
.q-options.q-options-grid-2col { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.65rem; }
.q-options.q-options-grid-2col .opt { min-height: 54px; align-items: center; }
.opt { width: 100%; display: flex; align-items: flex-start; gap: 0.85rem; padding: 0.85rem 1rem; background: var(--bg-secondary); border: 1.5px solid var(--border); border-radius: var(--radius-md); text-align: left; font-family: inherit; font-size: 0.92rem; color: var(--text-secondary); cursor: pointer; transition: all var(--transition-fast); }
.opt:not(:disabled):hover { border-color: var(--accent); background: var(--bg-hover); }
.opt:disabled { cursor: default; }
.opt-key { width: 28px; height: 28px; flex-shrink: 0; display: inline-flex; align-items: center; justify-content: center; border-radius: 50%; background: var(--bg-primary); border: 1px solid var(--border); font-size: 0.78rem; font-weight: 800; color: var(--text-muted); }
.opt-body { flex: 1; min-width: 0; }
.opt-text { display: block; line-height: 1.5; }
.opt-text p { margin: 0; }
.opt-flag { display: inline-block; margin-top: 0.35rem; font-size: 0.68rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.2px; }
.opt.selected { border-color: var(--accent); background: var(--accent-glow); color: var(--text-primary); }
.opt.selected .opt-key { background: var(--accent); border-color: var(--accent); color: #fff; }
.opt.correct { border-color: var(--st-green); background: var(--st-green-bg); color: var(--text-primary); }
.opt.correct .opt-key { background: var(--st-green); border-color: var(--st-green); color: #fff; }
.opt.correct .opt-flag { color: var(--st-green); }
.opt.incorrect { border-color: var(--st-red); background: var(--st-red-bg); color: var(--text-primary); }
.opt.incorrect .opt-key { background: var(--st-red); border-color: var(--st-red); color: #fff; }
.opt.incorrect .opt-flag { color: var(--st-red); }
.q-clear-btn { margin-top: 0.75rem; background: none; border: none; font-family: inherit; font-size: 0.8rem; font-weight: 700; color: var(--text-muted); cursor: pointer; text-decoration: underline; }
.q-clear-btn:hover { color: var(--error); }
.q-explain { margin-top: 1.25rem; padding: 1rem 1.1rem; background: var(--bg-secondary); border-left: 3px solid var(--accent); border-radius: var(--radius-sm); }
.q-explain h4 { font-size: 0.84rem; font-weight: 800; color: var(--accent); margin-bottom: 0.5rem; }
.q-explain-text { font-size: 0.9rem; line-height: 1.7; color: var(--text-secondary); }
.q-explain-img-wrap { background: var(--bg-primary); padding: 0.6rem; border-radius: var(--radius-sm); border: 1px solid var(--border); text-align: center; position: relative; display: flex; justify-content: center; align-items: center; margin-top: 0.6rem; }
.q-explain-img { max-width: 100%; max-height: 60vh; object-fit: contain; display: block; margin: 0 auto; cursor: zoom-in; filter: invert(1) hue-rotate(180deg) brightness(1.1); mix-blend-mode: screen; }
.q-explain.empty { border-left-color: var(--border); color: var(--text-muted); font-size: 0.82rem; font-style: italic; }
.tr-side { position: sticky; top: calc(var(--tr-top-h) + 1rem); max-height: calc(100vh - var(--tr-top-h) - 5.5rem); overflow-y: auto; background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-lg); padding: 1rem; }
.tr-side-head { display: none; align-items: center; justify-content: space-between; padding-bottom: 0.75rem; margin-bottom: 0.75rem; border-bottom: 1px solid var(--border); }
.tr-side-head h3 { font-size: 0.95rem; font-weight: 800; }
.tr-side-close { background: none; border: none; color: var(--text-muted); font-size: 1.15rem; cursor: pointer; padding: 0.25rem 0.5rem; }
.tr-tabs { display: flex; gap: 0.35rem; flex-wrap: wrap; margin-bottom: 0.85rem; }
.tr-tab { flex: 1 1 auto; padding: 0.45rem 0.6rem; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: var(--radius-sm); font-family: inherit; font-size: 0.78rem; font-weight: 700; color: var(--text-muted); cursor: pointer; white-space: nowrap; }
.tr-tab:hover { color: var(--accent); border-color: var(--accent); }
.tr-tab.active { background: var(--accent); border-color: var(--accent); color: #fff; }
.tr-filters { display: flex; gap: 0.35rem; flex-wrap: wrap; margin-bottom: 0.85rem; }
.tr-chip { padding: 0.32rem 0.7rem; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: 50px; font-family: inherit; font-size: 0.74rem; font-weight: 700; color: var(--text-muted); cursor: pointer; }
.tr-chip.active { background: var(--accent); border-color: var(--accent); color: #fff; }
.tr-legend { display: flex; flex-wrap: wrap; gap: 0.5rem 0.85rem; padding: 0.7rem; margin-bottom: 0.85rem; background: var(--bg-secondary); border-radius: var(--radius-sm); }
.tr-legend-item { display: inline-flex; align-items: center; gap: 0.35rem; font-size: 0.72rem; color: var(--text-muted); }
.tr-legend .dot { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }
.dot.answered { background: var(--st-green); }
.dot.wrong, .dot.visited { background: var(--st-red); }
.dot.marked { background: var(--st-purple); }
.dot.unvisited { background: var(--st-grey-bg); border: 1px solid var(--border-strong); }
.tr-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(38px, 1fr)); gap: 0.42rem; }
.tr-cell { aspect-ratio: 1 / 1; min-height: 38px; display: flex; align-items: center; justify-content: center; border-radius: 50%; border: 1.5px solid var(--border); background: var(--st-grey-bg); color: var(--text-muted); font-family: inherit; font-size: 0.8rem; font-weight: 800; cursor: pointer; position: relative; }
.tr-cell:hover { transform: scale(1.06); }
.tr-cell.answered { background: var(--st-green); border-color: var(--st-green); color: #fff; }
.tr-cell.wrong, .tr-cell.visited { background: var(--st-red); border-color: var(--st-red); color: #fff; }
.tr-cell.marked, .tr-cell.marked-answered { background: var(--st-purple); border-color: var(--st-purple); color: #fff; }
.tr-cell.marked-answered::after { content: ''; position: absolute; right: -1px; bottom: -1px; width: 11px; height: 11px; border-radius: 50%; background: var(--st-green); border: 2px solid var(--bg-card); }
.tr-cell.current { outline: 2px solid var(--accent); outline-offset: 2px; }
.tr-grid-empty { font-size: 0.82rem; color: var(--text-muted); text-align: center; padding: 1.25rem; grid-column: 1 / -1; }
.tr-side-overlay { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.55); z-index: 1100; }
.tr-side-overlay.active { display: block; }
.tr-foot { position: fixed; left: 0; right: 0; bottom: 0; z-index: 950; height: calc(var(--tr-foot-h) + env(safe-area-inset-bottom)); display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; padding: 0 1rem env(safe-area-inset-bottom); background: var(--bg-primary); border-top: 1px solid var(--border); }
.tr-nav-btn { flex: 1; max-width: 220px; padding: 0.8rem 1rem; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: var(--radius-md); font-family: inherit; font-size: 0.9rem; font-weight: 700; color: var(--text-primary); cursor: pointer; }
.tr-nav-btn:hover:not(:disabled) { border-color: var(--accent); color: var(--accent); }
.tr-nav-btn:disabled { opacity: 0.45; cursor: default; }
.tr-nav-btn.next { background: linear-gradient(135deg, var(--accent-dark), var(--accent)); border-color: transparent; color: #fff; }
.tr-nav-btn.next.submit { background: linear-gradient(135deg, #10b981, #059669); }
.tc-modal-overlay { display: none; position: fixed; inset: 0; z-index: 1500; background: rgba(0,0,0,0.65); backdrop-filter: blur(4px); align-items: center; justify-content: center; padding: 1.25rem; }
.tc-modal-overlay.active { display: flex; }
.tc-modal { width: 100%; max-width: 420px; background: var(--bg-elevated); border: 1px solid var(--border); border-radius: var(--radius-lg); padding: 1.5rem; text-align: center; box-shadow: var(--shadow-md); }
.tc-modal.wide { max-width: 580px; text-align: left; max-height: 85vh; overflow-y: auto; }
.tc-modal h3 { font-size: 1.15rem; font-weight: 800; margin-bottom: 0.4rem; }
.tc-modal > p { font-size: 0.85rem; color: var(--text-muted); }
.tc-modal-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.5rem; margin: 1.25rem 0; }
.tc-modal-stats > div { background: var(--bg-secondary); border-radius: var(--radius-sm); padding: 0.7rem 0.35rem; }
.tc-modal-stats .v { display: block; font-size: 1.2rem; font-weight: 800; }
.tc-modal-stats .l { display: block; font-size: 0.68rem; color: var(--text-muted); }
.tc-modal-actions { display: flex; gap: 0.6rem; margin-top: 1rem; }
.tc-modal-actions button { flex: 1; padding: 0.75rem; font-weight: 700; }
.img-zoom-overlay { position: fixed; inset: 0; background: rgba(0, 0, 0, 0.88); backdrop-filter: blur(8px); z-index: 2500; display: flex; align-items: center; justify-content: center; opacity: 0; visibility: hidden; pointer-events: none; transition: opacity 0.2s ease; cursor: zoom-out; }
.img-zoom-overlay.active { opacity: 1; visibility: visible; pointer-events: auto; }
.img-zoom-overlay img { max-width: 95vw; max-height: 90vh; object-fit: contain; border-radius: 8px; filter: invert(1) hue-rotate(180deg) brightness(1.1); mix-blend-mode: screen; }
[data-theme="light"] .img-zoom-overlay img { filter: none; mix-blend-mode: normal; }
.rs-banner { text-align: center; padding: 2.2rem 1.25rem; margin: 0.5rem 0 1.5rem; background: linear-gradient(135deg, var(--accent-dark), var(--accent)); border-radius: var(--radius-lg); color: #fff; box-shadow: 0 8px 28px var(--accent-glow-strong); }
.rs-banner-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1px; opacity: 0.88; }
.rs-banner-score { font-size: 2.6rem; font-weight: 800; line-height: 1.15; margin: 0.35rem 0; }
.rs-banner-score span { font-size: 1rem; font-weight: 600; opacity: 0.88; }
.rs-banner-test { font-size: 0.9rem; opacity: 0.92; }
.rs-stats { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.6rem; margin-bottom: 1.75rem; }
.rs-stat { background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-md); padding: 1rem 0.6rem; text-align: center; }
.rs-stat-ico { font-size: 1.1rem; margin-bottom: 0.25rem; }
.rs-stat-v { font-size: 1.3rem; font-weight: 800; color: var(--text-primary); }
.rs-stat-l { font-size: 0.7rem; text-transform: uppercase; color: var(--text-muted); margin-top: 0.15rem; }
.rs-stat.correct .rs-stat-v { color: var(--st-green); }
.rs-stat.wrong .rs-stat-v { color: var(--st-red); }
.rs-stat.acc .rs-stat-v { color: var(--accent); }
.rs-heading { font-size: 1.05rem; font-weight: 800; margin-bottom: 0.75rem; }
.rs-table-wrap { overflow-x: auto; background: var(--bg-card); border: 1px solid var(--border); border-radius: var(--radius-md); }
.rs-table { width: 100%; border-collapse: collapse; min-width: 380px; }
.rs-table th { text-align: left; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.5px; color: var(--text-muted); padding: 0.8rem 1rem; border-bottom: 1px solid var(--border); background: var(--bg-secondary); }
.rs-table td { padding: 0.85rem 1rem; border-bottom: 1px solid var(--border); font-size: 0.88rem; color: var(--text-secondary); }
.rs-table tr:last-child td { border-bottom: none; }
.rs-sec-name { display: block; font-weight: 700; color: var(--text-primary); }
.rs-sec-sub { display: block; font-size: 0.74rem; color: var(--text-muted); margin-top: 0.2rem; }
.rs-num { font-weight: 700; white-space: nowrap; }
.rs-score { color: var(--accent); }
.rs-score span { color: var(--text-muted); font-size: 0.78rem; }
.rs-actions { display: flex; gap: 0.75rem; margin-top: 1.5rem; flex-wrap: wrap; }
.rs-actions .tc-big-btn { flex: 1 1 200px; }
#printSheet { display: none; }
@media print {
    * { -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }
    html, body { background: #fff !important; color: #000 !important; margin: 0 !important; padding: 0 !important; }
    .navbar, .tc-screen, .tc-modal-overlay, .img-zoom-overlay { display: none !important; }
    #printSheet { display: block !important; padding: 0; color: #111; font-family: 'Times New Roman', Georgia, serif; font-size: 9.5pt; line-height: 1.38; }
    #printSheet p { margin: 0 0 3px 0; }
    #printSheet ul, #printSheet ol { margin: 2px 0 4px 0; padding-left: 16px; }
    #printSheet li { margin-bottom: 1.5px; }
    #printSheet .pr-q-body table { border-collapse: collapse; width: 100%; margin: 4px 0; font-size: 8.5pt; }
    #printSheet .pr-q-body th, #printSheet .pr-q-body td, #printSheet .pr-sol-body th, #printSheet .pr-sol-body td { border: 1px solid #333; padding: 2px 4px; vertical-align: top; }
    #printSheet img { max-width: 100%; height: auto; max-height: 290px; object-fit: contain; object-position: left top; display: block; margin: 4px 0; filter: none !important; mix-blend-mode: normal !important; }
    .pr-cover { page-break-after: always; break-after: page; font-family: 'Times New Roman', Georgia, serif; color: #000; padding: 2mm 1mm; }
    .pr-cover-top { display: grid; grid-template-columns: 92px 1fr 78px; align-items: center; gap: 10px; margin-bottom: 10px; }
    .pr-code-wrap { text-align: center; font-family: 'Segoe UI', Arial, sans-serif; }
    .pr-code-lbl { font-size: 8.5pt; font-weight: 700; margin-bottom: 3px; }
    .pr-code-box { border: 1.8px solid #000; font-size: 16pt; font-weight: 800; padding: 4px 8px; display: inline-block; min-width: 56px; letter-spacing: 0.5px; }
    .pr-cover-title-wrap { text-align: center; }
    .pr-cover-title { font-family: 'Segoe UI', Arial, sans-serif; font-size: 19pt; font-weight: 800; line-height: 1.15; }
    .pr-cover-subtitle { font-family: 'Segoe UI', Arial, sans-serif; font-size: 12.5pt; font-weight: 700; margin-top: 2px; }
    .pr-cover-banner { border-top: 2.5px solid #000; border-bottom: 2.5px solid #000; padding: 5px 4px; display: flex; align-items: center; justify-content: space-between; font-family: 'Segoe UI', Arial, sans-serif; margin-bottom: 8px; }
    .pr-banner-pill { border: 1.6px solid #000; padding: 3px 10px; font-size: 9.5pt; font-weight: 800; }
    .pr-banner-mid { font-size: 11.5pt; font-weight: 800; letter-spacing: 0.5px; }
    .pr-cover-date { text-align: center; font-family: 'Segoe UI', Arial, sans-serif; font-size: 10pt; font-weight: 700; text-decoration: underline; margin-bottom: 12px; }
    .pr-cover-sec-h { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10pt; font-weight: 800; margin: 10px 0 5px; }
    .pr-cover-sec-h.ul { text-decoration: underline; }
    .pr-syl-table { width: 100%; border-collapse: collapse; font-size: 9.5pt; margin-bottom: 10px; }
    .pr-syl-table td { padding: 2px 6px; vertical-align: top; }
    .pr-syl-subj { width: 92px; font-weight: 700; border-right: 1.4px solid #000; padding-left: 0 !important; }
    .pr-syl-topics { padding-left: 10px !important; }
    .pr-instr-list { margin: 3px 0 8px 0; padding-left: 18px; font-size: 9.2pt; line-height: 1.38; }
    .pr-instr-list li { margin-bottom: 2.5px; }
    .pr-dashed-rule { border-top: 1.8px dashed #000; margin: 14px 0 12px; }
    .pr-fill-row { font-size: 10pt; font-weight: 700; margin-bottom: 12px; display: flex; align-items: flex-end; gap: 6px; }
    .pr-fill-line { flex: 1; border-bottom: 1.1px solid #000; height: 13px; }
    .pr-sign-row { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; margin-top: 14px; }
    .pr-ak-page { page-break-after: always; break-after: page; font-family: 'Times New Roman', Georgia, serif; }
    .pr-ak-header { border-bottom: 2px solid #000; padding-bottom: 6px; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: baseline; font-family: 'Segoe UI', Arial, sans-serif; }
    .pr-ak-header h1 { font-size: 14pt; font-weight: 800; margin: 0; }
    .pr-ak-header span { font-size: 9pt; color: #333; font-weight: 600; }
    .pr-ak-cols { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0; }
    .pr-ak-col { padding: 2px 8px; border-right: 1.2px solid #222; }
    .pr-ak-col:last-child { border-right: none; }
    .pr-ak-item { display: flex; justify-content: center; gap: 10px; font-size: 9.5pt; line-height: 1.38; padding: 1.2px 0; font-weight: 700; }
    .pr-ak-no { width: 32px; text-align: right; }
    .pr-ak-ans { width: 28px; text-align: left; }
    .pr-sum-page { page-break-after: always; break-after: page; font-family: 'Segoe UI', Arial, sans-serif; color: #111; }
    .pr-sum-header { border-bottom: 2.5px solid #0f172a; padding-bottom: 8px; margin-bottom: 12px; display: flex; justify-content: space-between; align-items: flex-end; }
    .pr-sum-title { font-size: 15pt; font-weight: 800; color: #0f172a; margin: 0; }
    .pr-sum-sub { font-size: 8.5pt; color: #475569; margin-top: 2px; font-weight: 600; }
    .pr-sum-date { text-align: right; font-size: 8.5pt; color: #334155; font-weight: 600; }
    .pr-sum-cards { display: grid; grid-template-columns: repeat(6, 1fr); gap: 7px; margin-bottom: 14px; }
    .pr-sum-card { border: 1.2px solid #cbd5e1; border-radius: 6px; padding: 7px 6px; text-align: center; background: #f8fafc; }
    .pr-sum-card.score { border-color: #0f766e; background: #f0fdfa; }
    .pr-sum-card.correct { border-color: #16a34a; background: #f0fdf4; }
    .pr-sum-card.wrong { border-color: #dc2626; background: #fef2f2; }
    .pr-sum-card-v { font-size: 13pt; font-weight: 800; color: #0f172a; line-height: 1.15; }
    .pr-sum-card-l { font-size: 7.5pt; font-weight: 700; color: #475569; text-transform: uppercase; margin-top: 2px; }
    .pr-sum-card-s { font-size: 7.5pt; color: #64748b; margin-top: 1px; }
    .pr-sum-h2 { font-size: 10.5pt; font-weight: 800; color: #0f172a; margin: 10px 0 6px; padding-left: 7px; border-left: 3.5px solid #0d9488; }
    .pr-sum-table { width: 100%; border-collapse: collapse; font-size: 8.5pt; margin-bottom: 12px; }
    .pr-sum-table th { background: #0f172a; color: #fff; font-weight: 700; text-align: left; padding: 5px 7px; border: 1px solid #0f172a; }
    .pr-sum-table th.num, .pr-sum-table td.num { text-align: center; }
    .pr-sum-table td { padding: 5px 7px; border: 1px solid #cbd5e1; }
    .pr-sum-table tr:nth-child(even) td { background: #f8fafc; }
    .pr-sum-table tr.total-row td { background: #e2e8f0; font-weight: 800; border-top: 1.6px solid #0f172a; }
    .pr-sum-topic-table th { background: #334155; border-color: #334155; padding: 4px 6px; font-size: 8pt; }
    .pr-sum-topic-table td { padding: 3.5px 6px; font-size: 8pt; }
    .pr-c-green { color: #15803d; font-weight: 700; }
    .pr-c-red { color: #b91c1c; font-weight: 700; }
    .pr-c-muted { color: #64748b; }
    .pr-section-page.new-page { page-break-before: always; break-before: page; }
    .pr-sec-banner { display: flex; justify-content: space-between; align-items: baseline; gap: 14px; border-bottom: 1.8px solid #000; padding: 2px 0 4px; margin-bottom: 8px; font-family: 'Segoe UI', Arial, sans-serif; }
    .pr-sec-name { font-size: 11pt; font-weight: 800; text-transform: uppercase; letter-spacing: 0.4px; white-space: nowrap; }
    .pr-sec-meta { font-size: 8.2pt; font-weight: 700; font-style: italic; text-decoration: underline; text-align: right; }
    .pr-multicol { column-count: 2; column-gap: 18px; column-rule: 1px solid #222; column-fill: auto; }
    .pr-q { break-inside: avoid; page-break-inside: avoid; position: relative; padding-left: 24px; margin-bottom: 10px; padding-bottom: 7px; border-bottom: 0.5px solid #e2e8f0; }
    .pr-q-num { position: absolute; left: 0; top: 0; font-weight: 700; font-size: 9.5pt; }
    .pr-q-status-row { display: flex; justify-content: space-between; align-items: center; gap: 6px; margin-bottom: 4px; font-family: 'Segoe UI', Arial, sans-serif; font-size: 7.8pt; }
    .pr-status-pill { display: inline-block; padding: 1px 6px; border-radius: 3px; font-weight: 700; border: 1px solid #ccc; }
    .pr-status-pill.correct { background: #dcfce7; color: #166534; border-color: #86efac; }
    .pr-status-pill.incorrect { background: #fee2e2; color: #991b1b; border-color: #fca5a5; }
    .pr-status-pill.skipped { background: #f1f5f9; color: #475569; border-color: #cbd5e1; }
    .pr-q-time { color: #475569; font-weight: 600; }
    .pr-q-body { font-size: 9.2pt; }
    .pr-opts { display: grid; grid-template-columns: 1fr 1fr; gap: 3px 10px; margin-top: 4px; font-size: 9pt; }
    .pr-opts.single-col { grid-template-columns: 1fr; }
    .pr-opt-item { display: flex; gap: 4px; align-items: flex-start; }
    .pr-opt-item.is-correct { font-weight: 700; color: #166534; }
    .pr-opt-item.is-wrong { font-weight: 700; color: #991b1b; text-decoration: line-through; }
    .pr-sol-box { margin-top: 5px; padding: 4px 6px; background: #f8fafc; border-left: 2.5px solid #0f766e; font-size: 8.6pt; }
    .pr-sol-box.summary-mode { border-left-color: #334155; }
    .pr-ans-strip { display: flex; flex-wrap: wrap; gap: 8px; font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.2pt; margin-bottom: 3px; }
    .pr-ans-chip { font-weight: 700; }
    .pr-ans-chip.you-correct { color: #15803d; }
    .pr-ans-chip.you-wrong { color: #b91c1c; }
    .pr-ans-chip.you-skip { color: #64748b; }
    .pr-ans-chip.key { color: #0f766e; }
    .pr-sol-img { max-height: 240px !important; }
    .pr-end-mark { text-align: center; font-size: 10pt; letter-spacing: 4px; margin-top: 8px; font-weight: 700; break-before: avoid; page-break-before: avoid; }
}
@media (max-width: 900px) {
    .tr-body { grid-template-columns: minmax(0, 1fr); padding: 1rem 0.85rem calc(var(--tr-foot-h) + 1.25rem); }
    .tr-grid-btn { display: inline-flex; }
    .tr-side { position: fixed; top: 0; right: 0; bottom: 0; left: auto; width: min(340px, 88vw); max-height: none; z-index: 1200; background: var(--bg-primary); border-radius: 0; border-left: 1.5px solid var(--border); box-shadow: -8px 0 32px rgba(0,0,0,0.45); transform: translateX(102%); transition: transform var(--transition-normal); padding: 1rem 1rem 2rem; }
    .tr-side.open { transform: translateX(0); }
    .tr-side-head { display: flex; }
}
@media (max-width: 720px) {
    .rs-stats { grid-template-columns: repeat(2, 1fr); }
    .rs-stat.time { grid-column: span 2; }
    .tc-detail-card { padding: 1.2rem; }
}
    </style>
    <script>
    window.MathJax = {
        tex: { inlineMath: [['$', '$'], ['\\(', '\\)']], displayMath: [['$$', '$$'], ['\\[', '\\]']], processEscapes: true, processEnvironments: true, packages: {'[+]': ['noerrors', 'mhchem', 'cancel']} },
        loader: { load: ['[tex]/noerrors', '[tex]/mhchem', '[tex]/cancel'] },
        options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] },
        startup: { typeset: false }
    };
    </script>
    <script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
    <nav class="navbar">
        <a href="#" class="logo" onclick="goHome(); return false;">
            <span class="logo-badge">🧪</span>
            <span>__TITLE__</span>
        </a>
        <div class="nav-actions">
            <button class="btn btn-ghost btn-sm" onclick="downloadTestJson()">⬇️ JSON</button>
            <button class="btn btn-ghost btn-sm" id="themeBtn" onclick="toggleTheme()">☀️ Light</button>
        </div>
    </nav>
    <div class="tc-screen active" id="scInstructions"><div class="tc-wrap" id="testDetail"></div></div>
    <div class="tc-screen" id="scRunner">
        <div class="tr-shell">
            <header class="tr-top">
                <div class="tr-timer" id="trTimer"><span class="tr-clock-ico">⏱</span>__INIT_CLOCK__</div>
                <div class="tr-title" id="trTitle">__TITLE__</div>
                <div class="tr-top-actions">
                    <button class="tr-icon-btn" id="runnerThemeBtn" onclick="toggleTheme()" title="Toggle Theme">☀️</button>
                    <button class="tr-icon-btn tr-grid-btn" onclick="toggleMobileGrid()" aria-label="Question Navigator">▦</button>
                    <button class="tr-submit" id="trSubmitBtn" onclick="confirmSubmit()">Submit</button>
                </div>
            </header>
            <div class="tr-body">
                <main class="tr-main" id="trMain"></main>
                <aside class="tr-side" id="trSide">
                    <div class="tr-side-head"><h3>📋 Question Navigator</h3><button class="tr-side-close" onclick="closeMobileGrid()" aria-label="Close">✕</button></div>
                    <div class="tr-tabs" id="trTabs"></div>
                    <div class="tr-filters" id="trFilters"></div>
                    <div class="tr-legend" id="trLegend"></div>
                    <div class="tr-grid" id="trGrid"></div>
                </aside>
            </div>
            <footer class="tr-foot">
                <button class="tr-nav-btn" id="trPrev" onclick="prevQuestion()">‹ Prev</button>
                <button class="tr-nav-btn next" id="trNext" onclick="handleFooterNext()">Next ›</button>
            </footer>
        </div>
        <div class="tr-side-overlay" id="trSideOverlay" onclick="closeMobileGrid()"></div>
    </div>
    <div class="tc-screen" id="scResults"><div class="tc-wrap" id="resultsBody"></div></div>
    <div class="tc-modal-overlay" id="tcModal">
        <div class="tc-modal">
            <h3>Do you want to Submit?</h3>
            <p>You will not be able to change your answers afterwards.</p>
            <div id="tcModalBody"></div>
            <div class="tc-modal-actions">
                <button class="btn btn-ghost" onclick="closeSubmitModal()">No</button>
                <button class="btn btn-primary" onclick="doSubmit()">Yes, Submit</button>
            </div>
        </div>
    </div>
    <div class="tc-modal-overlay" id="syllabusModal" onclick="if(event.target===this) closeSyllabusModal()">
        <div class="tc-modal wide">
            <h3>📄 __TITLE__ — Full Syllabus</h3>
            <pre id="syllabusModalContent" style="white-space:pre-wrap;font-family:inherit;font-size:0.88rem;line-height:1.65;color:var(--text-secondary);margin-top:0.75rem;"></pre>
            <div class="tc-modal-actions"><button class="btn btn-primary" onclick="closeSyllabusModal()">Close</button></div>
        </div>
    </div>
    <div class="img-zoom-overlay" id="imgZoomOverlay" onclick="closeZoom()"><img id="imgZoomTarget" src="" alt="Zoomed Diagram"></div>
    <div id="printSheet"></div>
    <script>
window.CUSTOM_TEST_DATA = __TEST_DATA_JSON__;
    </script>
    <script>
const STORAGE_KEY_PROGRESS = 'ct___SLUG___in_progress_v1';
const STORAGE_KEY_ATTEMPTS = 'ct___SLUG___attempts_v1';
const STORAGE_KEY_BOOKMARKS = 'ct___SLUG___bookmarks_v1';
const STORAGE_KEY_THEME = 'ct_theme_v1';
const LETTERS = ['A', 'B', 'C', 'D', 'E', 'F'];
const TS = { test: null, flat: [], answers: {}, currentIndex: 0, activeSection: 0, mode: 'idle', analysisFilter: 'all', remainingSec: 0, startedAt: 0, endedAt: 0, qEnterAt: 0, timerId: null, result: null, bookmarks: new Set() };
const _preloadedUrls = new Set();
const _loadedUrls = new Set();

function esc(val) { if (val === null || val === undefined) return ''; return String(val).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;'); }
function renderRichHtml(text) { if (!text) return ''; return String(text).replace(/<script[\s\S]*?<\/script>/gi, '').replace(/\son\w+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, ''); }
function formatClock(totalSec) { const s = Math.max(0, Math.floor(totalSec || 0)); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60; return [h, m, sec].map(v => String(v).padStart(2, '0')).join(':'); }
function formatShortDuration(ms) { const sec = Math.max(0, Math.round((ms || 0) / 1000)); if (sec < 60) return `${sec}s`; const m = Math.floor(sec / 60), rem = sec % 60; return rem ? `${m}m ${rem}s` : `${m}m`; }
function ordinal(n) { const m = n % 100; if (m >= 11 && m <= 13) return `${n}th`; const l = n % 10; return l === 1 ? `${n}st` : l === 2 ? `${n}nd` : l === 3 ? `${n}rd` : `${n}th`; }
function typeset(el) { if (!el) return Promise.resolve(); if (window.MathJax && window.MathJax.typesetPromise) { if (window.MathJax.typesetClear) { try { window.MathJax.typesetClear([el]); } catch (e) {} } return window.MathJax.typesetPromise([el]).catch(() => {}); } return Promise.resolve(); }
function splitOptTable(html, q) {
    const idx = html.toLowerCase().lastIndexOf('<table');
    if (idx !== -1 && html.toLowerCase().slice(idx).includes('<th>option</th>')) {
        return { stemHtml: html.slice(0, idx), optTableHtml: html.slice(idx) };
    }
    return { stemHtml: html, optTableHtml: '' };
}
function initTheme() { let theme = 'dark'; try { theme = localStorage.getItem(STORAGE_KEY_THEME) || 'dark'; } catch (e) {} applyTheme(theme); }
function applyTheme(theme) { document.documentElement.setAttribute('data-theme', theme); const btn = document.getElementById('themeBtn'), rb = document.getElementById('runnerThemeBtn'); if (btn) btn.textContent = theme === 'light' ? '🌙 Dark' : '☀️ Light'; if (rb) rb.textContent = theme === 'light' ? '🌙' : '☀️'; try { localStorage.setItem(STORAGE_KEY_THEME, theme); } catch (e) {} }
function toggleTheme() { applyTheme((document.documentElement.getAttribute('data-theme') || 'dark') === 'dark' ? 'light' : 'dark'); }
async function initApp() { initTheme(); loadBookmarks(); TS.test = window.CUSTOM_TEST_DATA; buildFlatQuestions(); renderStartScreen(); showScreen('scInstructions'); }
function buildFlatQuestions() {
    const flat = []; let gIdx = 0;
    (TS.test.sections || []).forEach((sec, si) => {
        (sec.questions || []).forEach((q, qi) => {
            flat.push({ ...q, globalIndex: gIdx, globalNumber: gIdx + 1, sectionIndex: si, sectionName: sec.name, sectionIcon: sec.icon || '📘', localIndex: qi, marking: q.marking || sec.marking || TS.test.marking || { correct: 4, incorrect: -1 } });
            gIdx++;
        });
    });
    TS.flat = flat;
}
function showScreen(id) { document.querySelectorAll('.tc-screen').forEach(s => s.classList.remove('active')); const el = document.getElementById(id); if (el) el.classList.add('active'); const r = id === 'scRunner'; document.body.classList.toggle('tc-running', r); if (!r) closeMobileGrid(); window.scrollTo(0, 0); }
function parseSyllabusRows() {
    const content = TS.test && TS.test.syllabus && TS.test.syllabus.content;
    if (content) {
        const rows = []; let cur = null;
        String(content).split(/\r?\n/).forEach(raw => {
            const line = raw.trim(); if (!line) return;
            if (/^📌/.test(line) || (/^[A-Z][A-Za-z\s]+\(\d+/.test(line) && !line.startsWith('•'))) {
                if (cur) rows.push(cur);
                const cs = line.replace(/^📌\s*/, '').replace(/\s*\([^)]*\)\s*$/, '').trim();
                cur = { subject: cs.charAt(0).toUpperCase() + cs.slice(1).toLowerCase(), topics: [] };
            } else if (cur) { const t = line.replace(/^[•\-*]\s*/, '').trim(); if (t) cur.topics.push(t); }
        });
        if (cur) rows.push(cur);
        if (rows.length) return rows;
    }
    return (TS.test.sections || []).map(sec => { const seen = new Set(), topics = []; (sec.questions || []).forEach(q => { if (q.sub_category && !seen.has(q.sub_category)) { seen.add(q.sub_category); topics.push(q.sub_category); } }); return { subject: sec.name, topics: topics.length ? topics : ['Full Syllabus'] }; });
}
function renderStartScreen() {
    const el = document.getElementById('testDetail'); if (!el || !TS.test) return;
    const test = TS.test, totalQs = TS.flat.length, maxMarks = TS.flat.reduce((s, q) => s + ((q.marking && q.marking.correct) || 4), 0);
    const saved = getSavedProgress(), attempts = getAttempts().slice().reverse();
    const sylRows = parseSyllabusRows();
    const posM = (test.marking && test.marking.correct) || 4, negM = (test.marking && test.marking.incorrect) || -1;
    el.innerHTML = `<div class="tc-detail-card">
        <div class="tc-detail-head"><div><h1>🧪 ${esc(test.displayName || test.name)}</h1><p class="tc-detail-desc">${esc(test.description || '')}</p></div><button class="syllabus-btn" onclick="openSyllabusModal()">📄 Full Syllabus</button></div>
        <div class="tc-syllabus-box"><div class="tc-syllabus-box-head"><span class="tc-syllabus-box-title">📋 Test Syllabus</span><span style="font-size:0.76rem;color:var(--text-muted);font-weight:600;">+${posM} Correct · ${negM} Incorrect</span></div>
        <div class="tc-syllabus-grid">${sylRows.map(r => `<div class="tc-syl-col"><h4>${esc(r.subject)}</h4><ul>${r.topics.slice(0, 8).map(t => `<li>${esc(t)}</li>`).join('')}</ul></div>`).join('')}</div></div>
        <div class="tc-detail-stats"><div><span class="v">${totalQs}</span><span class="l">Questions</span></div><div><span class="v">${test.sections.length}</span><span class="l">Sections</span></div><div><span class="v">${maxMarks}</span><span class="l">Max Marks</span></div></div>
        <div class="tc-duration-picker"><label for="tcDurationInput">Time limit</label><div class="tc-duration-controls"><button type="button" class="tc-dur-step" onclick="stepDuration(-5)">−</button><input type="number" id="tcDurationInput" min="1" max="600" step="1" value="${test.duration}"><span class="tc-dur-unit">min</span><button type="button" class="tc-dur-step" onclick="stepDuration(5)">+</button></div><button type="button" class="tc-dur-reset" onclick="resetDuration()">Reset to ${test.duration}</button></div>
        <h2 class="tc-detail-sub">Sections</h2>
        <div class="tc-detail-sections">${test.sections.map(s => `<div class="tc-detail-section"><span class="s-icon">${esc(s.icon || '📗')}</span><span class="s-name">${esc(s.name)}</span><span class="s-meta">${s.questions.length} Qs · +${(s.marking && s.marking.correct) || posM} / ${(s.marking && s.marking.incorrect) || negM}</span></div>`).join('')}</div>
        ${saved ? `<div class="tc-resume"><div><div class="tc-resume-title">⏸ Test in progress</div><div class="tc-resume-meta">${formatClock(saved.remainingSec)} left · ${Object.values(saved.answers || {}).filter(a => a.selected !== null && a.selected !== undefined).length} answered</div></div><div class="tc-resume-actions"><button class="btn btn-primary btn-sm" onclick="resumeTest()">▶ Resume</button><button class="btn btn-ghost btn-sm" onclick="discardProgress()">Discard</button></div></div>` : ''}
        <div class="tc-detail-actions"><button class="btn btn-primary tc-big-btn" onclick="startFreshTest()">${attempts.length ? '🔄 Re-attempt Test' : '▶ Start Test'}</button></div>
        <div class="tc-download-bar"><span class="tc-download-label">📥 Download Options</span><div class="tc-download-btns"><button class="btn btn-ghost btn-sm" onclick="downloadTestJson()">⬇️ Download JSON</button><button class="btn btn-ghost btn-sm" onclick="downloadPdf(false, this)">📄 Question Paper (PDF)</button><button class="btn btn-ghost btn-sm" onclick="downloadPdf(true, this)">📘 Paper + Solutions (PDF)</button><button class="btn btn-ghost btn-sm" id="cacheImgsBtn" onclick="cacheAllImages(this)">💾 Preload Offline Images</button></div></div>
        ${attempts.length ? `<h2 class="tc-detail-sub" style="margin-top:1.6rem;">Your Attempts (${attempts.length})</h2><div class="att-list">${attempts.map(a => { const pct = a.maxScore ? (a.score / a.maxScore) * 100 : 0, cls = pct >= 60 ? 'good' : pct >= 33 ? 'mid' : 'low'; return `<div class="att-row"><div class="att-badge">${ordinal(a.attemptNo)}</div><div class="att-body"><div class="att-score">${a.score} <span>/ ${a.maxScore}</span> <span class="att-pct ${cls}">${pct.toFixed(0)}%</span></div><div class="att-meta">✔ ${a.correct} · ✘ ${a.incorrect} · — ${a.skipped} · ⏱ ${formatClock(a.totalTimeMs / 1000)}</div></div><div class="att-actions"><button class="btn btn-ghost btn-sm" onclick="openAttemptAnalysis(${a.attemptNo})">🔍 Review</button></div></div>`; }).join('')}</div>` : ''}
        <p class="tc-detail-hint">The ${test.duration}-minute timer starts as soon as you begin. Progress is auto-saved locally.</p>
    </div>`;
}
function stepDuration(d) { const i = document.getElementById('tcDurationInput'); if (!i) return; i.value = Math.max(1, Math.min(600, (parseInt(i.value, 10) || TS.test.duration) + d)); }
function resetDuration() { const i = document.getElementById('tcDurationInput'); if (i) i.value = TS.test.duration; }
function chosenDurationMin() { const i = document.getElementById('tcDurationInput'); const v = i ? parseInt(i.value, 10) : TS.test.duration; return (!isNaN(v) && v >= 1) ? v : TS.test.duration; }
function initBlankAnswers() { TS.answers = {}; TS.flat.forEach(q => { TS.answers[q.globalIndex] = { selected: null, marked: false, visited: false, timeMs: 0 }; }); }
function startFreshTest() { clearSavedProgress(); initBlankAnswers(); TS.mode = 'test'; TS.currentIndex = 0; TS.activeSection = 0; TS.remainingSec = chosenDurationMin() * 60; TS.startedAt = Date.now(); TS.endedAt = 0; TS.qEnterAt = Date.now(); TS.result = null; openRunner(); startTimer(); }
function resumeTest() { const s = getSavedProgress(); if (!s) return; initBlankAnswers(); Object.keys(s.answers || {}).forEach(k => { if (TS.answers[k]) TS.answers[k] = s.answers[k]; }); TS.mode = 'test'; TS.currentIndex = s.currentIndex || 0; TS.activeSection = TS.flat[TS.currentIndex] ? TS.flat[TS.currentIndex].sectionIndex : 0; TS.remainingSec = s.remainingSec || (TS.test.duration * 60); TS.startedAt = s.startedAt || Date.now(); TS.qEnterAt = Date.now(); openRunner(); startTimer(); }
function startTimer() { stopTimer(); updateTimerUi(); TS.timerId = setInterval(() => { if (TS.mode !== 'test') { stopTimer(); return; } TS.remainingSec = Math.max(0, TS.remainingSec - 1); updateTimerUi(); if (TS.remainingSec % 5 === 0) saveProgress(); if (TS.remainingSec <= 0) { stopTimer(); alert('Time is up! Your test has been submitted automatically.'); doSubmit(); } }, 1000); }
function stopTimer() { if (TS.timerId) { clearInterval(TS.timerId); TS.timerId = null; } }
function updateTimerUi() { const el = document.getElementById('trTimer'); if (!el) return; el.innerHTML = `<span class="tr-clock-ico">⏱</span>${formatClock(TS.remainingSec)}`; el.classList.toggle('low', TS.remainingSec <= 300); }
function flushQuestionTime() { if (TS.mode !== 'test' || !TS.qEnterAt) return; const now = Date.now(), rec = TS.answers[TS.currentIndex]; if (rec) rec.timeMs = (rec.timeMs || 0) + Math.max(0, now - TS.qEnterAt); TS.qEnterAt = now; }
function openRunner() { showScreen('scRunner'); renderRunnerHeader(); renderQuestion(); renderSidePanel(); }
function renderRunnerHeader() {
    const t = document.getElementById('trTimer'), ti = document.getElementById('trTitle'), sb = document.getElementById('trSubmitBtn');
    if (ti) ti.textContent = TS.test.name;
    if (TS.mode === 'test') { if (t) t.style.display = ''; if (sb) { sb.textContent = 'Submit'; sb.className = 'tr-submit'; sb.onclick = confirmSubmit; } }
    else { if (t) t.style.display = 'none'; if (sb) { sb.textContent = '← Results'; sb.className = 'tr-submit ghost'; sb.onclick = () => showScreen('scResults'); } }
}
function questionOutcome(idx) { const q = TS.flat[idx], r = TS.answers[idx] || {}; if (r.selected === null || r.selected === undefined) return 'skipped'; return r.selected === q.correct ? 'correct' : 'incorrect'; }
function getQImages(q) { if (Array.isArray(q.images) && q.images.length) return q.images; return q.image_url ? [q.image_url] : []; }
function renderQuestion() {
    const main = document.getElementById('trMain'); if (!main || !TS.flat.length) return;
    const idx = TS.currentIndex, q = TS.flat[idx], rec = TS.answers[idx] || {};
    if (TS.mode === 'test') rec.visited = true;
    TS.activeSection = q.sectionIndex;
    const live = TS.mode === 'test', outcome = live ? null : questionOutcome(idx), bookmarked = TS.bookmarks.has(q.id);
    const qImgs = getQImages(q);
    const optImgs = Array.isArray(q.optionImages) ? q.optionImages : [];
    const options = q.options || ['A', 'B', 'C', 'D'];
    const isCompact = !optImgs.some(Boolean) && options.every(o => !o || String(o).replace(/<[^>]*>/g, '').trim().length <= 15);
    const splitQ = qImgs.length > 0 ? splitOptTable(renderRichHtml(q.question || ''), q) : { stemHtml: renderRichHtml(q.question || ''), optTableHtml: '' };

    const optsHtml = options.map((optText, i) => {
        const badge = LETTERS[i] || String(i + 1), cleanText = String(optText || '').trim(), oi = optImgs[i] || null;
        const isBlank = !oi && (!cleanText || /^[A-D1-4]$/i.test(cleanText));
        let state = '', flag = '';
        if (live) { if (rec.selected === i) state = 'selected'; }
        else { const ic = q.correct === i, ch = rec.selected === i; if (ic && ch) { state = 'correct'; flag = 'Correct (Marked By You)'; } else if (ic) { state = 'correct'; flag = 'Correct (Not Marked By You)'; } else if (ch) { state = 'incorrect'; flag = 'Incorrect (Marked By You)'; } }
        return `<button type="button" class="opt ${state}" ${live ? `onclick="selectOption(${i})"` : 'disabled'}><span class="opt-key">${esc(badge)}</span><span class="opt-body">${!isBlank && cleanText ? `<span class="opt-text">${renderRichHtml(cleanText)}</span>` : ''}${oi ? `<img class="q-image loaded" style="max-height:180px;margin-top:0.35rem;" src="${esc(oi)}" onclick="event.stopPropagation();openZoom(this.src)">` : ''}${flag ? `<span class="opt-flag">${flag}</span>` : ''}</span></button>`;
    }).join('');

    let expHtml = '';
    if (!live) {
        const hasExp = !!(q.explanation && String(q.explanation).trim()), expImg = q.explanation_image || (Array.isArray(q.explanation_images) && q.explanation_images[0]) || null;
        if (!hasExp && !expImg) expHtml = `<div class="q-explain empty">No explanation was provided for this question.</div>`;
        else expHtml = `<div class="q-explain"><h4>💡 Explanation / Solution</h4>${hasExp ? `<div class="q-explain-text">${renderRichHtml(q.explanation)}</div>` : ''}${expImg ? `<div class="q-explain-img-wrap ${_loadedUrls.has(expImg) ? '' : 'is-loading'}"><img class="q-explain-img ${_loadedUrls.has(expImg) ? 'loaded' : ''}" src="${esc(expImg)}" alt="Solution" onload="onImgLoad(this)" onclick="openZoom(this.src)"></div>` : ''}</div>`;
    }

    main.innerHTML = `<div class="q-card">
        <div class="q-card-top"><div class="q-no">Q. ${q.globalNumber}</div><div class="q-top-actions">
        ${!live ? `<span class="q-time-badge">⏱ ${formatShortDuration(rec.timeMs || 0)}</span>` : ''}
        ${outcome ? `<span class="q-outcome ${outcome}">${outcome === 'correct' ? '✔ Correct' : outcome === 'incorrect' ? '✘ Incorrect' : '— Skipped'}</span>` : ''}
        ${live ? `<button class="q-mark-btn ${rec.marked ? 'on' : ''}" onclick="toggleMark()">🚩 ${rec.marked ? 'Marked' : 'Mark for Review'}</button>` : ''}
        <button class="q-bm-btn ${bookmarked ? 'on' : ''}" onclick="toggleBookmark()" title="Bookmark question">🔖</button></div></div>
        <div class="q-tags"><span class="q-section-tag">${esc(q.sectionIcon)} ${esc(q.sectionName)}</span><span class="q-marks">+${q.marking.correct} / ${q.marking.incorrect}</span>${!live && q.sub_category ? `<span class="q-topic-tag">${esc(q.sub_category)} · ${esc(q.source || '')}</span>` : ''}</div>
        ${splitQ.stemHtml ? `<div class="q-text">${splitQ.stemHtml}</div>` : ''}
        ${qImgs.map(u => `<div class="q-image-wrap ${_loadedUrls.has(u) || u.startsWith('data:') ? '' : 'is-loading'}">${_loadedUrls.has(u) || u.startsWith('data:') ? '' : '<div class="image-skeleton-shimmer"><span>🖼️ Loading diagram...</span></div>'}<img class="q-image loaded" src="${esc(u)}" alt="Question ${q.globalNumber}" onload="onImgLoad(this)" onclick="openZoom(this.src)"></div>`).join('')}
        ${splitQ.optTableHtml ? `<div class="q-text">${splitQ.optTableHtml}</div>` : ''}
        <div class="q-options ${isCompact ? 'q-options-grid-2col' : ''}">${optsHtml}</div>
        ${live && rec.selected !== null && rec.selected !== undefined ? `<button class="q-clear-btn" onclick="clearAnswer()">Clear response</button>` : ''}
        ${expHtml}
    </div>`;
    typeset(main); updateFooter(); renderSectionTabs(); renderGrid(); preloadUpcoming(idx, 5);
}
function onImgLoad(img) { if (img && img.src) _loadedUrls.add(img.src); img.classList.add('loaded'); const w = img.parentElement; if (w) { w.classList.remove('is-loading'); const s = w.querySelector('.image-skeleton-shimmer'); if (s) s.remove(); } }
function preloadUpcoming(c, n) { for (let i = 1; i <= n; i++) { const q = TS.flat[c + i]; if (!q) continue; [...getQImages(q), q.explanation_image].forEach(u => { if (u && !u.startsWith('data:') && !_preloadedUrls.has(u)) { _preloadedUrls.add(u); const im = new Image(); im.onload = () => _loadedUrls.add(u); im.src = u; } }); } }
function selectOption(i) { if (TS.mode !== 'test') return; const r = TS.answers[TS.currentIndex]; r.selected = r.selected === i ? null : i; saveProgress(); renderQuestion(); }
function clearAnswer() { if (TS.mode !== 'test') return; TS.answers[TS.currentIndex].selected = null; saveProgress(); renderQuestion(); }
function toggleMark() { if (TS.mode !== 'test') return; const r = TS.answers[TS.currentIndex]; r.marked = !r.marked; saveProgress(); renderQuestion(); }
function toggleBookmark() { const q = TS.flat[TS.currentIndex]; if (!q) return; TS.bookmarks.has(q.id) ? TS.bookmarks.delete(q.id) : TS.bookmarks.add(q.id); saveBookmarks(); renderQuestion(); }
function goToQuestion(idx) { if (idx < 0 || idx >= TS.flat.length) return; flushQuestionTime(); TS.currentIndex = idx; TS.qEnterAt = Date.now(); renderQuestion(); closeMobileGrid(); window.scrollTo({ top: 0, behavior: 'smooth' }); }
function prevQuestion() { goToQuestion(TS.currentIndex - 1); }
function nextQuestion() { goToQuestion(TS.currentIndex + 1); }
function handleFooterNext() { if (TS.mode === 'test' && TS.currentIndex === TS.flat.length - 1) confirmSubmit(); else nextQuestion(); }
function updateFooter() {
    const p = document.getElementById('trPrev'), n = document.getElementById('trNext');
    if (p) p.disabled = TS.currentIndex === 0;
    if (n) { const last = TS.currentIndex === TS.flat.length - 1; if (TS.mode === 'test' && last) { n.textContent = 'Submit Test ✓'; n.className = 'tr-nav-btn next submit'; n.disabled = false; } else { n.textContent = 'Next ›'; n.className = 'tr-nav-btn next'; n.disabled = last; } }
}
function switchSection(si) { const f = TS.flat.find(q => q.sectionIndex === si); if (f) goToQuestion(f.globalIndex); }
function renderSidePanel() { renderSectionTabs(); renderFilters(); renderLegend(); renderGrid(); }
function renderSectionTabs() { const el = document.getElementById('trTabs'); if (!el) return; el.innerHTML = TS.test.sections.map((s, si) => `<button class="tr-tab ${si === TS.activeSection ? 'active' : ''}" onclick="switchSection(${si})">${esc(s.name)}</button>`).join(''); }
function renderFilters() { const el = document.getElementById('trFilters'); if (!el) return; if (TS.mode === 'test') { el.innerHTML = ''; return; } const fs = [{ id: 'all', label: 'All' }, { id: 'correct', label: '✔ Correct' }, { id: 'incorrect', label: '✘ Incorrect' }, { id: 'skipped', label: '— Skipped' }, { id: 'bookmarked', label: '🔖 Saved' }]; el.innerHTML = fs.map(f => `<button class="tr-chip ${TS.analysisFilter === f.id ? 'active' : ''}" onclick="setFilter('${f.id}')">${f.label}</button>`).join(''); }
function setFilter(id) { TS.analysisFilter = id; renderFilters(); renderGrid(); }
function renderLegend() { const el = document.getElementById('trLegend'); if (!el) return; el.innerHTML = TS.mode === 'test' ? `<span class="tr-legend-item"><i class="dot answered"></i>Answered</span><span class="tr-legend-item"><i class="dot visited"></i>Not Answered</span><span class="tr-legend-item"><i class="dot marked"></i>Marked</span><span class="tr-legend-item"><i class="dot unvisited"></i>Not Visited</span>` : `<span class="tr-legend-item"><i class="dot answered"></i>Correct</span><span class="tr-legend-item"><i class="dot wrong"></i>Incorrect</span><span class="tr-legend-item"><i class="dot unvisited"></i>Skipped</span>`; }
function renderGrid() {
    const el = document.getElementById('trGrid'); if (!el) return;
    const secQs = TS.flat.filter(q => q.sectionIndex === TS.activeSection), live = TS.mode === 'test';
    const items = secQs.filter(q => live || TS.analysisFilter === 'all' ? true : TS.analysisFilter === 'bookmarked' ? TS.bookmarks.has(q.id) : questionOutcome(q.globalIndex) === TS.analysisFilter);
    if (!items.length) { el.innerHTML = `<div class="tr-grid-empty">No matching questions in this section.</div>`; return; }
    el.innerHTML = items.map(q => { const r = TS.answers[q.globalIndex] || {}, has = r.selected !== null && r.selected !== undefined; let cls = ''; if (live) { if (r.marked && has) cls = 'marked-answered'; else if (r.marked) cls = 'marked'; else if (has) cls = 'answered'; else if (r.visited) cls = 'visited'; } else { const o = questionOutcome(q.globalIndex); if (o === 'correct') cls = 'answered'; else if (o === 'incorrect') cls = 'wrong'; } return `<button class="tr-cell ${cls} ${q.globalIndex === TS.currentIndex ? 'current' : ''}" onclick="goToQuestion(${q.globalIndex})">${q.globalNumber}</button>`; }).join('');
}
function toggleMobileGrid() { document.getElementById('trSide').classList.toggle('open'); document.getElementById('trSideOverlay').classList.toggle('active'); }
function closeMobileGrid() { const s = document.getElementById('trSide'), o = document.getElementById('trSideOverlay'); if (s) s.classList.remove('open'); if (o) o.classList.remove('active'); }
function confirmSubmit() {
    flushQuestionTime();
    const ans = TS.flat.filter(q => TS.answers[q.globalIndex].selected !== null && TS.answers[q.globalIndex].selected !== undefined).length;
    const mk = TS.flat.filter(q => TS.answers[q.globalIndex].marked).length;
    document.getElementById('tcModalBody').innerHTML = `<div class="tc-modal-stats"><div><span class="v">${ans}</span><span class="l">Answered</span></div><div><span class="v">${TS.flat.length - ans}</span><span class="l">Not answered</span></div><div><span class="v">${mk}</span><span class="l">Marked</span></div></div>`;
    document.getElementById('tcModal').classList.add('active');
}
function closeSubmitModal() { document.getElementById('tcModal').classList.remove('active'); TS.qEnterAt = Date.now(); }
function computeResult() {
    let score = 0, maxScore = 0, correct = 0, incorrect = 0, skipped = 0, totalTimeMs = 0;
    const secMap = TS.test.sections.map(s => ({ name: s.name, icon: s.icon || '📘', total: s.questions.length, correct: 0, incorrect: 0, skipped: 0, score: 0, maxScore: 0, timeMs: 0 }));
    TS.flat.forEach(q => {
        const r = TS.answers[q.globalIndex] || {}, sec = secMap[q.sectionIndex], pos = q.marking.correct, neg = q.marking.incorrect;
        maxScore += pos; sec.maxScore += pos; totalTimeMs += r.timeMs || 0; sec.timeMs += r.timeMs || 0;
        if (r.selected === null || r.selected === undefined) { skipped++; sec.skipped++; }
        else if (r.selected === q.correct) { correct++; sec.correct++; score += pos; sec.score += pos; }
        else { incorrect++; sec.incorrect++; score += neg; sec.score += neg; }
    });
    const att = correct + incorrect;
    return { score, maxScore, correct, incorrect, skipped, accuracy: att ? (correct / att) * 100 : 0, totalTimeMs, sections: secMap };
}
function doSubmit() { flushQuestionTime(); closeSubmitModal(); stopTimer(); TS.endedAt = Date.now(); TS.mode = 'analysis'; TS.result = computeResult(); TS.result.submittedAt = TS.endedAt; clearSavedProgress(); recordAttempt(TS.result); renderResults(); showScreen('scResults'); }
function renderResults() {
    const el = document.getElementById('resultsBody'), r = TS.result; if (!el || !r) return;
    el.innerHTML = `<div class="rs-banner"><div class="rs-banner-label">Your Score</div><div class="rs-banner-score">${r.score} <span>Out of ${r.maxScore}</span></div><div class="rs-banner-test">${esc(TS.test.name)}</div></div>
    <div class="rs-stats"><div class="rs-stat correct"><div class="rs-stat-ico">✔</div><div class="rs-stat-v">${r.correct}</div><div class="rs-stat-l">Correct</div></div><div class="rs-stat wrong"><div class="rs-stat-ico">✘</div><div class="rs-stat-v">${r.incorrect}</div><div class="rs-stat-l">Incorrect</div></div><div class="rs-stat skip"><div class="rs-stat-ico">—</div><div class="rs-stat-v">${r.skipped}</div><div class="rs-stat-l">Skipped</div></div><div class="rs-stat acc"><div class="rs-stat-ico">🎯</div><div class="rs-stat-v">${r.accuracy.toFixed(1)}%</div><div class="rs-stat-l">Accuracy</div></div><div class="rs-stat time"><div class="rs-stat-ico">⏱</div><div class="rs-stat-v">${formatClock(r.totalTimeMs / 1000)}</div><div class="rs-stat-l">Time Taken</div></div></div>
    <h2 class="rs-heading">Section-wise Analysis</h2><div class="rs-table-wrap"><table class="rs-table"><thead><tr><th>Section</th><th>Correct</th><th>Score</th></tr></thead><tbody>${r.sections.map(s => `<tr><td><span class="rs-sec-name">${esc(s.icon)} ${esc(s.name)}</span><span class="rs-sec-sub">${s.incorrect} incorrect · ${s.skipped} skipped · ${formatShortDuration(s.timeMs)}</span></td><td class="rs-num">${s.correct} / ${s.total}</td><td class="rs-num rs-score">${s.score} <span>/ ${s.maxScore}</span></td></tr>`).join('')}</tbody></table></div>
    <div class="rs-actions"><button class="btn btn-ghost tc-big-btn" onclick="goHome()">← Back to Start</button><button class="btn btn-primary tc-big-btn" onclick="openAnalysis()">🔍 Show Detailed Analysis</button></div>
    <div class="rs-actions" style="margin-top:0.75rem;justify-content:center;"><button class="btn btn-primary btn-sm" onclick="downloadSummaryPdf(this)">📊 Download Summary Report (PDF)</button><button class="btn btn-ghost btn-sm" onclick="downloadPdf(false, this)">📄 Question Paper (PDF)</button><button class="btn btn-ghost btn-sm" onclick="downloadPdf(true, this)">📘 Paper + Solutions (PDF)</button><button class="btn btn-ghost btn-sm" onclick="downloadTestJson()">⬇️ Download Test JSON</button></div>`;
}
function openAnalysis() { TS.mode = 'analysis'; TS.analysisFilter = 'all'; TS.currentIndex = 0; TS.activeSection = 0; openRunner(); }
function openAttemptAnalysis(no) { const a = getAttempts().find(x => x.attemptNo === no); if (!a) return; initBlankAnswers(); Object.keys(a.answers || {}).forEach(k => { if (TS.answers[k]) TS.answers[k] = a.answers[k]; }); TS.endedAt = a.submittedAt || Date.now(); TS.result = a.result; TS.mode = 'analysis'; renderResults(); showScreen('scResults'); }
function goHome() { stopTimer(); TS.mode = 'idle'; renderStartScreen(); showScreen('scInstructions'); }
function openSyllabusModal() { const b = document.getElementById('syllabusModalContent'); if (b && TS.test && TS.test.syllabus) b.textContent = TS.test.syllabus.content; document.getElementById('syllabusModal').classList.add('active'); }
function closeSyllabusModal() { document.getElementById('syllabusModal').classList.remove('active'); }
function openZoom(src) { const ov = document.getElementById('imgZoomOverlay'), im = document.getElementById('imgZoomTarget'); if (!ov || !im) return; im.src = src; ov.classList.add('active'); }
function closeZoom() { const ov = document.getElementById('imgZoomOverlay'); if (ov) ov.classList.remove('active'); }
function downloadTestJson() { const b = new Blob([JSON.stringify(TS.test, null, 2)], { type: 'application/json' }); const u = URL.createObjectURL(b); const a = document.createElement('a'); a.href = u; a.download = '__SLUG__.json'; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(u), 1000); }
function formatPrintDate(ts) { const d = ts ? new Date(ts) : new Date(), mo = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']; return `${String(d.getDate()).padStart(2,'0')}/${mo[d.getMonth()]}/${d.getFullYear()}`; }
function setDynamicPrintPageCss(topLeft, topRight) {
    let s = document.getElementById('dynamicPrintPageCss'); if (!s) { s = document.createElement('style'); s.id = 'dynamicPrintPageCss'; document.head.appendChild(s); }
    const l = String(topLeft || '').replace(/"/g, '\\"'), r = String(topRight || '').replace(/"/g, '\\"');
    s.textContent = `@page { size: A4 portrait; margin: 15mm 11mm 13mm 11mm; @top-left { content: "${l}"; font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.5pt; font-weight: 700; border-bottom: 1.5px solid #000; padding-bottom: 3px; } @top-center { content: ""; border-bottom: 1.5px solid #000; padding-bottom: 3px; } @top-right { content: "${r}"; font-family: 'Segoe UI', Arial, sans-serif; font-size: 8.5pt; font-weight: 700; border-bottom: 1.5px solid #000; padding-bottom: 3px; } @bottom-center { content: "[" counter(page) "]"; font-family: 'Times New Roman', serif; font-size: 8.5pt; font-weight: 600; } } @page :first { margin: 11mm; @top-left { content: none; border: none; } @top-center { content: none; border: none; } @top-right { content: none; border: none; } @bottom-center { content: none; } }`;
}
function waitForSheetImages(sheet, ms = 12000) { const p = Array.from(sheet.querySelectorAll('img')).filter(i => !i.complete); if (!p.length) return Promise.resolve(); return new Promise(res => { let d = 0; const t = setTimeout(res, ms); p.forEach(i => { const f = () => { if (++d >= p.length) { clearTimeout(t); res(); } }; i.addEventListener('load', f, { once: true }); i.addEventListener('error', f, { once: true }); }); }); }
async function prepareAndPrint(html, btn, tl, tr) { const sh = document.getElementById('printSheet'); if (!sh) return; const o = btn ? btn.textContent : ''; if (btn) { btn.disabled = true; btn.textContent = '⏳ Preparing PDF...'; } try { setDynamicPrintPageCss(tl, tr); sh.innerHTML = html; await typeset(sh); await waitForSheetImages(sh); await new Promise(r => setTimeout(r, 150)); window.print(); } finally { if (btn) { btn.disabled = false; btn.textContent = o; } } }
function renderPrintQuestion(q, mode, rec) {
    const qNo = q.globalNumber || q.question_number, imgs = getQImages(q), expImg = q.explanation_image || null, opts = q.options || [], optImgs = Array.isArray(q.optionImages) ? q.optionImages : [];
    const hasText = opts.some(o => o && !/^[A-D1-4]$/i.test(String(o).trim())) || optImgs.some(Boolean);
    const cl = LETTERS[q.correct] !== undefined ? LETTERS[q.correct] : String(q.correct), sel = rec && rec.selected !== null && rec.selected !== undefined ? rec.selected : null, ul = sel !== null ? (LETTERS[sel] || String(sel)) : null;
    let st = ''; if (mode === 'summary') { const cls = sel === null ? 'skipped' : sel === q.correct ? 'correct' : 'incorrect'; const lbl = sel === null ? '— Skipped (0)' : sel === q.correct ? `✔ Correct (+${q.marking.correct})` : `✘ Wrong (${q.marking.incorrect})`; st = `<div class="pr-q-status-row"><span class="pr-status-pill ${cls}">${lbl}</span><span class="pr-q-time">⏱ ${formatShortDuration((rec && rec.timeMs) || 0)}</span></div>`; }
    const oh = hasText ? `<div class="pr-opts">${opts.map((o, i) => { let c = ''; if (mode === 'summary') { if (i === q.correct) c = 'is-correct'; else if (i === sel) c = 'is-wrong'; } else if (mode === 'solutions' && i === q.correct) c = 'is-correct'; return `<div class="pr-opt-item ${c}"><span>(${esc(LETTERS[i] || i + 1)})</span><span>${renderRichHtml(o)}${optImgs[i] ? `<img src="${esc(optImgs[i])}">` : ''}</span></div>`; }).join('')}</div>` : '';
    const sh = (mode === 'solutions' || mode === 'summary') ? `<div class="pr-sol-box ${mode === 'summary' ? 'summary-mode' : ''}"><div class="pr-ans-strip">${mode === 'summary' ? `<span class="pr-ans-chip ${sel === null ? 'you-skip' : sel === q.correct ? 'you-correct' : 'you-wrong'}">Marked: ${ul ? `(${esc(ul)})` : 'Skipped'}</span> | ` : ''}<span class="pr-ans-chip key">Ans. (${esc(cl)})</span></div>${q.explanation ? `<div class="pr-sol-body"><strong>Sol.</strong> ${renderRichHtml(q.explanation)}</div>` : ''}${expImg ? `<img class="pr-sol-img" src="${esc(expImg)}">` : ''}</div>` : '';
    return `<div class="pr-q"><span class="pr-q-num">${qNo}.</span>${st}${q.question ? `<div class="pr-q-body">${renderRichHtml(q.question)}</div>` : ''}${imgs.map(u => `<img src="${esc(u)}">`).join('')}${oh}${sh}</div>`;
}
function buildPrintSectionsHtml(mode, sylMap) {
    let html = '', cur = 0; const secs = TS.test.sections || [];
    secs.forEach((sec, si) => { const c = (sec.questions || []).length; html += `<div class="pr-section-page ${si > 0 ? 'new-page' : ''}"><div class="pr-sec-banner"><span class="pr-sec-name">${esc(sec.name)} (Q. ${cur + 1} – ${cur + c})</span>${sylMap && sylMap[sec.name] ? `<span class="pr-sec-meta">${esc(sylMap[sec.name])}</span>` : ''}</div><div class="pr-multicol">`; (sec.questions || []).forEach(q => { const fq = TS.flat[cur] || { ...q, globalNumber: cur + 1, globalIndex: cur }; html += renderPrintQuestion(fq, mode, mode === 'summary' ? (TS.answers[fq.globalIndex] || {}) : null); cur++; }); if (si === secs.length - 1) html += `<div class="pr-end-mark">▪ ▪ ▪</div>`; html += `</div></div>`; });
    return html;
}
function downloadPdf(incSol, btn) {
    const tot = TS.flat.length, maxM = TS.flat.reduce((s, q) => s + q.marking.correct, 0), pos = (TS.test.marking && TS.test.marking.correct) || 4, neg = Math.abs((TS.test.marking && TS.test.marking.incorrect) || -1), dM = TS.test.duration || 180;
    const rows = parseSyllabusRows(), map = {}; rows.forEach(r => { map[r.subject] = r.topics.join(', '); });
    if (!incSol) {
        const cov = `<div class="pr-cover"><div class="pr-cover-top"><div class="pr-code-wrap"><div class="pr-code-lbl">Test Code</div><div class="pr-code-box">01</div></div><div class="pr-cover-title-wrap"><div class="pr-cover-title">${esc(TS.test.displayName || TS.test.name)}</div><div class="pr-cover-subtitle">Practice Test</div></div><div class="pr-code-wrap"><div class="pr-code-lbl">SET</div><div class="pr-code-box">01</div></div></div><div class="pr-cover-banner"><span class="pr-banner-pill">DURATION: ${dM} Minutes</span><span class="pr-banner-mid">CUSTOM TEST</span><span class="pr-banner-pill">M. MARKS: ${maxM}</span></div><div class="pr-cover-date">DATE: ${formatPrintDate()}</div><div class="pr-cover-sec-h ul">SYLLABUS</div><table class="pr-syl-table"><tbody>${rows.map(r => `<tr><td class="pr-syl-subj">${esc(r.subject)}:</td><td class="pr-syl-topics">${esc(r.topics.join(', '))}</td></tr>`).join('')}</tbody></table><div class="pr-cover-sec-h">GENERAL INSTRUCTIONS:</div><ol class="pr-instr-list"><li>Total Questions: <strong>${tot}</strong> · Duration: <strong>${dM} min</strong> · Max Marks: <strong>${maxM}</strong>.</li><li>Each correct answer carries <strong>+${pos}</strong> marks and each wrong answer deducts <strong>${neg}</strong> mark(s).</li></ol><div class="pr-dashed-rule"></div><div class="pr-fill-row"><span>Name:</span><span class="pr-fill-line"></span></div><div class="pr-fill-row"><span>Roll Number:</span><span class="pr-fill-line"></span></div></div>`;
        prepareAndPrint(cov + buildPrintSectionsHtml('paper', map), btn, TS.test.name, 'QUESTION PAPER'); return;
    }
    const pc = Math.ceil(tot / 4) || 1;
    const cols = [0,1,2,3].map(ci => `<div class="pr-ak-col">${TS.flat.slice(ci*pc,(ci+1)*pc).map(q => `<div class="pr-ak-item"><span class="pr-ak-no">${q.globalNumber}.</span><span class="pr-ak-ans">(${esc(LETTERS[q.correct] || q.correct)})</span></div>`).join('')}</div>`).join('');
    prepareAndPrint(`<div class="pr-ak-page"><div class="pr-ak-header"><h1>ANSWER KEY — ${esc(TS.test.name)}</h1><span>${tot} Qs · +${pos}/-${neg}</span></div><div class="pr-ak-cols">${cols}</div></div>` + buildPrintSectionsHtml('solutions', map), btn, `${TS.test.name} — Solutions`, 'ANSWER KEY & SOLUTIONS');
}
function downloadSummaryPdf(btn) {
    const r = TS.result; if (!r) return; const tot = TS.flat.length, att = r.correct + r.incorrect, pct = r.maxScore ? ((r.score/r.maxScore)*100).toFixed(1) : '0.0', avg = tot ? Math.round((r.totalTimeMs/1000)/tot) : 0;
    const h = `<div class="pr-sum-page"><div class="pr-sum-header"><div><h1 class="pr-sum-title">TEST PERFORMANCE SUMMARY</h1><div class="pr-sum-sub">${esc(TS.test.name)} · ${tot} Questions</div></div><div class="pr-sum-date"><div>Time: ${formatClock(r.totalTimeMs/1000)}</div></div></div><div class="pr-sum-cards"><div class="pr-sum-card score"><div class="pr-sum-card-v">${r.score}/${r.maxScore}</div><div class="pr-sum-card-l">Score</div><div class="pr-sum-card-s">${pct}%</div></div><div class="pr-sum-card"><div class="pr-sum-card-v">${r.accuracy.toFixed(1)}%</div><div class="pr-sum-card-l">Accuracy</div><div class="pr-sum-card-s">${att}/${tot}</div></div><div class="pr-sum-card correct"><div class="pr-sum-card-v pr-c-green">${r.correct}</div><div class="pr-sum-card-l">Correct</div></div><div class="pr-sum-card wrong"><div class="pr-sum-card-v pr-c-red">${r.incorrect}</div><div class="pr-sum-card-l">Wrong</div></div><div class="pr-sum-card"><div class="pr-sum-card-v pr-c-muted">${r.skipped}</div><div class="pr-sum-card-l">Skipped</div></div><div class="pr-sum-card"><div class="pr-sum-card-v">${avg}s</div><div class="pr-sum-card-l">Avg/Q</div></div></div></div>`;
    prepareAndPrint(h + buildPrintSectionsHtml('summary', null), btn, `${TS.test.name} — Summary`, 'RESPONSE & SOLUTIONS');
}
async function cacheAllImages(btn) {
    const urls = []; const seen = new Set(); TS.flat.forEach(q => [...getQImages(q), q.explanation_image].forEach(u => { if (u && !u.startsWith('data:') && !seen.has(u)) { seen.add(u); urls.push(u); } }));
    if (!urls.length) { btn.textContent = '✅ All Images Offline'; return; }
    btn.disabled = true; let done = 0; for (const u of urls) { await new Promise(res => { const im = new Image(); im.onload = () => { _loadedUrls.add(u); res(); }; im.onerror = () => res(); im.src = u; }); done++; btn.textContent = `⏳ ${done}/${urls.length}`; }
    btn.textContent = `✅ Cached ${urls.length}`; btn.disabled = false;
}
function saveProgress() { if (TS.mode !== 'test') return; try { localStorage.setItem(STORAGE_KEY_PROGRESS, JSON.stringify({ currentIndex: TS.currentIndex, remainingSec: TS.remainingSec, startedAt: TS.startedAt, answers: TS.answers })); } catch (e) {} }
function getSavedProgress() { try { return JSON.parse(localStorage.getItem(STORAGE_KEY_PROGRESS) || 'null'); } catch (e) { return null; } }
function clearSavedProgress() { try { localStorage.removeItem(STORAGE_KEY_PROGRESS); } catch (e) {} }
function discardProgress() { if (!confirm('Discard unfinished test?')) return; clearSavedProgress(); renderStartScreen(); }
function getAttempts() { try { return JSON.parse(localStorage.getItem(STORAGE_KEY_ATTEMPTS) || '[]'); } catch (e) { return []; } }
function recordAttempt(r) { try { const l = getAttempts(); l.push({ attemptNo: l.length + 1, submittedAt: Date.now(), score: r.score, maxScore: r.maxScore, correct: r.correct, incorrect: r.incorrect, skipped: r.skipped, totalTimeMs: r.totalTimeMs, result: r, answers: TS.answers }); localStorage.setItem(STORAGE_KEY_ATTEMPTS, JSON.stringify(l)); } catch (e) {} }
function loadBookmarks() { try { TS.bookmarks = new Set(JSON.parse(localStorage.getItem(STORAGE_KEY_BOOKMARKS) || '[]')); } catch (e) { TS.bookmarks = new Set(); } }
function saveBookmarks() { try { localStorage.setItem(STORAGE_KEY_BOOKMARKS, JSON.stringify(Array.from(TS.bookmarks))); } catch (e) {} }
document.addEventListener('keydown', e => {
    if (e.key === 'Escape') { closeZoom(); closeSyllabusModal(); closeSubmitModal(); closeMobileGrid(); return; }
    if (TS.mode !== 'test' && TS.mode !== 'analysis') return;
    if (e.target && ['INPUT', 'TEXTAREA'].includes(e.target.tagName)) return;
    if (e.key === 'ArrowLeft') prevQuestion(); else if (e.key === 'ArrowRight') nextQuestion();
    else if (TS.mode === 'test') { const k = e.key.toUpperCase(); if (['1','2','3','4'].includes(k)) selectOption(Number(k)-1); else if (['A','B','C','D'].includes(k)) selectOption(LETTERS.indexOf(k)); }
});
window.addEventListener('DOMContentLoaded', initApp);
    </script>
</body>
</html>
"""
