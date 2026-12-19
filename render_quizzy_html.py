"""Generate standalone QUIZZY Question Cafe HTML files from QUIZZY JSON data."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import re
import sys
from pathlib import Path
from typing import Any

_BUNDLED_ASSETS_DIR = Path(__file__).resolve().parent / "quizzy_assets"
_SIBLING_QUIZZY_DIR = Path(__file__).resolve().parent.parent / "QUIZZY"
DEFAULT_QUIZZY_DIR = _BUNDLED_ASSETS_DIR if (_BUNDLED_ASSETS_DIR / "style.css").is_file() else _SIBLING_QUIZZY_DIR
INLINE_IMG_SRC_RE = re.compile(r'<img\b[^>]*\bsrc\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)

CSS_FILES = [
    "style.css",
    "quiz-core.css",
    "quiz-components.css",
]

JS_FILES = [
    "quiz-core.js",
    "quiz-acrolly-render.js",
    "quiz-pyqhub-render.js",
    "quiz-nav.js",
    "quiz-screens.js",
    "quiz-render.js",
    "quiz-test.js",
    "quiz-interact.js",
    "quiz-review.js",
]


def _read_quizzy_asset(quizzy_dir: Path, filename: str) -> str:
    path = quizzy_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing QUIZZY asset: {path}")
    return path.read_text(encoding="utf-8")


def _safe_inline_json(data: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML <script> tag."""
    return json.dumps(data, ensure_ascii=False).replace("</", "<\\/")


def _collect_question_image_refs(quizzy_json: dict[str, Any]) -> list[str]:
    """Collect all unique image references across chapters/topics/questions."""
    refs: list[str] = []
    seen: set[str] = set()

    def add_ref(val: Any) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s and not s.startswith(("data:", "http://", "https://")) and s not in seen:
                seen.add(s)
                refs.append(s)

    for ch in quizzy_json.get("chapters") or []:
        for top in ch.get("topics") or []:
            for q in top.get("questions") or []:
                add_ref(q.get("image_url") or q.get("image"))
                for im in q.get("images") or []:
                    add_ref(im)
                for im in q.get("optionImages") or q.get("option_images") or []:
                    add_ref(im)
                add_ref(q.get("explanation_image"))
                for im in q.get("explanation_images") or []:
                    add_ref(im)
                for field in ("question", "explanation", "passage"):
                    txt = q.get(field)
                    if isinstance(txt, str) and "<img" in txt.lower():
                        for m in INLINE_IMG_SRC_RE.finditer(txt):
                            add_ref(m.group(1))
    return refs


def _build_embedded_images_map(
    quizzy_json: dict[str, Any],
    asset_base_dir: Path | None,
) -> dict[str, str]:
    """Read local referenced image files and encode them as base64 data URIs."""
    if asset_base_dir is None:
        return {}

    embedded: dict[str, str] = {}
    for ref in _collect_question_image_refs(quizzy_json):
        clean_ref = ref.lstrip("./\\")
        candidates = [
            asset_base_dir / clean_ref,
            asset_base_dir / "images" / Path(clean_ref).name,
        ]
        target = next((c for c in candidates if c.is_file()), None)
        if target is None:
            continue
        mime, _ = mimetypes.guess_type(target.name)
        if not mime:
            mime = "image/jpeg"
        b64 = base64.b64encode(target.read_bytes()).decode("ascii")
        embedded[ref] = f"data:{mime};base64,{b64}"
    return embedded


def build_question_cafe_html(
    quizzy_json: dict[str, Any],
    quizzy_dir: Path = DEFAULT_QUIZZY_DIR,
    asset_base_dir: Path | None = None,
    embed_images: bool = True,
) -> str:
    """Build a standalone Question Cafe HTML viewer using QUIZZY's exact CSS and card JS."""
    css_bundle = "\n\n".join(
        f"/* === {fn} === */\n{_read_quizzy_asset(quizzy_dir, fn)}"
        for fn in CSS_FILES
    )
    js_bundle = "\n\n".join(
        f"// === {fn} ===\n{_read_quizzy_asset(quizzy_dir, fn)}"
        for fn in JS_FILES
    )

    logo_svg = _read_quizzy_asset(quizzy_dir, "icons/quizzy-logo.svg")
    logo_data_uri = "data:image/svg+xml;base64," + base64.b64encode(
        logo_svg.encode("utf-8")
    ).decode("ascii")

    title = str(quizzy_json.get("displayName") or quizzy_json.get("name") or "Quizzy — Question Cafe")
    safe_title = (
        title.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    embedded_json = _safe_inline_json(quizzy_json)
    embedded_images = (
        _build_embedded_images_map(quizzy_json, asset_base_dir)
        if embed_images
        else {}
    )
    embedded_images_json = _safe_inline_json(embedded_images)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
    <title>{safe_title} — Question Cafe</title>
    <meta name="theme-color" content="#00bfa5">
    <script>
    (function applySavedThemeNow() {{
        var saved = null;
        try {{ saved = localStorage.getItem('studycafe-theme'); }} catch (e) {{}}
        if (saved !== 'light' && saved !== 'dark') {{
            saved = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
        }}
        document.documentElement.setAttribute('data-theme', saved);
    }})();
    </script>
    <!-- MathJax 3.2.2 with Chemistry (mhchem), Physics (cancel), and NoErrors -->
    <script>
    window.MathJax = {{
        tex: {{
            inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
            displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
            processEscapes: true,
            processEnvironments: true,
            packages: {{'[+]': ['noerrors', 'mhchem', 'cancel', 'enclose']}}
        }},
        loader: {{
            load: ['[tex]/noerrors', '[tex]/mhchem', '[tex]/cancel', '[tex]/enclose']
        }},
        options: {{
            skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
        }},
        chtml: {{
            fontURL: 'https://cdn.jsdelivr.net/npm/mathjax@3/es5/output/chtml/fonts/woff-v2'
        }},
        startup: {{
            typeset: false
        }}
    }};
    </script>
    <script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    <style>
{css_bundle}
    </style>
    <style>
        mjx-container {{ color: inherit; outline: none; scrollbar-width: none !important; -ms-overflow-style: none !important; }}
        mjx-container[jax="CHTML"][display="true"] {{ overflow-x: auto; overflow-y: hidden; padding: 0.25rem 0; margin: 0.5rem 0; max-width: 100%; scrollbar-width: none !important; -ms-overflow-style: none !important; }}
        .math-tex, mjx-container:not([display="true"]) {{ display: inline-block; max-width: 100%; overflow-x: auto; overflow-y: hidden; vertical-align: middle; -webkit-overflow-scrolling: touch; scrollbar-width: none !important; -ms-overflow-style: none !important; }}
        .math-tex::-webkit-scrollbar, mjx-container::-webkit-scrollbar, .katex::-webkit-scrollbar, .katex-display::-webkit-scrollbar, mjx-container[jax="CHTML"][display="true"]::-webkit-scrollbar {{ display: none !important; width: 0 !important; height: 0 !important; background: transparent !important; }}
        .standalone-nav-actions {{ display: flex; align-items: center; gap: 0.5rem; margin-left: auto; }}
        .question-text table th, .question-text table td, .q-text table th, .q-text table td, .explanation-text table th, .explanation-text table td, .q-explain-text table th, .q-explain-text table td {{ word-break: normal !important; overflow-wrap: break-word; }}
        .question-text table.data-table, .explanation-text table.data-table {{ width: 100%; border-collapse: collapse; }}
        .question-text table.data-table th, .explanation-text table.data-table th {{ white-space: nowrap; text-align: left; padding: 0.65rem 0.9rem; }}
        .question-text table.data-table td, .explanation-text table.data-table td {{ width: auto !important; padding: 0.6rem 0.9rem; vertical-align: middle; }}
        .question-text table.data-table td.td-label, .explanation-text table.data-table td.td-label {{ width: auto !important; min-width: 2.5rem !important; text-align: center; }}
        .option-table-after-image {{ margin-top: 0.75rem; }}
        .standalone-pill-btn {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            color: var(--text-primary);
            border-radius: 999px;
            padding: 0.35rem 0.75rem;
            font-size: 0.8rem;
            font-weight: 600;
            cursor: pointer;
            transition: all var(--transition-fast);
        }}
        .standalone-pill-btn:hover {{
            border-color: var(--accent);
            color: var(--accent);
        }}
    </style>
</head>
<body>
    <nav class="navbar">
        <a href="#" class="logo" onclick="openViewerHome(); return false;">
            <img src="{logo_data_uri}" alt="" class="logo-img">
            Quizzy — Question Cafe
        </a>
        <div class="standalone-nav-actions">
            <button type="button" class="standalone-pill-btn" onclick="openModePickerStandalone()" title="Switch One-by-One / Full Scroll / Test Mode">⚡ Modes</button>
            <button type="button" class="standalone-pill-btn" onclick="openTopicFilterStandalone()" title="Filter Topics">📚 Topics</button>
            <button type="button" class="standalone-pill-btn" id="navThemeBtn" onclick="toggleTheme()" title="Toggle Light / Dark Mode">🌙 Theme</button>
        </div>
    </nav>

    <main class="container qc-container">
        <!-- ===== SCREEN 2: CHAPTERS / EXERCISES ===== -->
        <div class="screen" id="screenChapters">
            <section class="quiz-header">
                <div></div>
                <div class="quiz-title-wrap">
                    <div class="quiz-title" id="chapterSubjectTitle">{safe_title}</div>
                </div>
                <div></div>
            </section>
            <div class="chapter-list" id="chapterList"></div>
        </div>

        <!-- ===== SCREEN 2.5: MODE SELECTION ===== -->
        <div class="screen" id="screenModeSelect">
            <section class="quiz-header">
                <div class="quiz-back" id="modeSelectBackBtn" onclick="openViewerHome()">← Back</div>
                <div class="quiz-title-wrap">
                    <div class="quiz-title" id="modeSelectTitle">{safe_title}</div>
                </div>
                <div></div>
            </section>
            <section class="mode-selection">
                <h2>Choose Your Practice Mode</h2>
                <p>Select how you want to attempt the questions</p>
                <div id="modeLangPickerContainer" style="margin: 0.75rem 0; display: flex; justify-content: center;"></div>
                <div class="mode-grid">
                    <div class="mode-card" onclick="selectMode('onebyone')">
                        <div class="mode-icon">🎯</div>
                        <div class="mode-name">One by One</div>
                        <div class="mode-desc">Questions appear one at a time. Click or use key 1-4 to reveal answers. Perfect for focused learning.</div>
                        <div class="mode-badge">Practice</div>
                    </div>
                    <div class="mode-card" onclick="selectMode('fullquiz')">
                        <div class="mode-icon">📜</div>
                        <div class="mode-name">Full Quiz</div>
                        <div class="mode-desc">All questions displayed in a scrollable list. Navigate freely between questions.</div>
                        <div class="mode-badge">Review</div>
                    </div>
                    <div class="mode-card test-mode-card" onclick="selectMode('test')">
                        <div class="mode-icon">⏱️</div>
                        <div class="mode-content">
                            <div class="mode-name">Test Mode</div>
                            <div class="mode-desc">Timed test with topic selection. Get scored and review performance with detailed analysis.</div>
                            <div class="mode-badge">Exam Simulation</div>
                        </div>
                    </div>
                </div>
            </section>
        </div>

        <!-- ===== SCREEN 2.6: TOPIC SELECTION (Practice Modes) ===== -->
        <div class="screen has-fixed-bar" id="screenTopicSelect">
            <div class="quiz-sticky-head">
                <section class="quiz-header">
                    <div class="quiz-back" onclick="showModeSelect()">← Back</div>
                    <div class="quiz-title-wrap">
                        <div class="quiz-title" id="topicSelectTitle">Select Topic</div>
                        <div class="quiz-topic-name" id="topicSelectSubtitle">Questions appear in serial order</div>
                    </div>
                    <div></div>
                </section>
            </div>
            <div class="test-config">
                <h3>📚 Choose a Topic</h3>
                <div class="topic-select-list" id="topicSelectListPractice"></div>
            </div>
            <div class="config-actions sticky-actions" id="topicSelectActions">
                <button class="btn btn-ghost" onclick="showModeSelect()">Cancel</button>
                <button class="btn btn-primary" onclick="startPractice()" disabled>Start Practice → (0 Qs)</button>
            </div>
        </div>

        <!-- ===== SCREEN 2.7: TEST CONFIG ===== -->
        <div class="screen has-fixed-bar" id="screenTestConfig">
            <div class="quiz-sticky-head">
                <section class="quiz-header">
                    <div class="quiz-back" onclick="showModeSelect()">← Back</div>
                    <div class="quiz-title-wrap">
                        <div class="quiz-title">Test Configuration</div>
                    </div>
                    <div></div>
                </section>
            </div>
            <div class="test-config">
                <h3>📚 Select Topics</h3>
                <p style="color:var(--text-muted);font-size:0.85rem;margin-bottom:0.75rem;">Check topics and set how many questions from each</p>
                <div class="topic-select-list" id="topicSelectList"></div>
                <div id="testSummary" style="text-align:center;padding:0.75rem;background:var(--bg-card);border-radius:var(--radius-sm);margin-top:1rem;color:var(--text-muted);font-size:0.9rem;font-weight:600;">
                    Select at least one topic
                </div>
                <div class="question-count-selector" style="margin-top:1.5rem;">
                    <label>⏱️ Timer (minutes)</label>
                    <div class="count-slider-wrap">
                        <input type="number" class="int-input" id="timerInput" min="1" value="30" placeholder="Enter minutes..." style="text-align:center;font-size:1.1rem;font-weight:700;max-width:120px;">
                        <span style="color:var(--text-muted);font-size:0.85rem;">min</span>
                    </div>
                </div>
            </div>
            <div class="config-actions sticky-actions">
                <button class="btn btn-ghost" onclick="showModeSelect()">Cancel</button>
                <button class="btn btn-primary" id="startTestBtn" onclick="updateTestTimeLimit(); startTestMode();" disabled>Start Test →</button>
            </div>
        </div>

        <!-- ===== SCREEN 3: ONE BY ONE QUIZ ===== -->
        <div class="screen" id="screenQuiz">
            <div class="quiz-sticky-head">
                <section class="quiz-header">
                    <div class="quiz-back" onclick="backFromQuiz()">← Back</div>
                    <button class="grid-toggle-btn" id="gridToggleBtn" onclick="toggleQuestionGrid()">
                        <div class="grid-icon"><span></span><span></span><span></span><span></span></div>
                        Grid
                    </button>
                    <div class="quiz-title-wrap">
                        <div class="quiz-title" id="quizChapterTitle">{safe_title}</div>
                        <div class="quiz-topic-name" id="quizTopicName"></div>
                    </div>
                    <div style="display:flex; align-items:center; gap:0.4rem;">
                        <div class="header-lang-pills" id="headerLangPills" style="display:none;">
                            <button class="header-lang-pill active" data-lang="en" onclick="setQuizLanguage('en')">EN</button>
                            <button class="header-lang-pill" data-lang="hi" onclick="setQuizLanguage('hi')">HI</button>
                        </div>
                        <button class="btn btn-ghost btn-sm" onclick="switchQuizViewMode('fullquiz')" title="Switch to Scroll All view" style="padding:0.25rem 0.5rem; font-size:0.75rem;">📜 All</button>
                        <div class="quiz-progress" id="quizProgress">1 / 1</div>
                    </div>
                </section>
                <div class="quiz-context-bar" id="quizContextBar">
                    <span class="quiz-ctx-source" id="quizCtxSource" style="display:none;"></span>
                    <span class="quiz-ctx-sep" id="quizCtxSourceSep" style="display:none;">›</span>
                    <span class="quiz-ctx-chapter" id="quizCtxChapter"></span>
                    <span class="quiz-ctx-sep" id="quizCtxSep">›</span>
                    <span class="quiz-ctx-topic" id="quizCtxTopic"></span>
                    <span class="quiz-ctx-sep" id="quizCtxQNumSep" style="display:none;">›</span>
                    <span class="quiz-ctx-qnum" id="quizCtxQNum" style="display:none;"></span>
                </div>
                <div class="progress-track">
                    <div class="progress-fill" id="progressFill" style="width: 2%"></div>
                </div>
            </div>
            <div class="qc-layout">
                <div class="qc-main">
                    <div id="quizContainer"></div>
                    <div class="quiz-nav">
                        <button class="nav-btn" id="btnPrev" onclick="prevQuestion()" disabled>← Previous</button>
                        <button class="nav-btn" id="btnNext" onclick="nextQuestion()">Next →</button>
                    </div>
                </div>
                <aside class="qc-pc-side" id="qcPcSideQuiz"></aside>
            </div>
        </div>

        <!-- ===== SCREEN 3.5: FULL QUIZ SCROLL ===== -->
        <div class="screen" id="screenFullQuiz">
            <div class="quiz-sticky-head">
                <section class="quiz-header">
                    <div class="quiz-back" onclick="backFromQuiz()">← Back</div>
                    <button class="grid-toggle-btn" id="fullGridToggleBtn" onclick="toggleQuestionGrid()">
                        <div class="grid-icon"><span></span><span></span><span></span><span></span></div>
                        Grid
                    </button>
                    <div class="quiz-title-wrap">
                        <div class="quiz-title" id="fullQuizTitle">{safe_title}</div>
                        <div class="quiz-topic-name" id="fullQuizTopicName"></div>
                    </div>
                    <div style="display:flex; align-items:center; gap:0.4rem;">
                        <div class="header-lang-pills" id="fullHeaderLangPills" style="display:none;">
                            <button class="header-lang-pill active" data-lang="en" onclick="setQuizLanguage('en')">EN</button>
                            <button class="header-lang-pill" data-lang="hi" onclick="setQuizLanguage('hi')">HI</button>
                        </div>
                        <button class="btn btn-ghost btn-sm" onclick="switchQuizViewMode('onebyone')" title="Switch to One by One view" style="padding:0.25rem 0.5rem; font-size:0.75rem;">🎯 1-by-1</button>
                        <div class="quiz-progress" id="fullQuizProgress">0 / 1</div>
                    </div>
                </section>
                <div class="quiz-context-bar" id="fullQuizContextBar">
                    <span class="quiz-ctx-source" id="fullQuizCtxSource" style="display:none;"></span>
                    <span class="quiz-ctx-sep" id="fullQuizCtxSourceSep" style="display:none;">›</span>
                    <span class="quiz-ctx-chapter" id="fullQuizCtxChapter"></span>
                    <span class="quiz-ctx-sep" id="fullQuizCtxSep">›</span>
                    <span class="quiz-ctx-topic" id="fullQuizCtxTopic"></span>
                    <span class="quiz-ctx-sep" id="fullQuizCtxQNumSep" style="display:none;">›</span>
                    <span class="quiz-ctx-qnum" id="fullQuizCtxQNum" style="display:none;"></span>
                </div>
                <div class="progress-track">
                    <div class="progress-fill" id="fullProgressFill" style="width: 0%"></div>
                </div>
            </div>
            <div class="qc-layout">
                <div class="qc-main">
                    <div class="full-quiz-container" id="fullQuizContainer"></div>
                </div>
                <aside class="qc-pc-side" id="qcPcSideFullQuiz"></aside>
            </div>
        </div>

        <!-- ===== SCREEN 3.7: TEST MODE ===== -->
        <div class="screen" id="screenTestMode">
            <div class="quiz-sticky-head">
                <section class="quiz-header">
                    <div class="quiz-back" onclick="confirmEndTest()">← End Test</div>
                    <button class="grid-toggle-btn" id="testGridToggleBtn" onclick="toggleQuestionGrid()">
                        <div class="grid-icon"><span></span><span></span><span></span><span></span></div>
                        Grid
                    </button>
                    <div class="quiz-title-wrap">
                        <div class="quiz-title" id="testChapterTitle">{safe_title}</div>
                    </div>
                    <div style="display:flex; align-items:center; gap:0.4rem;">
                        <div class="header-lang-pills" id="testHeaderLangPills" style="display:none;">
                            <button class="header-lang-pill active" data-lang="en" onclick="setQuizLanguage('en')">EN</button>
                            <button class="header-lang-pill" data-lang="hi" onclick="setQuizLanguage('hi')">HI</button>
                        </div>
                        <div class="quiz-timer" id="testTimer">30:00</div>
                        <div class="quiz-progress" id="testProgress">0 / 20</div>
                    </div>
                </section>
                <div class="quiz-context-bar" id="testContextBar">
                    <span class="quiz-ctx-chapter" id="testCtxChapter"></span>
                    <span class="quiz-ctx-sep">⏱</span>
                    <span class="quiz-ctx-topic" id="testCtxInfo">Test in Progress</span>
                </div>
                <div class="progress-track">
                    <div class="progress-fill" id="testProgressFill" style="width: 0%"></div>
                </div>
            </div>
            <div class="qc-layout">
                <div class="qc-main">
                    <div class="test-question-list" id="testQuestionList"></div>
                    <div class="test-submit-bar">
                        <div class="test-answered-count">
                            Answered: <span class="count" id="testAnsweredCount">0</span> / <span id="testTotalCount">20</span>
                        </div>
                        <button class="test-submit-btn" onclick="submitTest()">Submit Test</button>
                    </div>
                </div>
                <aside class="qc-pc-side" id="qcPcSideTestMode"></aside>
            </div>
        </div>

        <!-- ===== QUESTION GRID OVERLAY ===== -->
        <div class="question-grid-overlay" id="gridOverlay" onclick="toggleQuestionGrid()"></div>
        <div class="question-grid-panel" id="gridPanel">
            <div class="grid-panel-header">
                <h3>📋 Question Navigator</h3>
                <div class="grid-close" onclick="toggleQuestionGrid()">✕</div>
            </div>
            <div class="grid-panel-body" id="gridPanelBody"></div>
        </div>

        <!-- ===== SCREEN 4: RESULTS ===== -->
        <div class="screen" id="screenResults">
            <section class="results-hero">
                <h1>Quiz Complete! 🎉</h1>
            </section>
            <div class="results-card">
                <div class="results-score-big" id="resultsScore">0</div>
                <div class="results-label" id="resultsLabel">out of 0 correct</div>
                <div class="results-percentage" id="resultsPercentage">0%</div>
                <div class="results-time" id="resultsTime">Time taken: 00:00</div>
                <div class="results-stats-row">
                    <div class="results-stat-box">
                        <div class="value correct" id="statCorrect">0</div>
                        <div class="label">Correct</div>
                    </div>
                    <div class="results-stat-box">
                        <div class="value wrong" id="statWrong">0</div>
                        <div class="label">Wrong</div>
                    </div>
                    <div class="results-stat-box">
                        <div class="value skipped" id="statSkipped">0</div>
                        <div class="label">Skipped</div>
                    </div>
                </div>
                <div class="results-actions">
                    <button class="btn btn-primary" onclick="reviewTest()">🔍 Review Answers</button>
                    <button class="btn btn-primary" onclick="restartQuiz()">🔄 Retry</button>
                    <button class="btn btn-ghost" onclick="openViewerHome()">← Choose Another Exercise</button>
                </div>
            </div>
        </div>

        <!-- ===== SCREEN 5: REVIEW MODE ===== -->
        <div class="screen" id="screenReview">
            <section class="quiz-header">
                <div class="quiz-back" onclick="showResults()">← Back to Results</div>
                <div class="quiz-title-wrap">
                    <div class="quiz-title">Review Answers</div>
                </div>
                <div></div>
            </section>
            <div class="review-header">
                <h2>Answer Review</h2>
                <p>See what you got right and where you went wrong</p>
            </div>
            <div class="review-filter-bar">
                <button class="review-filter-btn active" onclick="filterReview('all')" id="filterAll">All</button>
                <button class="review-filter-btn" onclick="filterReview('correct')" id="filterCorrect">Correct</button>
                <button class="review-filter-btn" onclick="filterReview('wrong')" id="filterWrong">Wrong</button>
                <button class="review-filter-btn" onclick="filterReview('skipped')" id="filterSkipped">Skipped</button>
            </div>
            <div id="reviewContainer"></div>
        </div>
    </main>

    <script id="embeddedQuizData" type="application/json">{embedded_json}</script>
    <script id="embeddedQuizImages" type="application/json">{embedded_images_json}</script>

    <script>
    // Safe shims for optional QUIZZY persistence/bookmark modules in standalone preview mode
    window.__EMBEDDED_IMAGES = (function () {{
        try {{
            var el = document.getElementById('embeddedQuizImages');
            return el ? JSON.parse(el.textContent || '{{}}') : {{}};
        }} catch (e) {{
            return {{}};
        }}
    }})();
    function _resolveEmbeddedAsset(url) {{
        if (!url) return url;
        return window.__EMBEDDED_IMAGES[url] || url;
    }}
    window.offlineStorage = {{
        isTopicDownloaded: async () => false,
        getQuizData: async () => null,
        getCachedOfflineImageUrlSync: (url) => window.__EMBEDDED_IMAGES[url] || null,
        resolveOfflineImageUrl: async (url) => _resolveEmbeddedAsset(url),
        getOfflineImageUrl: async (url) => _resolveEmbeddedAsset(url),
        downloadTopicForOffline: async () => {{}}
    }};
    function toggleBookmark() {{}}
    function removeFromBookmarkFolder() {{}}
    function isQuestionBookmarked() {{ return false; }}
    function getQuestionBookmarkNote() {{ return ''; }}
    function openQuestionNoteEditor() {{}}
    function getLatestExerciseAttempt() {{ return null; }}
    function getExerciseSession() {{ return null; }}
    function clearExerciseSession() {{}}
    function findLatestStudySessionForChapter() {{ return null; }}
    function restoreSavedTopicProgress() {{ userAnswers = {{}}; currentQIndex = 0; }}
    function saveActiveExercise() {{}}
    function clearActiveExercise() {{}}
    function recordStudySession() {{}}
    </script>

    <script>
{js_bundle}
    </script>

    <script>
    // Resolve explanation & inline <img> paths from base64 map too
    (function patchStandaloneAssetResolvers() {{
        var origParseOptBadge = window.parseOptionBadge;
        if (typeof origParseOptBadge === 'function') {{
            window.parseOptionBadge = function (rawOpt, index, allOpts) {{
                var res = origParseOptBadge(rawOpt, index, allOpts);
                var s = (rawOpt === null || rawOpt === undefined) ? '' : String(rawOpt).trim();
                if (res && res.isBlank && /^[A-Fa-f]$/.test(s) && Array.isArray(allOpts)) {{
                    var expected = ['A', 'B', 'C', 'D', 'E', 'F'].slice(0, allOpts.length);
                    var normalized = allOpts.map(function (o) {{ return String(o || '').trim().toUpperCase(); }});
                    var isSequentialPlaceholder = normalized.every(function (v, idx) {{ return v === expected[idx]; }});
                    if (!isSequentialPlaceholder) {{
                        return {{ isBlank: false, badge: expected[index] || String(index + 1) }};
                    }}
                }}
                return res;
            }};
        }}
        var origResolveImageUrl = window.resolveImageUrl;
        window.resolveImageUrl = function (src) {{
            var cleaned = typeof origResolveImageUrl === 'function' ? origResolveImageUrl(src) : src;
            return _resolveEmbeddedAsset(cleaned);
        }};
        var origGetOptImgs = window.getActiveOptionImages;
        if (typeof origGetOptImgs === 'function') {{
            window.getActiveOptionImages = function (q) {{
                return (origGetOptImgs(q) || []).map(_resolveEmbeddedAsset);
            }};
        }}
        var origGetQImgs = window.getActiveQuestionImages;
        if (typeof origGetQImgs === 'function') {{
            window.getActiveQuestionImages = function (q) {{
                return (origGetQImgs(q) || []).map(_resolveEmbeddedAsset);
            }};
        }}
        var origGetExpImgs = window.getActiveExplanationImages;
        if (typeof origGetExpImgs === 'function') {{
            window.getActiveExplanationImages = function (q) {{
                return origGetExpImgs(q).map(_resolveEmbeddedAsset);
            }};
        }}
        var origGetExpImg = window.getActiveExplanationImage;
        if (typeof origGetExpImg === 'function') {{
            window.getActiveExplanationImage = function (q) {{
                var res = origGetExpImg(q);
                return res ? _resolveEmbeddedAsset(res) : res;
            }};
        }}
    }})();
    function getTheme() {{
        return document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
    }}
    function updateThemeBtn() {{
        var btn = document.getElementById('navThemeBtn');
        if (!btn) return;
        btn.textContent = getTheme() === 'dark' ? '☀️ Light' : '🌙 Dark';
    }}
    function toggleTheme() {{
        var next = getTheme() === 'dark' ? 'light' : 'dark';
        document.documentElement.setAttribute('data-theme', next);
        try {{ localStorage.setItem('studycafe-theme', next); }} catch (e) {{}}
        updateThemeBtn();
    }}
    function openViewerHome() {{
        if (typeof closeGrid === 'function') closeGrid();
        if (typeof stopTestTimer === 'function') stopTestTimer();
        if (subjectData && subjectData.chapters && subjectData.chapters.length > 1) {{
            showChapters();
        }} else {{
            showModeSelect();
        }}
    }}
    function openModePickerStandalone() {{
        if (!currentChapter && subjectData && subjectData.chapters && subjectData.chapters.length) {{
            currentChapter = subjectData.chapters[0];
            if (currentChapter.topics && currentChapter.topics.length) {{
                topics = currentChapter.topics;
                questions = topics.flatMap(t => (t.questions || []).map(q => ({{ ...q, topicName: t.topic }})));
            }}
        }}
        if (currentChapter) showModeSelect();
    }}
    function openTopicFilterStandalone() {{
        if (!currentChapter && subjectData && subjectData.chapters && subjectData.chapters.length) {{
            currentChapter = subjectData.chapters[0];
            if (currentChapter.topics && currentChapter.topics.length) {{
                topics = currentChapter.topics;
                questions = topics.flatMap(t => (t.questions || []).map(q => ({{ ...q, topicName: t.topic }})));
            }}
        }}
        if (!currentMode || currentMode === 'test') currentMode = 'fullquiz';
        if (currentChapter && topics && topics.length) {{
            selectedTopics = topics.map((_, i) => i);
            showTopicSelect();
        }}
    }}
    window.showSubjects = openViewerHome;
    window.backFromQuiz = openViewerHome;

    window.addEventListener('DOMContentLoaded', function () {{
        updateThemeBtn();
        var rawEl = document.getElementById('embeddedQuizData');
        var rawData = JSON.parse(rawEl.textContent);
        currentFileName = (rawData.name || 'quiz') + '.json';
        subjectData = normalizeJsonData(rawData, currentFileName);
        loadedFiles[currentFileName] = subjectData;

        if (subjectData.chapters && subjectData.chapters.length > 1) {{
            renderChapters();
            showScreen('screenChapters');
        }} else if (subjectData.chapters && subjectData.chapters.length === 1) {{
            var ch = subjectData.chapters[0];
            currentChapter = ch;
            topics = ch.topics || [];
            questions = topics.flatMap(t => (t.questions || []).map(q => ({{ ...q, topicName: t.topic }})));
            selectedTopics = [];
            userAnswers = {{}};
            currentMode = 'fullquiz';
            showFullQuiz();
        }}
    }});
    </script>
</body>
</html>
"""


def write_question_cafe_html(
    quizzy_json: dict[str, Any],
    output_html_path: Path,
    quizzy_dir: Path = DEFAULT_QUIZZY_DIR,
    asset_base_dir: Path | None = None,
    embed_images: bool = True,
) -> Path:
    base_dir = asset_base_dir if asset_base_dir is not None else output_html_path.parent
    html_text = build_question_cafe_html(
        quizzy_json,
        quizzy_dir=quizzy_dir,
        asset_base_dir=base_dir,
        embed_images=embed_images,
    )
    output_html_path.write_text(html_text, encoding="utf-8")
    return output_html_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render a QUIZZY JSON file into a standalone Question Cafe HTML viewer."
    )
    parser.add_argument("json_path", help="Path to QUIZZY format JSON file.")
    parser.add_argument(
        "--output",
        default=None,
        help="Destination HTML path (default: <json_stem>.html next to JSON).",
    )
    parser.add_argument(
        "--quizzy-dir",
        default=str(DEFAULT_QUIZZY_DIR),
        help="Path to QUIZZY workspace directory for CSS/JS assets.",
    )
    parser.add_argument(
        "--no-embed-images",
        action="store_true",
        help="Keep relative image paths in HTML instead of embedding base64 data URIs.",
    )
    args = parser.parse_args()

    json_path = Path(args.json_path).resolve()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    out_html = Path(args.output).resolve() if args.output else json_path.with_suffix(".html")
    write_question_cafe_html(
        data,
        out_html,
        quizzy_dir=Path(args.quizzy_dir).resolve(),
        asset_base_dir=json_path.parent,
        embed_images=not args.no_embed_images,
    )
    print(f"[HTML OK] {out_html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
