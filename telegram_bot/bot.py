"""Telegram bot wrapping the hybrid MinerU + Top-Model Gemini 3-Step pipeline.

Features:
- Sequential asyncio.Queue: upload 2–3 PDFs at once -> finishes PDF 1 completely
  and sends its `.zip` + `.html` + Gemini quota report before starting PDF 2.
- Runs each PDF inside an isolated subprocess (`worker.py`) with `SKIP_RAPIDOCR=1`
  so Render Free's 512 MB RAM stays safe.
- Webhook mode on Render (`RENDER_EXTERNAL_URL` auto-detected) + `/health` HTTP server
  bound to `$PORT`; Polling mode automatically when running locally.
- Commands: `/start`, `/help`, `/mode` (`deep` default / `fast`), `/quota`, `/queue`.
"""

from __future__ import annotations

import asyncio
import html as _html
import json
import os
import shutil
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aiohttp import web
from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from telegram_bot.constants import (
    SELECTABLE_CROPPERS,
    SELECTABLE_MODELS,
    build_model_chain,
    cropper_label,
    load_dotenv_light,
    model_label as _model_label,
    parse_cropper_from_text,
)
from telegram_bot.quota_tracker import QuotaTracker


load_dotenv_light(ROOT_DIR / ".env")

BOT_DIR = Path(__file__).resolve().parent
JOBS_DIR = BOT_DIR / "tmp_jobs"
QUOTA_STATE_PATH = BOT_DIR / "quota_state.json"
MAX_SAVED_JOBS_PER_CHAT = int(os.environ.get("MAX_SAVED_JOBS_PER_CHAT", "6"))
MODELS_LIST = [
    m.strip()
    for m in (os.environ.get("GEMINI_MODELS") or "gemini-4-hydrogen,gemini-helium,gemini-3.8-flash").split(",")
    if m.strip()
]


def _allowed_user_ids() -> set[int]:
    raw = (os.environ.get("ALLOWED_USER_IDS") or "").strip()
    ids: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit():
            ids.add(int(part))
    return ids


def _is_authorized(update: Update) -> bool:
    allowed = _allowed_user_ids()
    if not allowed:
        return True
    uid = update.effective_user.id if update.effective_user else None
    return uid in allowed


def _make_quota_tracker() -> QuotaTracker:
    return QuotaTracker(
        models=MODELS_LIST,
        rpd_limit=int(os.environ.get("GEMINI_RPD_LIMIT", "20")),
        rpm_limit=int(os.environ.get("GEMINI_RPM_LIMIT", "5")),
        tpm_limit=int(os.environ.get("GEMINI_TPM_LIMIT", "250000")),
        state_path=QUOTA_STATE_PATH,
    )


@dataclass
class PdfJob:
    job_id: str
    chat_id: int
    file_id: str
    file_name: str
    mode: str
    primary_model: str
    cropper: str
    status_message_id: int
    source_message_id: int | None = None


class BotState:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[PdfJob] = asyncio.Queue()
        self.pending_names: list[str] = []
        self.pending_jobs: dict[str, PdfJob] = {}
        self.active_name: str | None = None
        self.active_job_id: str | None = None
        self.active_chat_id: int | None = None
        self.active_proc: asyncio.subprocess.Process | None = None
        self.cancelled_jobs: set[str] = set()
        self.user_modes: dict[int, str] = {}
        self.user_models: dict[int, str] = {}
        self.user_croppers: dict[int, str] = {}
        self.default_mode: str = os.environ.get("DEFAULT_MODE", "deep").strip().lower()
        if self.default_mode not in ("fast", "deep"):
            self.default_mode = "deep"

    def get_mode(self, chat_id: int) -> str:
        return self.user_modes.get(chat_id, self.default_mode)

    def get_model(self, chat_id: int) -> str:
        return self.user_models.get(chat_id, "auto")

    def get_cropper(self, chat_id: int) -> str:
        return self.user_croppers.get(chat_id, "none")


def _cancel_markup(job_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[InlineKeyboardButton("❌ Cancel", callback_data=f"cancel:{job_id}")]])


def _history_dir(chat_id: int) -> Path:
    return JOBS_DIR / f"history_{chat_id}"


def _history_index_path(chat_id: int) -> Path:
    return _history_dir(chat_id) / "index.json"


def _load_history_index(chat_id: int) -> dict[str, Any]:
    p = _history_index_path(chat_id)
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("jobs", [])
                data.setdefault("msg_to_job", {})
                return data
        except Exception:
            pass
    return {"jobs": [], "msg_to_job": {}}


def _save_history_index(chat_id: int, idx: dict[str, Any]) -> None:
    d = _history_dir(chat_id)
    d.mkdir(parents=True, exist_ok=True)
    _history_index_path(chat_id).write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")


def _register_job_history(chat_id: int, entry: dict[str, Any], message_ids: list[int]) -> None:
    idx = _load_history_index(chat_id)
    jobs: list[dict[str, Any]] = [j for j in idx["jobs"] if j.get("job_id") != entry["job_id"]]
    jobs.append(entry)
    msg_to_job: dict[str, str] = dict(idx.get("msg_to_job") or {})
    for mid in message_ids:
        if mid:
            msg_to_job[str(int(mid))] = entry["job_id"]

    # Prune oldest saved jobs beyond MAX_SAVED_JOBS_PER_CHAT to keep disk safe on Render
    while len(jobs) > MAX_SAVED_JOBS_PER_CHAT:
        old = jobs.pop(0)
        old_id = old.get("job_id")
        old_dir = old.get("job_dir")
        if old_dir:
            shutil.rmtree(Path(old_dir), ignore_errors=True)
        for k in [mk for mk, jid in msg_to_job.items() if jid == old_id]:
            msg_to_job.pop(k, None)

    idx["jobs"] = jobs
    idx["msg_to_job"] = msg_to_job
    _save_history_index(chat_id, idx)


def _register_messages_for_job(chat_id: int, job_id: str, message_ids: list[int]) -> None:
    if not job_id or not message_ids:
        return
    idx = _load_history_index(chat_id)
    msg_to_job = dict(idx.get("msg_to_job") or {})
    for mid in message_ids:
        if mid:
            msg_to_job[str(int(mid))] = job_id
    idx["msg_to_job"] = msg_to_job
    _save_history_index(chat_id, idx)


def _resolve_recrop_job(chat_id: int, reply_msg: Any | None) -> tuple[dict[str, Any] | None, str]:
    """Resolve target job from replied message (PDF, ZIP, HTML, status, or summary), else latest job."""
    idx = _load_history_index(chat_id)
    jobs: list[dict[str, Any]] = list(idx.get("jobs") or [])
    msg_to_job: dict[str, str] = dict(idx.get("msg_to_job") or {})

    if reply_msg is not None:
        rmid = str(int(getattr(reply_msg, "message_id", 0) or 0))
        if rmid in msg_to_job:
            target_id = msg_to_job[rmid]
            matched = next((j for j in jobs if j.get("job_id") == target_id), None)
            if matched:
                return matched, "replied message"
        # Fallback: match by replied document filename / stem / slug
        rdoc = getattr(reply_msg, "document", None)
        rfname = str(getattr(rdoc, "file_name", "") or "").strip()
        if rfname:
            rstem = Path(rfname).stem.lower()
            for j in reversed(jobs):
                if rfname.lower() == str(j.get("pdf_name") or "").lower() or rstem in {
                    str(j.get("slug") or "").lower(),
                    Path(str(j.get("pdf_name") or "")).stem.lower(),
                }:
                    return j, f"filename `{rfname}`"
        return None, f"Couldn't find saved job data for that replied message (only the last {MAX_SAVED_JOBS_PER_CHAT} jobs are kept)."

    if jobs:
        return jobs[-1], "latest job"

    # Legacy fallback for older single `last_job_{chat_id}` layout
    last_dir = JOBS_DIR / f"last_job_{chat_id}"
    meta_path = last_dir / "last_job_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.setdefault("job_id", "legacy")
        meta.setdefault("job_dir", str(last_dir))
        return meta, "latest job"
    return None, "No recent job found on disk (Render may have restarted). Please send the PDF again."


async def _terminate_proc(proc: asyncio.subprocess.Process | None) -> None:
    if proc is None or proc.returncode is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except Exception:
            pass


def _fmt_elapsed(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h {mins}m {secs}s"
    if mins > 0:
        return f"{mins}m {secs}s"
    return f"{secs}s"


STATE = BotState()


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        await update.message.reply_text("⛔ Unauthorized user.")
        return
    mode = STATE.get_mode(update.effective_chat.id)
    chosen_model = STATE.get_model(update.effective_chat.id)
    chosen_cropper = STATE.get_cropper(update.effective_chat.id)
    text = (
        "👋 *MinerU + Gemini QUIZZY Bot*\n\n"
        "Send 1 or more PDF chapters. I will process them **one by one** and return:\n"
        "1. `.zip` (`JSON + HTML + repairs + images/`)\n"
        "2. Standalone `.html` (with embedded base64 images)\n"
        "3. Live Gemini RPM / TPM / RPD usage report + patch log\n\n"
        f"Current mode: *{mode.upper()}*\n"
        f"Selected model: *{_model_label(chosen_model)}*\n"
        f"Allen full-cropper: *{cropper_label(chosen_cropper)}*\n"
        f"Fallback chain: `{' → '.join(build_model_chain(chosen_model, MODELS_LIST))}`\n\n"
        "Commands:\n"
        "• `/model` — Pick primary Gemini model (tap buttons)\n"
        "• `/crop` — Pick Allen full-cropper (`Off`, `Old Allen`, `New Allen`) or write `old allen` / `new allen` in the PDF caption!\n"
        "• `/mode deep` — Full 3-step (MinerU + Flaws + Page-by-Page Check)\n"
        "• `/mode fast` — MinerU + Flaws & Tail Boundary only\n"
        "• `/recrop` — Reply to any PDF/ZIP/HTML/summary with `/recrop` (or `/recrop p6`)\n"
        "• `/cancel` — Cancel the active task (or tap the ❌ Cancel button)\n"
        "• `/quota` — Show today's per-model Gemini usage\n"
        "• `/queue` — Show active & waiting PDFs\n"
        "• `/help` — Show all commands"
    )
    await update.message.reply_text(text, parse_mode="Markdown")


async def cmd_crop(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    chat_id = update.effective_chat.id
    if context.args:
        parsed = parse_cropper_from_text(" ".join(context.args))
        if parsed is not None:
            STATE.user_croppers[chat_id] = parsed
            await update.message.reply_text(
                f"✅ Allen full-cropper set to *{cropper_label(parsed)}*.",
                parse_mode="Markdown",
            )
            return
    cur = STATE.get_cropper(chat_id)
    rows = [
        [InlineKeyboardButton(f"{'✅ ' if k == cur else ''}{label}", callback_data=f"crop:{k}")]
        for k, label in SELECTABLE_CROPPERS
    ]
    await update.message.reply_text(
        "Choose Allen full-cropper for questions with `>1` image or image-tables\n"
        "(plain HTML tables stay text!):\n"
        f"Current: *{cropper_label(cur)}*\n"
        "_Tip: you can also write `old allen` or `new allen` in a PDF's caption._",
        parse_mode="Markdown",
        reply_markup=InlineKeyboardMarkup(rows),
    )


async def handle_crop_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data:
        return
    if not _is_authorized(update):
        await query.answer("Unauthorized", show_alert=True)
        return
    await query.answer()
    choice = query.data.split(":", 1)[1].strip()
    if choice not in {k for k, _ in SELECTABLE_CROPPERS}:
        return
    STATE.user_croppers[update.effective_chat.id] = choice
    await query.edit_message_text(
        f"✅ Allen full-cropper set to *{cropper_label(choice)}*",
        parse_mode="Markdown",
    )


async def cmd_model(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    chat_id = update.effective_chat.id
    cur = STATE.get_model(chat_id)
    rows = []
    for key, label in SELECTABLE_MODELS:
        prefix = "✅ " if key == cur else ""
        rows.append([InlineKeyboardButton(f"{prefix}{label}", callback_data=f"model:{key}")])
    markup = InlineKeyboardMarkup(rows)
    await update.message.reply_text(
        f"Select your primary Gemini model (auto-falls back on daily 20/20 RPD limit):\n"
        f"Current: *{_model_label(cur)}*",
        parse_mode="Markdown",
        reply_markup=markup,
    )


async def handle_model_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data:
        return
    if not _is_authorized(update):
        await query.answer("Unauthorized", show_alert=True)
        return
    await query.answer()
    choice = query.data.split(":", 1)[1].strip()
    valid_keys = {k for k, _ in SELECTABLE_MODELS}
    if choice not in valid_keys:
        return
    chat_id = update.effective_chat.id
    STATE.user_models[chat_id] = choice
    chain = " → ".join(build_model_chain(choice, MODELS_LIST))
    await query.edit_message_text(
        f"✅ Model set to *{_model_label(choice)}*\nFallback chain: `{chain}`",
        parse_mode="Markdown",
    )


async def cmd_mode(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    chat_id = update.effective_chat.id
    if not context.args:
        await update.message.reply_text(
            f"Current mode: *{STATE.get_mode(chat_id).upper()}*\nUse `/mode deep` or `/mode fast`.",
            parse_mode="Markdown",
        )
        return
    choice = context.args[0].strip().lower()
    if choice not in ("fast", "deep"):
        await update.message.reply_text("Invalid mode. Choose `deep` or `fast`.", parse_mode="Markdown")
        return
    STATE.user_modes[chat_id] = choice
    desc = "Full 3-step page-by-page verification" if choice == "deep" else "MinerU + Flaws & Tail check only"
    await update.message.reply_text(f"✅ Mode set to *{choice.upper()}* ({desc}).", parse_mode="Markdown")


async def cmd_quota(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    await update.message.reply_text(_make_quota_tracker().format_quota_command())


async def cmd_queue(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    lines = ["📋 Queue Status"]
    lines.append(f"• Active: {STATE.active_name or 'None'}")
    if STATE.pending_names:
        for idx, name in enumerate(STATE.pending_names, start=1):
            lines.append(f"  {idx}. {name}")
    else:
        lines.append("• Waiting: None")
    await update.message.reply_text("\n".join(lines))


async def _cancel_job_by_id(app: Application, chat_id: int, job_id: str) -> str:
    if STATE.active_job_id == job_id:
        STATE.cancelled_jobs.add(job_id)
        name = STATE.active_name or job_id
        await _terminate_proc(STATE.active_proc)
        return f"🛑 Cancelling active job: `{name}`..."
    job = STATE.pending_jobs.pop(job_id, None)
    if job is not None:
        STATE.cancelled_jobs.add(job_id)
        if job.file_name in STATE.pending_names:
            STATE.pending_names.remove(job.file_name)
        await _safe_edit(app, chat_id, job.status_message_id, f"🛑 Cancelled (removed from queue): {job.file_name}")
        return f"🛑 Removed from queue: `{job.file_name}`"
    return "That job already finished or was already cancelled."


async def cmd_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    chat_id = update.effective_chat.id
    if STATE.active_job_id and STATE.active_chat_id == chat_id:
        msg = await _cancel_job_by_id(context.application, chat_id, STATE.active_job_id)
        await update.message.reply_text(msg, parse_mode="Markdown")
        return
    # Otherwise cancel the first pending job for this chat, if any
    pending_for_chat = [j for j in STATE.pending_jobs.values() if j.chat_id == chat_id]
    if pending_for_chat:
        msg = await _cancel_job_by_id(context.application, chat_id, pending_for_chat[0].job_id)
        await update.message.reply_text(msg, parse_mode="Markdown")
        return
    await update.message.reply_text("No active or queued task to cancel.")


async def handle_cancel_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data:
        return
    if not _is_authorized(update):
        await query.answer("Unauthorized", show_alert=True)
        return
    job_id = query.data.split(":", 1)[1].strip()
    chat_id = update.effective_chat.id
    await query.answer("Cancelling task...")
    await _cancel_job_by_id(context.application, chat_id, job_id)


async def cmd_recrop(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    chat_id = update.effective_chat.id
    reply_msg = update.message.reply_to_message if update.message else None
    meta, source_desc = _resolve_recrop_job(chat_id, reply_msg)
    if meta is None:
        await update.message.reply_text(source_desc)
        return

    job_dir = Path(meta.get("job_dir") or Path(meta["pdf_path"]).parent)
    if not Path(meta["pdf_path"]).is_file():
        await update.message.reply_text(
            f"Saved PDF for `{meta.get('chapter') or meta.get('pdf_name')}` is no longer on disk. Please send it again.",
            parse_mode="Markdown",
        )
        return

    flagged: list[dict[str, Any]] = list(meta.get("missing_diagrams") or [])
    targets: list[dict[str, Any]] = []
    if context.args:
        for arg in context.args:
            tok = arg.strip().lower()
            if tok.startswith("p") and tok[1:].isdigit():
                targets.append({"q_num": 0, "page": int(tok[1:]), "description": "manual page recrop"})
            elif tok.isdigit():
                qn = int(tok)
                matched = next((m for m in flagged if int(m["q_num"]) == qn), None)
                if matched:
                    targets.append(matched)
                else:
                    await update.message.reply_text(f"Q.{qn} wasn't in the flagged list for `{meta.get('chapter')}`; pass `/recrop p<page>` instead.", parse_mode="Markdown")
                    return
    else:
        targets = flagged

    if not targets:
        await update.message.reply_text(
            f"No missing diagrams were flagged for `{meta.get('chapter')}` ({source_desc}). "
            "Reply to a PDF/ZIP/HTML with `/recrop p<page>` (e.g. `/recrop p6`).",
            parse_mode="Markdown",
        )
        return

    pages_list = sorted({int(t["page"]) for t in targets if int(t.get("page") or 0) > 0})
    status_msg = await update.message.reply_text(
        f"🖼️ Re-sending ONLY page(s) {pages_list} of `{meta.get('chapter')}` ({source_desc}) to MinerU..."
    )
    recrop_meta_path = job_dir / "recrop_request.json"
    recrop_res_path = job_dir / "recrop_result.json"
    status_file = job_dir / "recrop_status.txt"
    recrop_meta_path.write_text(
        json.dumps(
            {
                "pdf_path": meta["pdf_path"],
                "ocr_dir": meta["ocr_dir"],
                "out_dir": meta["out_dir"],
                "slug": meta["slug"],
                "targets": targets,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    env = _build_worker_env()
    stderr_log = job_dir / "recrop_stderr.log"
    cmd = [
        sys.executable,
        str(BOT_DIR / "worker.py"),
        meta["pdf_path"],
        "--work-dir",
        str(job_dir),
        "--result-json",
        str(recrop_res_path),
        "--quota-state",
        str(QUOTA_STATE_PATH),
        "--status-file",
        str(status_file),
        "--recrop-meta",
        str(recrop_meta_path),
    ]
    try:
        with stderr_log.open("w", encoding="utf-8") as err_fh:
            proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(ROOT_DIR), env=env, stderr=err_fh)
            last_status = ""
            while proc.returncode is None:
                if status_file.is_file():
                    cur = status_file.read_text(encoding="utf-8", errors="ignore").strip()
                    if cur and cur != last_status:
                        last_status = cur
                        await _safe_edit(context.application, chat_id, status_msg.message_id, cur)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    pass

        if not recrop_res_path.is_file():
            err_tail = _tail_file(stderr_log)
            if err_tail:
                raise RuntimeError(f"Recrop worker exited with code {proc.returncode}:\n{err_tail}")
            raise RuntimeError(f"Recrop worker exited with code {proc.returncode}")
        res = json.loads(recrop_res_path.read_text(encoding="utf-8"))
        if not res.get("ok"):
            raise RuntimeError(res.get("error") or "Recrop failed")

        zip_path = Path(res["zip_path"])
        html_path = Path(res["html_path"])
        new_mids: list[int] = []
        z_msg = await _send_doc_with_retry(
            context.bot, chat_id, zip_path, f"📦 {res['chapter']} — Updated ZIP after /recrop"
        )
        if z_msg:
            new_mids.append(z_msg.message_id)
        h_msg = await _send_doc_with_retry(
            context.bot, chat_id, html_path, f"🌐 {res['chapter']} — Updated Standalone HTML after /recrop"
        )
        if h_msg:
            new_mids.append(h_msg.message_id)
        details = "\n".join(f"  - {ln}" for ln in (res.get("attached_summary") or ["Done"]))
        s_msg = await context.bot.send_message(
            chat_id=chat_id,
            text=f"✅ /recrop finished for `{res['chapter']}` pages {res['pages_reparsed']}:\n{details}",
        )
        new_mids.append(s_msg.message_id)
        if meta.get("job_id") and meta.get("job_id") != "legacy":
            _register_messages_for_job(chat_id, str(meta["job_id"]), new_mids)
        await _safe_edit(context.application, chat_id, status_msg.message_id, "✅ /recrop completed.")
    except Exception as exc:
        await _safe_edit(context.application, chat_id, status_msg.message_id, f"❌ /recrop failed: {exc}")


async def handle_pdf(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        await update.message.reply_text("⛔ Unauthorized user.")
        return
    doc = update.message.document
    if not doc or not (doc.file_name or "").lower().endswith(".pdf"):
        await update.message.reply_text("Please send a `.pdf` file.", parse_mode="Markdown")
        return

    chat_id = update.effective_chat.id
    mode = STATE.get_mode(chat_id)
    primary_model = STATE.get_model(chat_id)
    caption_crop = parse_cropper_from_text(update.message.caption)
    chosen_cropper = caption_crop if caption_crop is not None else STATE.get_cropper(chat_id)
    job_id = uuid.uuid4().hex[:10]
    pos = len(STATE.pending_names) + (1 if STATE.active_name else 0) + 1

    status_msg = await update.message.reply_text(
        f"📥 Queued #{pos}: `{doc.file_name}`\n"
        f"mode: *{mode.upper()}* | model: *{_model_label(primary_model)}* | crop: *{cropper_label(chosen_cropper)}*",
        parse_mode="Markdown",
        reply_markup=_cancel_markup(job_id),
    )
    job = PdfJob(
        job_id=job_id,
        chat_id=chat_id,
        file_id=doc.file_id,
        file_name=doc.file_name,
        mode=mode,
        primary_model=primary_model,
        cropper=chosen_cropper,
        status_message_id=status_msg.message_id,
        source_message_id=update.message.message_id,
    )
    STATE.pending_names.append(doc.file_name)
    STATE.pending_jobs[job_id] = job
    await STATE.queue.put(job)


async def _safe_edit(
    app: Application,
    chat_id: int,
    msg_id: int,
    text: str,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    try:
        await app.bot.edit_message_text(
            chat_id=chat_id,
            message_id=msg_id,
            text=text,
            reply_markup=reply_markup,
        )
    except Exception:
        pass


async def _send_doc_with_retry(
    bot: Any,
    chat_id: int,
    file_path: Path,
    caption: str,
    attempts: int = 3,
) -> Any | None:
    for attempt in range(attempts):
        try:
            with file_path.open("rb") as fh:
                return await bot.send_document(
                    chat_id=chat_id,
                    document=fh,
                    filename=file_path.name,
                    caption=caption,
                    connect_timeout=30,
                    read_timeout=180,
                    write_timeout=180,
                )
        except Exception as exc:
            if attempt + 1 < attempts:
                await asyncio.sleep(4 * (attempt + 1))
                continue
            try:
                await bot.send_message(
                    chat_id=chat_id,
                    text=f"⚠️ Failed to upload `{file_path.name}` after {attempts} attempts: {exc}",
                )
            except Exception:
                pass
            return None
    return None


def _build_worker_env() -> dict[str, str]:
    env = dict(os.environ)
    env["SKIP_RAPIDOCR"] = "1"
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MALLOC_ARENA_MAX", "2")
    return env


def _tail_file(path: Path, max_chars: int = 800) -> str:
    try:
        if not path.is_file():
            return ""
        txt = path.read_text(encoding="utf-8", errors="ignore").strip()
        return txt[-max_chars:] if len(txt) > max_chars else txt
    except OSError:
        return ""


def _log_bot_mem(label: str) -> None:
    try:
        ps = Path("/proc/self/status")
        if ps.is_file():
            for ln in ps.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("VmRSS:"):
                    kb = int(ln.split()[1])
                    print(f"[BOT MEM] {label}: rss={kb / 1024:.1f}MB", flush=True)
                    return
    except Exception:
        pass


def _format_verification_table(verification: dict[str, Any] | None) -> str:
    """Format a compact monospace PDF vs HTML verification table for Telegram."""
    if not verification:
        return ""
    pdf_q = verification.get("pdf_total_questions")
    html_q = verification.get("html_total_questions", 0)
    q_match = verification.get("questions_match")
    pdf_t = verification.get("pdf_total_topics")
    html_t = verification.get("html_total_topics", 0)
    t_match = verification.get("topics_match")
    pdf_d = verification.get("pdf_total_diagrams")
    html_d = verification.get("html_total_diagrams", 0)
    d_qs = verification.get("diagram_questions", 0)
    fc_qs = verification.get("full_crop_questions", 0)

    def _fmt_val(v: Any) -> str:
        return "-" if v is None else str(v)

    def _fmt_match(flag: bool | None) -> str:
        if flag is True:
            return "OK"
        if flag is False:
            return "NO"
        return "?"

    rows = [
        ("Questions", _fmt_val(pdf_q), str(html_q), _fmt_match(q_match)),
        ("Topics", _fmt_val(pdf_t), str(html_t), _fmt_match(t_match)),
        ("Diagrams (Q)", _fmt_val(pdf_d), str(d_qs), _fmt_match(pdf_d == d_qs) if pdf_d is not None else "-"),
        ("Diagrams (img)", "-", str(html_d), "-"),
    ]
    if fc_qs:
        rows.append(("Full-crop Qs", "-", str(fc_qs), "-"))

    w_m = max(len("Metric"), *(len(r[0]) for r in rows))
    w_p = max(len("PDF"), *(len(r[1]) for r in rows))
    w_h = max(len("HTML"), *(len(r[2]) for r in rows))
    w_ok = max(len("Match"), *(len(r[3]) for r in rows))
    sep = f"+-{'-' * w_m}-+-{'-' * w_p}-+-{'-' * w_h}-+-{'-' * w_ok}-+"
    lines = [
        sep,
        f"| {'Metric'.ljust(w_m)} | {'PDF'.rjust(w_p)} | {'HTML'.rjust(w_h)} | {'Match'.center(w_ok)} |",
        sep,
    ]
    for m, p, h, ok in rows:
        lines.append(f"| {m.ljust(w_m)} | {p.rjust(w_p)} | {h.rjust(w_h)} | {ok.center(w_ok)} |")
    lines.append(sep)
    return "\n".join(lines)


async def _run_job(app: Application, job: PdfJob) -> None:
    work_dir = JOBS_DIR / job.job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = work_dir / job.file_name
    result_path = work_dir / "result.json"
    status_file = work_dir / "status.txt"
    stderr_log = work_dir / "worker_stderr.log"

    try:
        if job.job_id in STATE.cancelled_jobs:
            await _safe_edit(app, job.chat_id, job.status_message_id, f"🛑 Cancelled: {job.file_name}")
            shutil.rmtree(work_dir, ignore_errors=True)
            return

        await _safe_edit(
            app, job.chat_id, job.status_message_id, f"⬇️ Downloading {job.file_name}...", reply_markup=_cancel_markup(job.job_id)
        )
        tg_file = await app.bot.get_file(job.file_id)
        await tg_file.download_to_drive(custom_path=str(pdf_path))

        if job.job_id in STATE.cancelled_jobs:
            await _safe_edit(app, job.chat_id, job.status_message_id, f"🛑 Cancelled: {job.file_name}")
            shutil.rmtree(work_dir, ignore_errors=True)
            return

        env = _build_worker_env()
        cmd = [
            sys.executable,
            str(BOT_DIR / "worker.py"),
            str(pdf_path),
            "--work-dir",
            str(work_dir),
            "--result-json",
            str(result_path),
            "--quota-state",
            str(QUOTA_STATE_PATH),
            "--status-file",
            str(status_file),
            "--mode",
            job.mode,
            "--primary-model",
            job.primary_model,
            "--cropper",
            job.cropper,
            "--pages-per-batch",
            str(os.environ.get("DEEP_PAGES_PER_BATCH", "4")),
        ]
        job_t0 = time.time()
        with stderr_log.open("w", encoding="utf-8") as err_fh:
            proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(ROOT_DIR), env=env, stderr=err_fh)
            STATE.active_proc = proc
            last_shown = ""
            while proc.returncode is None:
                if job.job_id in STATE.cancelled_jobs:
                    await _terminate_proc(proc)
                    await _safe_edit(app, job.chat_id, job.status_message_id, f"🛑 Cancelled: {job.file_name}")
                    shutil.rmtree(work_dir, ignore_errors=True)
                    return
                if status_file.is_file():
                    cur = status_file.read_text(encoding="utf-8", errors="ignore").strip()
                    elapsed = _fmt_elapsed(time.time() - job_t0)
                    shown = f"{cur}\n⏱ Elapsed: {elapsed}" if cur else f"⏱ Elapsed: {elapsed}"
                    if shown != last_shown:
                        last_shown = shown
                        await _safe_edit(app, job.chat_id, job.status_message_id, shown, reply_markup=_cancel_markup(job.job_id))
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
            STATE.active_proc = None

        if job.job_id in STATE.cancelled_jobs:
            await _safe_edit(app, job.chat_id, job.status_message_id, f"🛑 Cancelled: {job.file_name}")
            shutil.rmtree(work_dir, ignore_errors=True)
            return

        if not result_path.is_file():
            err_tail = _tail_file(stderr_log)
            if err_tail:
                print(f"[WORKER STDERR] {job.file_name}:\n{err_tail}", flush=True)
                raise RuntimeError(f"Worker exited with code {proc.returncode} without result.json:\n{err_tail}")
            raise RuntimeError(f"Worker exited with code {proc.returncode} without result.json")

        res: dict[str, Any] = json.loads(result_path.read_text(encoding="utf-8"))
        if not res.get("ok"):
            raise RuntimeError(res.get("error") or "Unknown worker failure")

        zip_path = Path(res["zip_path"])
        html_path = Path(res["html_path"])
        await _safe_edit(app, job.chat_id, job.status_message_id, f"📤 Sending files for {job.file_name}...")

        zip_msg = await _send_doc_with_retry(
            app.bot,
            job.chat_id,
            zip_path,
            f"📦 {res['chapter']} — Full ZIP ({res['total_questions']} Qs)",
        )
        html_msg = await _send_doc_with_retry(
            app.bot,
            job.chat_id,
            html_path,
            f"🌐 {res['chapter']} — Standalone HTML",
        )

        summary_lines = [
            f"✅ Done: {res['chapter']} ({res['total_questions']} Qs, mode={res['mode'].upper()}, ⏱ {res.get('elapsed_text', '?')})",
            f"• Model: {_model_label(res.get('primary_model') or job.primary_model)}",
            f"• Topics ({len(res['topics'])}): {', '.join(res['topics'])}",
            f"• Issues: {res['before_issues']} → {res['after_issues']}",
            f"• AI patches: flaw/tail={res['flaw_changes']}, deep={res['deep_changes']}",
        ]
        flaw_sum = res.get("flaw_summary") or []
        deep_sum = res.get("deep_summary") or []
        if flaw_sum:
            preview = ", ".join(flaw_sum[:20]) + (" ..." if len(flaw_sum) > 20 else "")
            summary_lines.append(f"  - Flaw/Tail: {preview}")
        if deep_sum:
            preview = ", ".join(deep_sum[:25]) + (" ..." if len(deep_sum) > 25 else "")
            summary_lines.append(f"  - Deep-check: {preview}")
        fc_sum = res.get("full_crop_summary") or []
        if fc_sum:
            summary_lines.append(f"• Allen full-crops ({cropper_label(res.get('cropper', job.cropper))}): {', '.join(fc_sum[:25])}")
        summary_lines.append(res["quota_text"])
        missing_diags = res.get("missing_diagrams") or []
        if missing_diags:
            summary_lines.append(f"⚠️ Missing diagrams flagged ({len(missing_diags)}):")
            for md in missing_diags:
                pg_txt = f"p.{md['page']}" if md.get("page") else "page ?"
                summary_lines.append(f"  - Q.{md['q_num']} ({pg_txt}): {md.get('description', 'diagram')}")
            summary_lines.append("💡 Reply to this PDF/ZIP/HTML/summary with /recrop (flagged pages) or /recrop p6 (any page number).")
        else:
            summary_lines.append("💡 Need a page re-cropped manually? Reply to this PDF/ZIP/HTML/summary with /recrop p<page> (e.g. /recrop p6).")
        if res.get("ai_note"):
            summary_lines.append(f"⚠️ {res['ai_note']}")
        verification = res.get("verification")
        if verification:
            src_label = "AI check" if verification.get("source") == "ai" else "Auto stats"
            summary_lines.append(f"\n📊 Summary ({src_label}):")
            tbl = _format_verification_table(verification)
            if verification.get("missing_q_nums"):
                summary_lines.append(f"• Missing Q#: {verification['missing_q_nums']}")
            if verification.get("missing_topics"):
                summary_lines.append(f"• Missing topics: {', '.join(verification['missing_topics'])}")
            if verification.get("extra_topics"):
                summary_lines.append(f"• Extra topics: {', '.join(verification['extra_topics'])}")
            if verification.get("notes"):
                summary_lines.append(f"• Note: {verification['notes']}")
            html_msg_body = _html.escape("\n".join(summary_lines)) + f"\n<pre>{_html.escape(tbl)}</pre>"
            sum_msg = await app.bot.send_message(chat_id=job.chat_id, text=html_msg_body, parse_mode="HTML")
        else:
            sum_msg = await app.bot.send_message(chat_id=job.chat_id, text="\n".join(summary_lines))
        await _safe_edit(app, job.chat_id, job.status_message_id, f"✅ Completed: {job.file_name}")

        # Keep up to MAX_SAVED_JOBS_PER_CHAT recent jobs per chat so reply-based /recrop works with queued PDFs
        hist_dir = _history_dir(job.chat_id)
        hist_dir.mkdir(parents=True, exist_ok=True)
        saved_dir = hist_dir / job.job_id
        if saved_dir.exists():
            shutil.rmtree(saved_dir, ignore_errors=True)
        work_dir.rename(saved_dir)
        meta = {
            "job_id": job.job_id,
            "job_dir": str(saved_dir),
            "pdf_name": job.file_name,
            "chapter": res["chapter"],
            "slug": res["slug"],
            "pdf_path": str(saved_dir / job.file_name),
            "ocr_dir": str(saved_dir / "ocr" / Path(job.file_name).stem),
            "out_dir": str(saved_dir / "quizzy"),
            "missing_diagrams": missing_diags,
            "created_at": int(time.time()),
        }
        (saved_dir / "last_job_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        linked_mids = [
            m
            for m in (
                job.source_message_id,
                job.status_message_id,
                zip_msg.message_id if zip_msg else None,
                html_msg.message_id if html_msg else None,
                sum_msg.message_id if sum_msg else None,
            )
            if m
        ]
        _register_job_history(job.chat_id, meta, linked_mids)
    except Exception as exc:
        if job.job_id in STATE.cancelled_jobs:
            await _safe_edit(app, job.chat_id, job.status_message_id, f"🛑 Cancelled: {job.file_name}")
        else:
            await _safe_edit(app, job.chat_id, job.status_message_id, f"❌ Failed {job.file_name}: {exc}")
            await app.bot.send_message(chat_id=job.chat_id, text=f"❌ Error on `{job.file_name}`:\n{exc}")
        shutil.rmtree(work_dir, ignore_errors=True)
    finally:
        STATE.active_proc = None


async def queue_worker(app: Application) -> None:
    while True:
        job = await STATE.queue.get()
        STATE.pending_jobs.pop(job.job_id, None)
        if job.file_name in STATE.pending_names:
            STATE.pending_names.remove(job.file_name)
        if job.job_id in STATE.cancelled_jobs:
            STATE.cancelled_jobs.discard(job.job_id)
            STATE.queue.task_done()
            continue
        STATE.active_name = job.file_name
        STATE.active_job_id = job.job_id
        STATE.active_chat_id = job.chat_id
        try:
            await _run_job(app, job)
        finally:
            STATE.cancelled_jobs.discard(job.job_id)
            STATE.active_name = None
            STATE.active_job_id = None
            STATE.active_chat_id = None
            STATE.active_proc = None
            STATE.queue.task_done()


async def build_and_run() -> None:
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    if not token:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN in environment or .env")

    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    app = (
        Application.builder()
        .token(token)
        .connect_timeout(30)
        .read_timeout(120)
        .write_timeout(120)
        .pool_timeout(30)
        .build()
    )
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_start))
    app.add_handler(CommandHandler("model", cmd_model))
    app.add_handler(CommandHandler("crop", cmd_crop))
    app.add_handler(CommandHandler("mode", cmd_mode))
    app.add_handler(CommandHandler("quota", cmd_quota))
    app.add_handler(CommandHandler("queue", cmd_queue))
    app.add_handler(CommandHandler("recrop", cmd_recrop))
    app.add_handler(CommandHandler("cancel", cmd_cancel))
    app.add_handler(CallbackQueryHandler(handle_model_callback, pattern=r"^model:"))
    app.add_handler(CallbackQueryHandler(handle_crop_callback, pattern=r"^crop:"))
    app.add_handler(CallbackQueryHandler(handle_cancel_callback, pattern=r"^cancel:"))
    app.add_handler(MessageHandler(filters.Document.PDF, handle_pdf))

    await app.initialize()
    await app.bot.set_my_commands(
        [
            BotCommand("start", "Intro, current mode & model chain"),
            BotCommand("model", "Choose Gemini model (tap buttons)"),
            BotCommand("crop", "Choose Allen full-cropper (Off/Old/New)"),
            BotCommand("mode", "Switch mode: /mode deep or /mode fast"),
            BotCommand("recrop", "Reply to PDF/ZIP/HTML to re-crop missing page(s)"),
            BotCommand("cancel", "Cancel active or queued task"),
            BotCommand("quota", "Show today's per-model Gemini RPM/TPM/RPD"),
            BotCommand("queue", "Show active & waiting PDFs"),
            BotCommand("help", "Show all commands & usage"),
        ]
    )
    await app.start()
    worker_task = asyncio.create_task(queue_worker(app))

    render_url = (os.environ.get("RENDER_EXTERNAL_URL") or "").strip().rstrip("/")
    port = int(os.environ.get("PORT", "10000"))

    web_app = web.Application()

    async def health(_req: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "active": STATE.active_name, "queued": len(STATE.pending_names)})

    web_app.router.add_get("/", health)
    web_app.router.add_get("/health", health)

    if render_url:
        webhook_path = f"/webhook/{token}"
        webhook_url = f"{render_url}{webhook_path}"

        async def handle_webhook(req: web.Request) -> web.Response:
            data = await req.json()
            update = Update.de_json(data, app.bot)
            await app.update_queue.put(update)
            return web.Response(text="ok")

        web_app.router.add_post(webhook_path, handle_webhook)
        await app.bot.set_webhook(url=webhook_url)
        print(f"[BOT] Running in WEBHOOK mode -> {render_url}/health", flush=True)
    else:
        await app.bot.delete_webhook(drop_pending_updates=False)
        await app.updater.start_polling(allowed_updates=Update.ALL_TYPES)
        print("[BOT] Running in POLLING mode (local)", flush=True)

    runner = web.AppRunner(web_app)
    await runner.setup()
    site = web.TCPSite(runner, host="0.0.0.0", port=port)
    await site.start()
    _log_bot_mem("startup")

    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        worker_task.cancel()
        if not render_url and app.updater:
            await app.updater.stop()
        await runner.cleanup()
        await app.stop()
        await app.shutdown()


def main() -> None:
    asyncio.run(build_and_run())


if __name__ == "__main__":
    main()
