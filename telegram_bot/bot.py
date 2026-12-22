"""Lean Telegram bot powered purely by MinerU draft + AI v2 (OpenRouter + Gemini).

Features:
- Sequential asyncio.Queue: upload multiple PDFs -> finishes each completely and sends
  its `.zip`, standalone `.html`, and a compact summary.
- Runs each PDF inside an isolated subprocess (`worker.py`) for Render Free (512 MB) safety.
- Webhook mode on Render (`RENDER_EXTERNAL_URL` auto-detected) + `/health` HTTP server;
  polling mode automatically when running locally.
- Commands: `/start`, `/help`, `/queue`, `/cancel`.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import time
import uuid
import json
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

from telegram_bot.constants import load_dotenv_light

load_dotenv_light(ROOT_DIR / ".env")

BOT_DIR = Path(__file__).resolve().parent
JOBS_DIR = BOT_DIR / "tmp_jobs"


def _allowed_user_ids() -> set[int]:
    raw = (os.environ.get("ALLOWED_USER_IDS") or "").strip()
    return {int(p.strip()) for p in raw.split(",") if p.strip().isdigit()}


def _is_authorized(update: Update) -> bool:
    allowed = _allowed_user_ids()
    if not allowed:
        return True
    uid = update.effective_user.id if update.effective_user else None
    return uid in allowed


@dataclass
class PdfJob:
    job_id: str
    chat_id: int
    file_id: str
    file_name: str
    status_message_id: int
    chapter_override: str | None = None
    cancelled: bool = False


class BotState:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[PdfJob] = asyncio.Queue()
        self.active_job: PdfJob | None = None
        self.active_proc: asyncio.subprocess.Process | None = None
        self.pending_jobs: list[PdfJob] = []
        self.worker_task: asyncio.Task[None] | None = None

    def cancel_job(self, job_id: str, chat_id: int) -> tuple[bool, str]:
        if self.active_job and self.active_job.job_id == job_id:
            if self.active_job.chat_id != chat_id:
                return False, "Not your job."
            self.active_job.cancelled = True
            proc = self.active_proc
            if proc and proc.returncode is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            return True, f"Cancelling `{self.active_job.file_name}`..."
        for idx, pj in enumerate(self.pending_jobs):
            if pj.job_id == job_id:
                if pj.chat_id != chat_id:
                    return False, "Not your job."
                pj.cancelled = True
                self.pending_jobs.pop(idx)
                return True, f"Removed `{pj.file_name}` from queue."
        return False, "Job already finished or not found."


STATE = BotState()


def _cancel_markup(job_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[InlineKeyboardButton("❌ Cancel", callback_data=f"cancel:{job_id}")]])


async def _safe_edit(
    app: Application,
    chat_id: int,
    message_id: int,
    text: str,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    try:
        await app.bot.edit_message_text(
            chat_id=chat_id,
            message_id=message_id,
            text=text,
            reply_markup=reply_markup,
        )
    except Exception:
        pass


async def _send_doc(bot: Any, chat_id: int, file_path: Path, caption: str) -> None:
    with file_path.open("rb") as f:
        await bot.send_document(chat_id=chat_id, document=f, filename=file_path.name, caption=caption)


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    await update.message.reply_text(
        "👋 *Minerunet AI v2 Bot*\n\n"
        "Send any PDF (add a caption to set a custom chapter name).\n"
        "• Pipeline: MinerU draft → 3-page AI batches (OpenRouter + Gemini) → 300 DPI crops + SVGs → standalone HTML + ZIP\n"
        "• Commands: `/queue`, `/cancel`, `/help`",
        parse_mode="Markdown",
    )


async def cmd_queue(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    lines: list[str] = []
    if STATE.active_job:
        lines.append(f"▶️ Running: `{STATE.active_job.file_name}` (id: `{STATE.active_job.job_id}`)")
    if STATE.pending_jobs:
        lines.append(f"⏳ Queued ({len(STATE.pending_jobs)}):")
        for i, pj in enumerate(STATE.pending_jobs, 1):
            lines.append(f"  {i}. `{pj.file_name}` (id: `{pj.job_id}`)")
    await update.message.reply_text("\n".join(lines) if lines else "Queue is empty.", parse_mode="Markdown")


async def cmd_cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    target = (context.args[0].strip() if context.args else "") or (
        STATE.active_job.job_id if STATE.active_job else ""
    )
    if not target:
        await update.message.reply_text("No active job to cancel.")
        return
    _ok, msg = STATE.cancel_job(target, update.effective_chat.id)
    await update.message.reply_text(msg, parse_mode="Markdown")


async def handle_cancel_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    if not q:
        return
    await q.answer()
    job_id = (q.data or "").split(":", 1)[1] if ":" in (q.data or "") else ""
    _ok, msg = STATE.cancel_job(job_id, update.effective_chat.id)
    await q.message.reply_text(msg, parse_mode="Markdown")


async def handle_pdf(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        return
    doc = update.message.document if update.message else None
    if not doc or not (doc.file_name or "").lower().endswith(".pdf"):
        await update.message.reply_text("Please send a `.pdf` file.", parse_mode="Markdown")
        return

    chat_id = update.effective_chat.id
    job_id = uuid.uuid4().hex[:8]
    custom_name = (update.message.caption or "").strip() or None
    pos = len(STATE.pending_jobs) + (1 if STATE.active_job else 0) + 1
    status_msg = await update.message.reply_text(
        f"📥 Queued #{pos}: {doc.file_name}" + (f" (as: {custom_name})" if custom_name else ""),
        reply_markup=_cancel_markup(job_id),
    )
    job = PdfJob(
        job_id=job_id,
        chat_id=chat_id,
        file_id=doc.file_id,
        file_name=doc.file_name,
        status_message_id=status_msg.message_id,
        chapter_override=custom_name,
    )
    STATE.pending_jobs.append(job)
    await STATE.queue.put(job)


async def _run_job(app: Application, job: PdfJob) -> None:
    job_dir = JOBS_DIR / job.job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    job_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = job_dir / job.file_name
    result_path = job_dir / "result.json"
    status_file = job_dir / "status.txt"
    stderr_log = job_dir / "stderr.log"

    try:
        await _safe_edit(app, job.chat_id, job.status_message_id, f"⬇️ Downloading {job.file_name}...", _cancel_markup(job.job_id))
        tg_file = await app.bot.get_file(job.file_id)
        await tg_file.download_to_drive(custom_path=str(pdf_path))
        if job.cancelled:
            return

        cmd = [
            sys.executable,
            str(BOT_DIR / "worker.py"),
            str(pdf_path),
            "--work-dir",
            str(job_dir / "work"),
            "--result-json",
            str(result_path),
            "--status-file",
            str(status_file),
        ]
        if job.chapter_override:
            cmd.extend(["--chapter", job.chapter_override])

        env = os.environ.copy()
        env["SKIP_RAPIDOCR"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        with stderr_log.open("wb") as err_f:
            proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(ROOT_DIR), env=env, stderr=err_f)
            STATE.active_proc = proc
            last_txt = ""
            last_edit = 0.0
            while proc.returncode is None:
                await asyncio.sleep(2.5)
                if status_file.is_file():
                    try:
                        cur = status_file.read_text(encoding="utf-8").strip()
                    except OSError:
                        cur = ""
                    if cur and cur != last_txt and (time.time() - last_edit) >= 3.0:
                        last_txt = cur
                        last_edit = time.time()
                        await _safe_edit(app, job.chat_id, job.status_message_id, cur, _cancel_markup(job.job_id))
            rc = await proc.wait()
            STATE.active_proc = None

        if job.cancelled:
            await _safe_edit(app, job.chat_id, job.status_message_id, f"❌ Cancelled: {job.file_name}")
            return

        if not result_path.is_file():
            err_tail = stderr_log.read_text(encoding="utf-8", errors="ignore")[-1200:] if stderr_log.is_file() else ""
            raise RuntimeError(f"Worker exited with code {rc}\n{err_tail}")
        res = json.loads(result_path.read_text(encoding="utf-8"))
        if not res.get("ok"):
            raise RuntimeError(res.get("error") or "Processing failed")

        zip_path = Path(res["zip_path"])
        html_path = Path(res["html_path"])
        await _send_doc(app.bot, job.chat_id, zip_path, f"📦 {res['chapter']} — ZIP bundle")
        await _send_doc(app.bot, job.chat_id, html_path, f"🌐 {res['chapter']} — Standalone HTML")
        if res.get("compact_summary_html"):
            await app.bot.send_message(chat_id=job.chat_id, text=res["compact_summary_html"], parse_mode="HTML")
        else:
            await app.bot.send_message(chat_id=job.chat_id, text=res["compact_summary"])
        await _safe_edit(app, job.chat_id, job.status_message_id, f"✅ Done: {job.file_name}")
    except Exception as exc:
        await _safe_edit(app, job.chat_id, job.status_message_id, f"❌ Failed: {job.file_name}\n{str(exc)[:600]}")
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


async def _worker_loop(app: Application) -> None:
    while True:
        job = await STATE.queue.get()
        STATE.pending_jobs = [j for j in STATE.pending_jobs if j.job_id != job.job_id]
        if job.cancelled:
            STATE.queue.task_done()
            continue
        STATE.active_job = job
        try:
            await _run_job(app, job)
        finally:
            STATE.active_job = None
            STATE.active_proc = None
            STATE.queue.task_done()


async def _post_init(app: Application) -> None:
    await app.bot.set_my_commands(
        [
            BotCommand("start", "Intro & usage"),
            BotCommand("help", "How to use the bot"),
            BotCommand("queue", "Show running & queued PDFs"),
            BotCommand("cancel", "Cancel running or queued job"),
        ]
    )
    STATE.worker_task = asyncio.create_task(_worker_loop(app))


async def _run_webhook(app: Application, render_url: str, port: int) -> None:
    webhook_path = "/telegram/webhook"
    webhook_url = render_url.rstrip("/") + webhook_path

    async def handle_health(_req: web.Request) -> web.Response:
        return web.json_response({"ok": True, "mode": "ai_v2"})

    async def handle_webhook(req: web.Request) -> web.Response:
        data = await req.json()
        await app.update_queue.put(Update.de_json(data, app.bot))
        return web.Response(text="ok")

    web_app = web.Application()
    web_app.router.add_get("/", handle_health)
    web_app.router.add_get("/health", handle_health)
    web_app.router.add_post(webhook_path, handle_webhook)
    runner = web.AppRunner(web_app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()

    async with app:
        await app.start()
        await app.bot.set_webhook(url=webhook_url)
        print(f"[BOT] AI v2 running in WEBHOOK mode -> {webhook_url}", flush=True)
        await asyncio.Event().wait()


def main() -> None:
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    if not token:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN environment variable.")

    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    app = Application.builder().token(token).post_init(_post_init).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_start))
    app.add_handler(CommandHandler("queue", cmd_queue))
    app.add_handler(CommandHandler("cancel", cmd_cancel))
    app.add_handler(CallbackQueryHandler(handle_cancel_callback, pattern=r"^cancel:"))
    app.add_handler(MessageHandler(filters.Document.PDF, handle_pdf))

    render_url = (os.environ.get("RENDER_EXTERNAL_URL") or "").strip()
    if render_url:
        port = int(os.environ.get("PORT", "10000"))
        asyncio.run(_run_webhook(app, render_url, port))
    else:
        print("[BOT] AI v2 running in POLLING mode (local)", flush=True)
        app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
