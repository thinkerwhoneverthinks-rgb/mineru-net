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
import json
import os
import shutil
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aiohttp import web
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ai_repair import load_dotenv
from telegram_bot.quota_tracker import QuotaTracker


load_dotenv(ROOT_DIR / ".env")

BOT_DIR = Path(__file__).resolve().parent
JOBS_DIR = BOT_DIR / "tmp_jobs"
QUOTA_STATE_PATH = BOT_DIR / "quota_state.json"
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
    status_message_id: int


class BotState:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[PdfJob] = asyncio.Queue()
        self.pending_names: list[str] = []
        self.active_name: str | None = None
        self.user_modes: dict[int, str] = {}
        self.default_mode: str = os.environ.get("DEFAULT_MODE", "deep").strip().lower()
        if self.default_mode not in ("fast", "deep"):
            self.default_mode = "deep"

    def get_mode(self, chat_id: int) -> str:
        return self.user_modes.get(chat_id, self.default_mode)


STATE = BotState()


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update):
        await update.message.reply_text("⛔ Unauthorized user.")
        return
    mode = STATE.get_mode(update.effective_chat.id)
    text = (
        "👋 *MinerU + Gemini QUIZZY Bot*\n\n"
        "Send 1 or more PDF chapters. I will process them **one by one** and return:\n"
        "1. `.zip` (`JSON + HTML + repairs + images/`)\n"
        "2. Standalone `.html` (with embedded base64 images)\n"
        "3. Live Gemini RPM / TPM / RPD usage report\n\n"
        f"Current mode: *{mode.upper()}*\n"
        f"Top model chain: `{' → '.join(MODELS_LIST)}`\n\n"
        "Commands:\n"
        "• `/mode deep` — Full 3-step (MinerU + Flaws + Page-by-Page Check)\n"
        "• `/mode fast` — MinerU + Flaws & Tail Boundary only\n"
        "• `/quota` — Show today's per-model Gemini usage\n"
        "• `/queue` — Show active & waiting PDFs"
    )
    await update.message.reply_text(text, parse_mode="Markdown")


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
    job_id = uuid.uuid4().hex[:10]
    pos = len(STATE.pending_names) + (1 if STATE.active_name else 0) + 1

    status_msg = await update.message.reply_text(
        f"📥 Queued #{pos}: `{doc.file_name}` (mode: *{mode.upper()}*)",
        parse_mode="Markdown",
    )
    job = PdfJob(
        job_id=job_id,
        chat_id=chat_id,
        file_id=doc.file_id,
        file_name=doc.file_name,
        mode=mode,
        status_message_id=status_msg.message_id,
    )
    STATE.pending_names.append(doc.file_name)
    await STATE.queue.put(job)


async def _safe_edit(app: Application, chat_id: int, msg_id: int, text: str) -> None:
    try:
        await app.bot.edit_message_text(chat_id=chat_id, message_id=msg_id, text=text)
    except Exception:
        pass


async def _run_job(app: Application, job: PdfJob) -> None:
    work_dir = JOBS_DIR / job.job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = work_dir / job.file_name
    result_path = work_dir / "result.json"
    status_file = work_dir / "status.txt"

    try:
        await _safe_edit(app, job.chat_id, job.status_message_id, f"⬇️ Downloading {job.file_name}...")
        tg_file = await app.bot.get_file(job.file_id)
        await tg_file.download_to_drive(custom_path=str(pdf_path))

        env = dict(os.environ)
        env["SKIP_RAPIDOCR"] = "1"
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
            "--pages-per-batch",
            str(os.environ.get("DEEP_PAGES_PER_BATCH", "4")),
        ]
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(ROOT_DIR), env=env)
        last_status = ""
        while proc.returncode is None:
            if status_file.is_file():
                cur = status_file.read_text(encoding="utf-8", errors="ignore").strip()
                if cur and cur != last_status:
                    last_status = cur
                    await _safe_edit(app, job.chat_id, job.status_message_id, cur)
            await asyncio.sleep(3)

        if not result_path.is_file():
            raise RuntimeError(f"Worker exited with code {proc.returncode} without result.json")

        res: dict[str, Any] = json.loads(result_path.read_text(encoding="utf-8"))
        if not res.get("ok"):
            raise RuntimeError(res.get("error") or "Unknown worker failure")

        zip_path = Path(res["zip_path"])
        html_path = Path(res["html_path"])
        await _safe_edit(app, job.chat_id, job.status_message_id, f"📤 Sending files for {job.file_name}...")

        with zip_path.open("rb") as fz:
            await app.bot.send_document(
                chat_id=job.chat_id,
                document=fz,
                filename=zip_path.name,
                caption=f"📦 {res['chapter']} — Full ZIP ({res['total_questions']} Qs)",
            )
        with html_path.open("rb") as fh:
            await app.bot.send_document(
                chat_id=job.chat_id,
                document=fh,
                filename=html_path.name,
                caption=f"🌐 {res['chapter']} — Standalone HTML",
            )

        summary_lines = [
            f"✅ Done: {res['chapter']} ({res['total_questions']} Qs, mode={res['mode'].upper()})",
            f"• Topics ({len(res['topics'])}): {', '.join(res['topics'])}",
            f"• Issues: {res['before_issues']} → {res['after_issues']}",
            f"• AI patches: flaw/tail={res['flaw_changes']}, deep={res['deep_changes']}",
            res["quota_text"],
        ]
        if res.get("ai_note"):
            summary_lines.append(f"⚠️ {res['ai_note']}")
        await app.bot.send_message(chat_id=job.chat_id, text="\n".join(summary_lines))
        await _safe_edit(app, job.chat_id, job.status_message_id, f"✅ Completed: {job.file_name}")
    except Exception as exc:
        await _safe_edit(app, job.chat_id, job.status_message_id, f"❌ Failed {job.file_name}: {exc}")
        await app.bot.send_message(chat_id=job.chat_id, text=f"❌ Error on `{job.file_name}`:\n{exc}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


async def queue_worker(app: Application) -> None:
    while True:
        job = await STATE.queue.get()
        if job.file_name in STATE.pending_names:
            STATE.pending_names.remove(job.file_name)
        STATE.active_name = job.file_name
        try:
            await _run_job(app, job)
        finally:
            STATE.active_name = None
            STATE.queue.task_done()


async def build_and_run() -> None:
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    if not token:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN in environment or .env")

    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_start))
    app.add_handler(CommandHandler("mode", cmd_mode))
    app.add_handler(CommandHandler("quota", cmd_quota))
    app.add_handler(CommandHandler("queue", cmd_queue))
    app.add_handler(MessageHandler(filters.Document.PDF, handle_pdf))

    await app.initialize()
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
