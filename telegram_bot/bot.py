"""Lean Telegram bot powered by MinerU draft + Gemini AI v2 (multi-key + encrypted /apikey pin).

Features:
- Sequential asyncio.Queue: upload multiple PDFs -> finishes each completely and sends
  its `.zip`, standalone `.html`, and a compact summary with 4-point confirmation checks.
- Runs each PDF inside an isolated subprocess (`worker.py`) for Render Free (512 MB) safety.
- Webhook mode on Render (`RENDER_EXTERNAL_URL` auto-detected) + `/health` HTTP server;
  polling mode automatically when running locally.
- Commands: `/start`, `/apikey`, `/crop`, `/queue`, `/cancel`, `/help`.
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

from telegram_bot.constants import (
    ENCRYPTED_KEY_PREFIX,
    SELECTABLE_CROPPERS,
    cropper_label,
    decrypt_api_key,
    encrypt_api_key,
    load_dotenv_light,
    mask_api_key,
    parse_api_keys,
    parse_cropper_from_text,
    parse_owner_user_ids,
)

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


def _is_owner(user_id: int | None) -> bool:
    owners = parse_owner_user_ids()
    if not owners:
        # Backward-compatible until OWNER_USER_ID / OWNER_USER_IDS is configured in env
        return True
    return user_id in owners


def _env_gemini_keys() -> list[str]:
    return parse_api_keys(
        ",".join(p for p in (os.environ.get("GEMINI_API_KEY") or "", os.environ.get("GOOGLE_API_KEY") or "") if p.strip())
    )


def _encryption_secret() -> str:
    return (os.environ.get("APIKEY_ENCRYPTION_SECRET") or os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()


async def _load_pinned_user_keys(bot: Any, chat_id: int) -> tuple[list[str], Any]:
    """Return (decrypted_keys, pinned_message_obj_if_ours)."""
    try:
        chat = await bot.get_chat(chat_id)
    except Exception:
        return [], None
    pin = getattr(chat, "pinned_message", None)
    text = (getattr(pin, "text", None) or getattr(pin, "caption", None) or "") if pin else ""
    if ENCRYPTED_KEY_PREFIX not in text:
        return [], None
    decrypted = decrypt_api_key(text, _encryption_secret())
    if not decrypted:
        return [], pin
    return parse_api_keys(decrypted), pin


@dataclass
class PdfJob:
    job_id: str
    chat_id: int
    user_id: int | None
    file_id: str
    file_name: str
    status_message_id: int
    chapter_override: str | None = None
    cropper: str = "none"
    cancelled: bool = False


class BotState:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[PdfJob] = asyncio.Queue()
        self.active_job: PdfJob | None = None
        self.active_proc: asyncio.subprocess.Process | None = None
        self.pending_jobs: list[PdfJob] = []
        self.user_croppers: dict[int, str] = {}
        self.worker_task: asyncio.Task[None] | None = None

    def get_cropper(self, chat_id: int) -> str:
        return self.user_croppers.get(chat_id, "none")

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
    chat_id = update.effective_chat.id
    uid = update.effective_user.id if update.effective_user else None
    cur_crop = STATE.get_cropper(chat_id)
    pinned_keys, _pin = await _load_pinned_user_keys(context.bot, chat_id)
    if pinned_keys:
        key_status = f"Pinned ({len(pinned_keys)} key{'s' if len(pinned_keys) != 1 else ''})"
    elif _is_owner(uid) and _env_gemini_keys():
        key_status = f"Owner env ({len(_env_gemini_keys())} key{'s' if len(_env_gemini_keys()) != 1 else ''})"
    else:
        key_status = "Not set — use `/apikey YOUR_KEY`"
    await update.message.reply_text(
        "👋 *Minerunet Gemini Bot*\n\n"
        f"Gemini API key: *{key_status}*\n"
        f"Allen full-cropper: *{cropper_label(cur_crop)}*\n"
        "Send any PDF (add a caption to set a custom chapter name, or include `old allen` / `new allen`).\n"
        "• Pipeline: MinerU draft → 3-page Gemini batches → strong verify & 4-point audit → 300 DPI crops + SVGs → HTML + ZIP\n"
        "• Commands: `/apikey`, `/crop`, `/queue`, `/cancel`, `/help`",
        parse_mode="Markdown",
    )


async def cmd_apikey(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    uid = update.effective_user.id if update.effective_user else None
    raw_arg = " ".join(context.args).strip() if context.args else ""

    if not raw_arg:
        pinned_keys, _pin = await _load_pinned_user_keys(context.bot, chat_id)
        lines: list[str] = ["🔑 *Gemini API Key Status*"]
        if pinned_keys:
            masked = ", ".join(f"`{mask_api_key(k)}`" for k in pinned_keys)
            lines.append(f"• Saved (encrypted pin): {masked}")
        else:
            lines.append("• Saved (encrypted pin): None")
        if _is_owner(uid):
            ek = _env_gemini_keys()
            lines.append(f"• Owner env keys: {len(ek)} configured")
        lines.append("\nTo set (supports comma-separated multiple keys):\n`/apikey YOUR_GEMINI_KEY`")
        lines.append("To remove saved pin:\n`/apikey clear`")
        await update.message.reply_text("\n".join(lines), parse_mode="Markdown")
        return

    # Always delete user's message with plaintext key immediately
    try:
        await update.message.delete()
    except Exception:
        pass

    if raw_arg.lower() in ("clear", "delete", "remove", "reset"):
        _keys, pin = await _load_pinned_user_keys(context.bot, chat_id)
        if pin is not None:
            try:
                await context.bot.unpin_chat_message(chat_id=chat_id, message_id=pin.message_id)
            except Exception:
                pass
            try:
                await context.bot.delete_message(chat_id=chat_id, message_id=pin.message_id)
            except Exception:
                pass
            await context.bot.send_message(chat_id=chat_id, text="🗑️ Removed your encrypted Gemini API key pin.")
        else:
            await context.bot.send_message(chat_id=chat_id, text="No saved Gemini API key pin found.")
        return

    keys = parse_api_keys(raw_arg)
    if not keys:
        await context.bot.send_message(
            chat_id=chat_id,
            text="⚠️ No valid key found. Usage: `/apikey YOUR_GEMINI_KEY` (or comma-separated keys).",
            parse_mode="Markdown",
        )
        return

    enc_token = encrypt_api_key(",".join(keys), _encryption_secret())
    pin_text = (
        "🔐 <b>Saved Gemini API key (encrypted — keep pinned)</b>\n"
        f"<code>{enc_token}</code>\n"
        "<i>Used only by this bot. Use /apikey clear to remove.</i>"
    )
    _old_keys, old_pin = await _load_pinned_user_keys(context.bot, chat_id)
    updated_existing = False
    if old_pin is not None:
        try:
            await context.bot.edit_message_text(
                chat_id=chat_id,
                message_id=old_pin.message_id,
                text=pin_text,
                parse_mode="HTML",
            )
            updated_existing = True
        except Exception:
            updated_existing = False

    if not updated_existing:
        sent = await context.bot.send_message(chat_id=chat_id, text=pin_text, parse_mode="HTML")
        try:
            await context.bot.pin_chat_message(chat_id=chat_id, message_id=sent.message_id, disable_notification=True)
        except Exception:
            await context.bot.send_message(
                chat_id=chat_id,
                text="⚠️ Could not pin the encrypted key message automatically — please pin the message above manually (and give the bot Pin permission in groups).",
            )

    masked = ", ".join(f"`{mask_api_key(k)}`" for k in keys)
    warn = ""
    if not any(k.startswith("AIza") for k in keys):
        warn = "\n⚠️ Note: Gemini keys usually start with `AIza` — double-check if extraction fails."
    await context.bot.send_message(
        chat_id=chat_id,
        text=f"✅ Saved {len(keys)} Gemini key{'s' if len(keys) != 1 else ''} (encrypted in pin): {masked}\n"
        "Your message was deleted for security." + warn,
        parse_mode="Markdown",
    )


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
        "Choose Allen full-cropper for questions with `>1` real raster image (or image-tables):\n"
        f"Current: *{cropper_label(cur)}*",
        parse_mode="Markdown",
        reply_markup=InlineKeyboardMarkup(rows),
    )


async def handle_crop_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    if not q:
        return
    await q.answer()
    choice = (q.data or "").split(":", 1)[1] if ":" in (q.data or "") else ""
    if choice not in {k for k, _ in SELECTABLE_CROPPERS}:
        return
    STATE.user_croppers[update.effective_chat.id] = choice
    await q.edit_message_text(
        f"✅ Allen full-cropper set to *{cropper_label(choice)}*",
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
    user_id = update.effective_user.id if update.effective_user else None

    pinned_keys, _pin = await _load_pinned_user_keys(context.bot, chat_id)
    has_env_access = _is_owner(user_id) and bool(_env_gemini_keys())
    if not pinned_keys and not has_env_access:
        await update.message.reply_text(
            "🔑 No Gemini API key found for your account.\n"
            "Set your own key first with:\n`/apikey YOUR_GEMINI_KEY`\n"
            "(It will be encrypted and stored in a pinned message, and your message will be deleted.)",
            parse_mode="Markdown",
        )
        return

    job_id = uuid.uuid4().hex[:8]
    raw_caption = (update.message.caption or "").strip()
    caption_crop = parse_cropper_from_text(raw_caption)
    chosen_cropper = caption_crop if caption_crop is not None else STATE.get_cropper(chat_id)
    # Strip cropper keyword from custom chapter name if caption was just 'old allen' / 'new allen'
    custom_name = raw_caption or None
    if caption_crop is not None and raw_caption.lower().replace("_", " ") in ("old allen", "new allen", "allen old", "allen new", "off", "none", "no crop", "nocrop"):
        custom_name = None

    key_tag = f"pin×{len(pinned_keys)}" if pinned_keys else "owner-env"
    pos = len(STATE.pending_jobs) + (1 if STATE.active_job else 0) + 1
    status_msg = await update.message.reply_text(
        f"📥 Queued #{pos}: {doc.file_name} (gemini: {key_tag}, crop: {cropper_label(chosen_cropper)})"
        + (f" — as: {custom_name}" if custom_name else ""),
        reply_markup=_cancel_markup(job_id),
    )
    job = PdfJob(
        job_id=job_id,
        chat_id=chat_id,
        user_id=user_id,
        file_id=doc.file_id,
        file_name=doc.file_name,
        status_message_id=status_msg.message_id,
        chapter_override=custom_name,
        cropper=chosen_cropper,
    )
    STATE.pending_jobs.append(job)
    await STATE.queue.put(job)
    _ensure_worker_started(context.application)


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
            "--cropper",
            job.cropper,
        ]
        if job.chapter_override:
            cmd.extend(["--chapter", job.chapter_override])

        env = os.environ.copy()
        env["SKIP_RAPIDOCR"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        user_keys, _pin = await _load_pinned_user_keys(app.bot, job.chat_id)
        if user_keys:
            env["USER_GEMINI_API_KEYS"] = ",".join(user_keys)
        else:
            env.pop("USER_GEMINI_API_KEYS", None)
        allow_env = _is_owner(job.user_id)
        env["ALLOW_ENV_GEMINI_KEYS"] = "1" if allow_env else "0"
        if not allow_env:
            env.pop("GEMINI_API_KEY", None)
            env.pop("GOOGLE_API_KEY", None)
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
        except Exception as exc:
            print(f"[BOT] Unexpected worker loop error: {exc}", flush=True)
        finally:
            STATE.active_job = None
            STATE.active_proc = None
            STATE.queue.task_done()


def _ensure_worker_started(app: Application) -> None:
    """Start the sequential queue consumer if not already running (fixes webhook mode!)."""
    if STATE.worker_task is None or STATE.worker_task.done():
        STATE.worker_task = asyncio.create_task(_worker_loop(app))
        print("[BOT] Queue worker loop started.", flush=True)


async def _post_init(app: Application) -> None:
    await app.bot.set_my_commands(
        [
            BotCommand("start", "Intro & usage"),
            BotCommand("apikey", "Set/view/clear encrypted Gemini API key"),
            BotCommand("crop", "Choose Allen full-cropper (Off/Old/New)"),
            BotCommand("help", "How to use the bot"),
            BotCommand("queue", "Show running & queued PDFs"),
            BotCommand("cancel", "Cancel running or queued job"),
        ]
    )
    _ensure_worker_started(app)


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
        await _post_init(app)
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
    app.add_handler(CommandHandler("apikey", cmd_apikey))
    app.add_handler(CommandHandler("crop", cmd_crop))
    app.add_handler(CommandHandler("queue", cmd_queue))
    app.add_handler(CommandHandler("cancel", cmd_cancel))
    app.add_handler(CallbackQueryHandler(handle_crop_callback, pattern=r"^crop:"))
    app.add_handler(CallbackQueryHandler(handle_cancel_callback, pattern=r"^cancel:"))
    app.add_handler(MessageHandler(filters.Document.PDF | filters.Document.FileExtension("pdf"), handle_pdf))

    render_url = (os.environ.get("RENDER_EXTERNAL_URL") or "").strip()
    if render_url:
        port = int(os.environ.get("PORT", "10000"))
        asyncio.run(_run_webhook(app, render_url, port))
    else:
        print("[BOT] AI v2 running in POLLING mode (local)", flush=True)
        app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
