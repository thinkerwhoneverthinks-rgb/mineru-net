"""Lean Telegram bot powered by MinerU draft + Gemini AI v2.

Features:
- Sequential asyncio.Queue: upload multiple PDFs -> finishes each completely and sends
  its `.zip`, standalone `.html`, and a compact summary with 4-point + table audit checks.
- Isolated subprocess (`worker.py`) per job for Render Free (512 MB) safety.
- Unified pinned message persists encrypted `/apikey`, `/models` selection, and daily `/quota`
  usage across Render restarts and redeploys.
- Partial progress delivery if a model hits quota mid-PDF (sends partial HTML/ZIP +
  `partial_progress.json` with embedded resume prompt so zero quota is wasted).
- Commands: `/start`, `/apikey`, `/models`, `/quota`, `/mnet`, `/build`, `/test`, `/crop`,
  `/queue`, `/cancel`, `/help`.
"""

from __future__ import annotations

import asyncio
import html as _html
import json
import os
import re
import shutil
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aiohttp import web
from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.error import NetworkError, RetryAfter, TimedOut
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
    MODELS_STATE_PREFIX,
    QUOTA_STATE_PREFIX,
    SELECTABLE_CROPPERS,
    SELECTABLE_MODELS,
    SELECTABLE_OPENROUTER_MODELS,
    SELECTABLE_PROVIDERS,
    cropper_label,
    decode_models_state,
    decode_quota_state,
    decrypt_api_key,
    encode_models_state,
    encode_quota_state,
    encrypt_api_key,
    load_dotenv_light,
    mask_api_key,
    normalize_quota_state,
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
        return True
    return user_id in owners


def _env_gemini_keys() -> list[str]:
    return parse_api_keys(
        ",".join(p for p in (os.environ.get("GEMINI_API_KEY") or "", os.environ.get("GOOGLE_API_KEY") or "") if p.strip())
    )


def _env_openrouter_keys() -> list[str]:
    return parse_api_keys(os.environ.get("OPENROUTER_API_KEY") or "")


def _encryption_secret() -> str:
    return (os.environ.get("APIKEY_ENCRYPTION_SECRET") or os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()


def _extract_enc_token(text: str) -> str | None:
    m = re.search(rf"{re.escape(ENCRYPTED_KEY_PREFIX)}[A-Za-z0-9_\-=]+", text or "")
    return m.group(0) if m else None


async def _load_pin_state(
    bot: Any, chat_id: int
) -> tuple[list[str], str | None, dict[str, Any] | None, list[str], Any]:
    """Return (decrypted_keys, raw_enc_token, quota_state, selected_models, pinned_msg_if_ours)."""
    try:
        chat = await bot.get_chat(chat_id)
    except Exception:
        return [], None, None, [], None
    pin = getattr(chat, "pinned_message", None)
    text = (getattr(pin, "text", None) or getattr(pin, "caption", None) or "") if pin else ""
    if ENCRYPTED_KEY_PREFIX not in text and QUOTA_STATE_PREFIX not in text and MODELS_STATE_PREFIX not in text:
        return [], None, None, [], None

    enc_token = _extract_enc_token(text)
    keys: list[str] = []
    if enc_token:
        decrypted = decrypt_api_key(enc_token, _encryption_secret())
        if decrypted:
            keys = parse_api_keys(decrypted)
    quota_state = decode_quota_state(text)
    models = decode_models_state(text)
    return keys, enc_token, quota_state, models, pin


def _format_pin_html(
    enc_token: str | None,
    quota_state: dict[str, Any] | None,
    selected_models: list[str] | None = None,
) -> str:
    sections: list[str] = []
    if enc_token:
        sections.append(
            "🔐 <b>Saved Gemini API key (encrypted — keep pinned)</b>\n"
            f"<code>{_html.escape(enc_token)}</code>\n"
            "<i>Used only by this bot. Use /apikey clear to remove key.</i>"
        )
    if selected_models:
        encoded_m = encode_models_state(selected_models)
        sections.append(
            "🤖 <b>Selected Models</b>\n"
            f"<code>{_html.escape(encoded_m)}</code>\n"
            "<i>Use /models to change or reset.</i>"
        )
    if quota_state is not None:
        norm = normalize_quota_state(quota_state, today=str(quota_state.get("d") or "") or None)
        total_calls = sum(norm["c"].values())
        ex_models = [x.split(":", 1)[1] if ":" in x else x for x in norm["x"]]
        ex_line = f" | Exhausted: {', '.join(ex_models)}" if ex_models else ""
        encoded_q = encode_quota_state(norm)
        sections.append(
            f"📊 <b>Gemini Daily Quota ({_html.escape(norm['d'])} PT)</b>\n"
            f"Requests today: <b>{total_calls}</b>{_html.escape(ex_line)}\n"
            f"<code>{_html.escape(encoded_q)}</code>\n"
            "<i>Auto-persists across redeploys. Use /quota to inspect or /quota reset.</i>"
        )
    return "\n\n".join(sections)


async def _save_pin_state(
    bot: Any,
    chat_id: int,
    enc_token: str | None,
    quota_state: dict[str, Any] | None,
    selected_models: list[str] | None = None,
    existing_pin: Any = None,
) -> bool:
    if not enc_token and quota_state is None and not selected_models:
        if existing_pin is not None:
            try:
                await bot.unpin_chat_message(chat_id=chat_id, message_id=existing_pin.message_id)
            except Exception:
                pass
            try:
                await bot.delete_message(chat_id=chat_id, message_id=existing_pin.message_id)
            except Exception:
                pass
        return True

    pin_text = _format_pin_html(enc_token, quota_state, selected_models)
    if existing_pin is not None:
        try:
            await bot.edit_message_text(
                chat_id=chat_id,
                message_id=existing_pin.message_id,
                text=pin_text,
                parse_mode="HTML",
            )
            return True
        except Exception:
            pass

    sent = await bot.send_message(chat_id=chat_id, text=pin_text, parse_mode="HTML")
    try:
        await bot.pin_chat_message(chat_id=chat_id, message_id=sent.message_id, disable_notification=True)
        return True
    except Exception:
        return False


def _resolve_quota_chat_id(job_chat_id: int, user_id: int | None, has_user_keys: bool) -> int:
    if has_user_keys:
        return job_chat_id
    raw = (os.environ.get("QUOTA_CHAT_ID") or "").strip()
    if raw.lstrip("-").isdigit():
        return int(raw)
    return job_chat_id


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
    mode: str = "ai"          # "ai" | "mnet" | "build"
    output_mode: str = "quizzy"  # "quizzy" | "test"
    images_zip_file_id: str | None = None
    images_zip_name: str | None = None
    ak_pdf_file_id: str | None = None
    ak_pdf_name: str | None = None
    sol_pdf_file_id: str | None = None
    sol_pdf_name: str | None = None
    cancelled: bool = False


class BotState:
    def __init__(self) -> None:
        self.queue: asyncio.Queue[PdfJob] = asyncio.Queue()
        self.active_job: PdfJob | None = None
        self.active_proc: asyncio.subprocess.Process | None = None
        self.pending_jobs: list[PdfJob] = []
        self.user_croppers: dict[int, str] = {}
        self.user_mnet_mode: dict[int, bool] = {}
        self.user_v3_mode: dict[int, bool] = {}
        self.user_v4_mode: dict[int, bool] = {}
        self.v3_sessions: dict[int, dict[str, Any]] = {}
        self.user_allen_mode: dict[int, str | None] = {}
        self.user_allen_dpi: dict[int, int] = {}
        self.user_provider: dict[int, str] = {}
        self.user_or_keys: dict[int, list[str]] = {}
        self.user_or_models: dict[int, list[str]] = {}
        self.allen_sessions: dict[int, dict[str, Any]] = {}
        self.user_output_mode: dict[int, str] = {}
        self.user_pending_name: dict[int, str] = {}
        self.pending_build_json: dict[int, dict[str, Any]] = {}
        self.test_multi_mode: dict[int, bool] = {}
        self.test_bundles: dict[int, dict[str, Any]] = {}
        self.pending_role_pdfs: dict[str, dict[str, Any]] = {}
        self.worker_task: asyncio.Task[None] | None = None

    def get_cropper(self, chat_id: int) -> str:
        return self.user_croppers.get(chat_id, "none")

    def get_output_mode(self, chat_id: int) -> str:
        return self.user_output_mode.get(chat_id, "quizzy")

    def is_mnet_mode(self, chat_id: int) -> bool:
        return self.user_mnet_mode.get(chat_id, False)

    def is_v3_mode(self, chat_id: int) -> bool:
        return self.user_v3_mode.get(chat_id, False)

    def is_v4_mode(self, chat_id: int) -> bool:
        return self.user_v4_mode.get(chat_id, False)

    def get_allen_mode(self, chat_id: int) -> str | None:
        return self.user_allen_mode.get(chat_id)

    def get_allen_dpi(self, chat_id: int) -> int:
        return int(self.user_allen_dpi.get(chat_id, 200))

    def get_provider(self, chat_id: int) -> str:
        return self.user_provider.get(chat_id, "auto")

    def get_or_keys(self, chat_id: int) -> list[str]:
        return list(self.user_or_keys.get(chat_id) or [])

    def get_or_models(self, chat_id: int) -> list[str]:
        return list(self.user_or_models.get(chat_id) or [])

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
            text=text[:4000],
            reply_markup=reply_markup,
        )
    except Exception:
        pass


async def _retry_tg(coro_factory: Any, label: str = "Telegram call", max_attempts: int = 4, base_delay: float = 3.0) -> Any:
    """Retry transient Telegram API timeouts/network errors with backoff."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await coro_factory()
        except RetryAfter as exc:
            last_exc = exc
            wait_s = max(float(getattr(exc, "retry_after", 3) or 3) + 1.0, base_delay)
            if attempt == max_attempts:
                raise
            print(f"[BOT] {label} hit RetryAfter; retrying in {wait_s:.1f}s (attempt {attempt}/{max_attempts})", flush=True)
            await asyncio.sleep(wait_s)
        except (TimedOut, NetworkError, asyncio.TimeoutError) as exc:
            last_exc = exc
            if attempt == max_attempts:
                raise
            wait_s = min(30.0, base_delay * attempt)
            print(f"[BOT] {label} failed ({exc}); retrying in {wait_s:.1f}s (attempt {attempt}/{max_attempts})", flush=True)
            await asyncio.sleep(wait_s)
    if last_exc is not None:
        raise last_exc


async def _download_tg_file(bot: Any, file_id: str, dest_path: Path, label: str = "file") -> None:
    """Download a Telegram file with generous retries on timeouts."""
    async def _do() -> None:
        tg_file = await bot.get_file(file_id, read_timeout=120, write_timeout=120, connect_timeout=30)
        await tg_file.download_to_drive(
            custom_path=str(dest_path),
            read_timeout=180,
            write_timeout=180,
            connect_timeout=30,
        )

    await _retry_tg(_do, label=f"download {label}", max_attempts=4, base_delay=3.0)


async def _send_doc(bot: Any, chat_id: int, file_path: Path, caption: str) -> None:
    async def _do() -> None:
        with file_path.open("rb") as f:
            await bot.send_document(
                chat_id=chat_id,
                document=f,
                filename=file_path.name,
                caption=caption[:1000],
                read_timeout=180,
                write_timeout=300,
                connect_timeout=30,
            )

    await _retry_tg(_do, label=f"send {file_path.name}", max_attempts=4, base_delay=4.0)


def _models_keyboard(selected: list[str]) -> InlineKeyboardMarkup:
    sel_set = set(selected)
    rows: list[list[InlineKeyboardButton]] = []
    for key, label in SELECTABLE_MODELS:
        prefix = "✅ " if key in sel_set else "⬜ "
        rows.append([InlineKeyboardButton(f"{prefix}{label}", callback_data=f"mod:{key}")])
    rows.append([
        InlineKeyboardButton("🔄 Reset Default", callback_data="mod:__reset__"),
        InlineKeyboardButton("Done", callback_data="mod:__done__"),
    ])
    return InlineKeyboardMarkup(rows)


def _has_any_api_key(chat_id: int, uid: int | None, pinned_gem_keys: list[str]) -> tuple[bool, bool]:
    has_gem = bool(pinned_gem_keys or (_is_owner(uid) and _env_gemini_keys()))
    has_or = bool(STATE.get_or_keys(chat_id) or _env_openrouter_keys())
    return has_gem, has_or


def _active_pipeline_id(chat_id: int) -> str:
    if STATE.get_allen_mode(chat_id):
        return "p3"
    if STATE.is_v3_mode(chat_id):
        return "p2"
    if STATE.is_mnet_mode(chat_id):
        return "p4"
    if STATE.is_v4_mode(chat_id):
        return "p1"
    return getattr(STATE, "user_pipeline_choice", {}).get(chat_id, "p1")


def _apply_pipeline_choice(chat_id: int, pid: str) -> None:
    if not hasattr(STATE, "user_pipeline_choice"):
        STATE.user_pipeline_choice = {}
    STATE.user_pipeline_choice[chat_id] = pid
    STATE.user_v4_mode[chat_id] = False
    STATE.user_v3_mode[chat_id] = False
    STATE.user_mnet_mode[chat_id] = False
    STATE.user_allen_mode[chat_id] = None
    if pid == "p1":
        STATE.user_v4_mode[chat_id] = True
    elif pid == "p2":
        STATE.user_v3_mode[chat_id] = True
    elif pid == "p3":
        STATE.user_allen_mode[chat_id] = "new_allen"
    elif pid == "p4":
        STATE.user_mnet_mode[chat_id] = True


def _effective_mode(chat_id: int, has_gem: bool, has_or: bool) -> str:
    prov = STATE.get_provider(chat_id)
    if prov == "chat" or (not has_gem and not has_or):
        return "chat"
    return "api"


def _control_panel_text(chat_id: int, has_gem: bool, has_or: bool, quota_today: int) -> str:
    prov = STATE.get_provider(chat_id)
    pid = _active_pipeline_id(chat_id)
    mode = _effective_mode(chat_id, has_gem, has_or)
    out = STATE.get_output_mode(chat_id)

    p_labels = {
        "p1": "P1 · Hybrid (PyMuPDF + MinerU)",
        "p2": "P2 · Check (Draft + 3k Boxes)",
        "p3": f"P3 · Allen ({STATE.get_allen_mode(chat_id) or 'new_allen'} · {STATE.get_allen_dpi(chat_id)} DPI)",
        "p4": "P4 · MinerU Export (0 AI)",
        "p5": "P5 · Direct (Raw MinerU + PDF → JSON)",
        "p6": "P6 · Full AI (Legacy, high quota)",
        "p7": "P7 · Antigravity (MinerU + PDF in 1 ZIP)",
    }
    prov_label = {
        "auto": "Auto (Gemini → OR :free)",
        "gemini": "Gemini Only",
        "openrouter": "OpenRouter :free Only",
        "chat": "Chat Mode (No API key)",
    }.get(prov if (has_gem or has_or) else "chat", "Chat Mode")

    gem_badge = "✅" if has_gem else "❌"
    or_badge = "✅" if has_or else "❌"
    mode_badge = "🤖 API" if mode == "api" else "💬 Chat"
    out_badge = "🧪 Custom Test" if out == "test" else "📚 Chapter HTML"

    no_key_hint = ""
    if mode == "chat" and not (has_gem or has_or):
        no_key_hint = (
            "\n<blockquote expandable>💡 <b>No API key set — Chat Mode active</b>\n"
            "Send any PDF and the bot gives you a ready <b>PDF + JSON</b> pair (prompt already inside!). "
            "Upload both to Gemini/ChatGPT, then paste the 3k-char boxes back here.\n"
            "Want auto API mode? Tap <b>🔑 Keys</b> below!</blockquote>"
        )

    return (
        "<b>⚙️ Minerunet Control Panel</b>\n"
        "<blockquote>"
        f"<b>Provider:</b> <code>{prov_label}</code>\n"
        f"<b>Pipeline:</b> <code>{p_labels.get(pid, 'P1 · Hybrid')}</code>\n"
        f"<b>Mode:</b> {mode_badge}  ·  <b>Output:</b> {out_badge}\n"
        f"<b>Keys:</b> Gemini {gem_badge}  |  OpenRouter {or_badge}  |  Today: <code>{quota_today}</code>"
        "</blockquote>"
        f"{no_key_hint}\n"
        "Tap buttons below to configure, then just <b>send any PDF</b>!"
    )


def _control_panel_keyboard(chat_id: int, has_gem: bool, has_or: bool) -> InlineKeyboardMarkup:
    prov = STATE.get_provider(chat_id) if (has_gem or has_or) else "chat"
    pid = _active_pipeline_id(chat_id)
    out = STATE.get_output_mode(chat_id)

    def _p(key: str, txt: str) -> InlineKeyboardButton:
        return InlineKeyboardButton(f"{'✅ ' if prov == key else ''}{txt}", callback_data=f"pan:prov:{key}")

    def _pl(key: str, txt: str) -> InlineKeyboardButton:
        return InlineKeyboardButton(f"{'✅ ' if pid == key else ''}{txt}", callback_data=f"pan:pipe:{key}")

    return InlineKeyboardMarkup([
        [_p("auto", "Auto"), _p("gemini", "Gemini"), _p("openrouter", "OR :free"), _p("chat", "Chat")],
        [_pl("p1", "P1 Hybrid"), _pl("p2", "P2 Check"), _pl("p3", "P3 Allen")],
        [_pl("p4", "P4 MinerU"), _pl("p5", "P5 Direct"), _pl("p6", "P6 Full AI")],
        [_pl("p7", "🛸 P7 Antigravity (1 ZIP)")],
        [
            InlineKeyboardButton(f"{'✅ ' if out == 'quizzy' else ''}📚 Chapter", callback_data="pan:out:quizzy"),
            InlineKeyboardButton(f"{'✅ ' if out == 'test' else ''}🧪 Test", callback_data="pan:out:test"),
        ],
        [
            InlineKeyboardButton("🔑 Keys", callback_data="pan:keys"),
            InlineKeyboardButton("🤖 Models", callback_data="pan:models"),
            InlineKeyboardButton("❓ Help", callback_data="pan:help"),
        ],
    ])


async def handle_panel_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer()
    chat_id = query.message.chat_id if query.message else 0
    uid = update.effective_user.id if update.effective_user else None
    parts = query.data.split(":")
    action = parts[1] if len(parts) > 1 else ""
    val = parts[2] if len(parts) > 2 else ""

    if action == "prov":
        STATE.user_provider[chat_id] = val
    elif action == "pipe":
        _apply_pipeline_choice(chat_id, val)
    elif action == "out":
        STATE.user_output_mode[chat_id] = val
    elif action == "keys":
        await query.message.reply_text(
            "<b>🔑 Manage API Keys</b>\n"
            "<blockquote>"
            "• <b>Gemini:</b> <code>/apikey AIza...</code>\n"
            "• <b>OpenRouter (:free):</b> <code>/orkey sk-or-...</code>\n"
            "• <b>Clear:</b> <code>/apikey clear</code> or <code>/orkey clear</code>"
            "</blockquote>\n"
            "Your key message is <b>deleted immediately</b> for security.",
            parse_mode="HTML",
        )
        return
    elif action == "models":
        await query.message.reply_text(
            "🤖 <b>AI Provider &amp; Free Model Switcher</b>\n"
            "Strictly <code>:free</code> OpenRouter vision models only.",
            parse_mode="HTML",
            reply_markup=_provider_keyboard(chat_id),
        )
        return
    elif action == "help":
        await _send_rich_help(query.message)
        return

    pinned_keys, _enc, quota_state, _sm, _pin = await _load_pin_state(context.bot, chat_id)
    has_gem, has_or = _has_any_api_key(chat_id, uid, pinned_keys)
    norm_q = normalize_quota_state(quota_state)
    total_today = sum(norm_q["c"].values())
    try:
        await query.edit_message_text(
            _control_panel_text(chat_id, has_gem, has_or, total_today),
            parse_mode="HTML",
            reply_markup=_control_panel_keyboard(chat_id, has_gem, has_or),
        )
    except Exception:
        pass


async def cmd_keys(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    uid = update.effective_user.id if update.effective_user else None
    pinned_keys, _enc, _q, _sm, _pin = await _load_pin_state(context.bot, chat_id)
    has_gem, has_or = _has_any_api_key(chat_id, uid, pinned_keys)
    await update.message.reply_text(
        "<b>🔑 API Keys Status</b>\n"
        "<blockquote>"
        f"• Gemini: {'✅ Set' if has_gem else '❌ Not set'}\n"
        f"• OpenRouter (:free): {'✅ Set' if has_or else '❌ Not set'}"
        "</blockquote>\n"
        "<b>Set / Clear:</b>\n"
        "• <code>/apikey YOUR_GEMINI_KEY</code>\n"
        "• <code>/orkey sk-or-...</code>\n"
        "• <code>/apikey clear</code> · <code>/orkey clear</code>\n\n"
        "<i>No key? Bot automatically runs in Chat Mode!</i>",
        parse_mode="HTML",
    )


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    uid = update.effective_user.id if update.effective_user else None
    pinned_keys, _enc, quota_state, _sel_models, _pin = await _load_pin_state(context.bot, chat_id)
    has_gem, has_or = _has_any_api_key(chat_id, uid, pinned_keys)
    norm_q = normalize_quota_state(quota_state)
    total_today = sum(norm_q["c"].values())
    await update.message.reply_text(
        _control_panel_text(chat_id, has_gem, has_or, total_today),
        parse_mode="HTML",
        reply_markup=_control_panel_keyboard(chat_id, has_gem, has_or),
    )


async def _send_rich_help(target_msg: Any) -> None:
    await target_msg.reply_text(
        "<b>📖 Minerunet Bot — Complete Guide</b>\n\n"
        "<b>Clean Menu (5 Commands Only)</b>\n"
        "<blockquote>"
        "• <code>/start</code> — One-tap Control Panel (Provider, Pipeline, Mode, Output)\n"
        "• <code>/keys</code> — Set/check Gemini &amp; OpenRouter API keys\n"
        "• <code>/models</code> — Switch provider &amp; pick Gemini / <code>:free</code> models\n"
        "• <code>/queue</code> — View/cancel running &amp; queued jobs\n"
        "• <code>/help</code> — This guide"
        "</blockquote>\n\n"
        "<blockquote expandable><b>P1 · Hybrid (Recommended · 0 AI calls)</b>\n"
        "PyMuPDF (<code>parser.py</code> + <code>detector.py</code>) extracts clean 2-col Q#, options, topics &amp; Answer Key, "
        "then merges MinerU LaTeX formulas, HTML tables &amp; images by exact bbox. "
        "Also sends <code>*_v4_check.json</code> if you want to spot-check in AI chat.</blockquote>\n"
        "<blockquote expandable><b>P2 · Check (Draft + 3k Copy Boxes)</b>\n"
        "MinerU parses the PDF into a draft JSON. Works on <i>any</i> PDF (even scanned). "
        "Splits PDFs &gt; 6 pages into sequential chunks — <b>Chunk 2 sends only after you tap Done on Chunk 1</b> (zero scrolling!). "
        "Paste Gemini's 3k-char patch boxes back one by one, then tap <b>🚀 Build Now</b>.</blockquote>\n"
        "<blockquote expandable><b>P3 · Allen (1 Q/page Cropper · Zero Mixing)</b>\n"
        "Uses Old/New Allen cropper (adjustable 150–250 DPI) to place 1 question per page (max 100 Qs/PDF). "
        "Cross-checks Cropper AK vs MinerU AK and sends a <b>red-highlighted AK image</b> for any mismatch. "
        "Includes a multi-select Fixer grid (flagged Q#s first) → <b>1 combined PDF</b> → Auto API or Manual 3k boxes.</blockquote>\n"
        "<blockquote expandable><b>P4 · MinerU Export (0 AI calls)</b>\n"
        "Runs only MinerU and sends 1 bundle ZIP (keep for <code>/build</code>) + JSON with embedded prompt "
        "(6-page PDF+JSON pairs if &gt; 6 pages).</blockquote>\n"
        "<blockquote expandable><b>P5 · Direct (Raw MinerU + PDF → Full JSON · ~2–3 calls)</b>\n"
        "Runs MinerU once, then sends raw MinerU blocks + PDF page PNGs in 6-page chunks straight to the AI "
        "so the AI writes the complete JSON directly (no Python draft, no rebox/verify loops).</blockquote>\n"
        "<blockquote expandable><b>P6 · Full AI (Legacy · High Quota)</b>\n"
        "Original end-to-end AI pipeline (~12–30+ API calls/PDF). Resumes from the <b>exact stopped page</b> when switching models/providers — never restarts from page 1! "
        "Only saves partial progress if all providers exhaust.</blockquote>\n"
        "<blockquote expandable><b>P7 · Antigravity (1 ZIP · 0 AI calls)</b>\n"
        "Runs only MinerU and sends <b>1 ZIP</b> containing MinerU results (<code>content_list.json</code>, <code>.md</code>, <code>images/*</code>) "
        "<b>plus the original PDF itself</b>. If the combined ZIP exceeds the upload limit (2 GB / Bot API cap), it automatically falls back to sending just the MinerU-only ZIP like P4.</blockquote>\n\n"
        "<i>Tip: Sending a final <code>.json</code> back anytime builds standalone HTML immediately (0 AI calls).</i>",
        parse_mode="HTML",
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    await _send_rich_help(update.message)


async def cmd_apikey(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    uid = update.effective_user.id if update.effective_user else None
    raw_arg = " ".join(context.args).strip() if context.args else ""

    if not raw_arg:
        pinned_keys, _enc, _q, _m, _pin = await _load_pin_state(context.bot, chat_id)
        lines: list[str] = ["🔑 *Gemini API Key Status*"]
        if pinned_keys:
            masked = ", ".join(f"`{mask_api_key(k)}`" for k in pinned_keys)
            lines.append(f"• Saved (encrypted pin): {masked}")
        else:
            lines.append("• Saved (encrypted pin): None")
        if _is_owner(uid):
            ek = _env_gemini_keys()
            lines.append(f"• Owner env keys: {len(ek)} configured")
        lines.append("\nSet (supports comma-separated multiple keys):\n`/apikey YOUR_GEMINI_KEY`")
        lines.append("Remove saved pin:\n`/apikey clear`")
        await update.message.reply_text("\n".join(lines), parse_mode="Markdown")
        return

    try:
        await update.message.delete()
    except Exception:
        pass

    if raw_arg.lower() in ("clear", "delete", "remove", "reset"):
        _keys, _enc, old_quota, old_models, pin = await _load_pin_state(context.bot, chat_id)
        if _enc is not None and pin is not None:
            await _save_pin_state(context.bot, chat_id, None, old_quota, old_models, existing_pin=pin)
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
    _old_keys, _old_enc, old_quota, old_models, old_pin = await _load_pin_state(context.bot, chat_id)
    pinned_ok = await _save_pin_state(context.bot, chat_id, enc_token, old_quota, old_models, existing_pin=old_pin)
    if not pinned_ok:
        await context.bot.send_message(
            chat_id=chat_id,
            text="⚠️ Could not pin the encrypted key message automatically — please pin it manually.",
        )

    masked = ", ".join(f"`{mask_api_key(k)}`" for k in keys)
    await context.bot.send_message(
        chat_id=chat_id,
        text=f"✅ Saved {len(keys)} Gemini key{'s' if len(keys) != 1 else ''} (encrypted in pin): {masked}\n"
        "Your message was deleted for security.",
        parse_mode="Markdown",
    )


def _provider_keyboard(chat_id: int) -> InlineKeyboardMarkup:
    cur_prov = STATE.get_provider(chat_id)
    sel_or = set(STATE.get_or_models(chat_id))
    rows: list[list[InlineKeyboardButton]] = []
    for pkey, plabel in SELECTABLE_PROVIDERS:
        rows.append([InlineKeyboardButton(f"{'✅ ' if cur_prov == pkey else ''}{plabel}", callback_data=f"prov:set:{pkey}")])
    rows.append([InlineKeyboardButton("── OpenRouter :free Vision Models ──", callback_data="prov:noop")])
    for mkey, mlabel in SELECTABLE_OPENROUTER_MODELS:
        prefix = "✅ " if (mkey in sel_or or (not sel_or)) else "⬜ "
        rows.append([InlineKeyboardButton(f"{prefix}{mlabel}", callback_data=f"prov:or:{mkey}")])
    rows.append([
        InlineKeyboardButton("🔄 Reset OR Defaults", callback_data="prov:orreset"),
        InlineKeyboardButton("✨ Gemini Models", callback_data="prov:togem"),
    ])
    return InlineKeyboardMarkup(rows)


async def cmd_model(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Switch AI provider between Auto (Gemini -> OpenRouter :free), Gemini, and OpenRouter :free."""
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    arg = " ".join(context.args).strip().lower() if context.args else ""
    if arg in ("gemini", "g"):
        STATE.user_provider[chat_id] = "gemini"
        await update.message.reply_text("✅ Provider set to *Gemini Only*.", parse_mode="Markdown")
        return
    if arg in ("openrouter", "or", "free"):
        STATE.user_provider[chat_id] = "openrouter"
        await update.message.reply_text(
            "✅ Provider set to *OpenRouter `:free` Only*.\n"
            "Make sure your key is set via `/orkey YOUR_KEY` (or `OPENROUTER_API_KEY` env).",
            parse_mode="Markdown",
        )
        return
    if arg in ("auto", "both", "hybrid"):
        STATE.user_provider[chat_id] = "auto"
        await update.message.reply_text("✅ Provider set to *Auto (Gemini → OpenRouter `:free` fallback)*.", parse_mode="Markdown")
        return
    cur = STATE.get_provider(chat_id)
    has_or = bool(STATE.get_or_keys(chat_id) or _env_openrouter_keys())
    await update.message.reply_text(
        f"🤖 *AI Provider & Free Model Switcher*\n"
        f"• Current provider: *{cur}*\n"
        f"• OpenRouter key: *{'✅ Set' if has_or else '❌ Not set (use /orkey YOUR_KEY)'}*\n"
        "• Strictly `:free` vision models only (non-free models are hard-blocked).\n\n"
        "Tap to switch provider or toggle OpenRouter `:free` models:",
        parse_mode="Markdown",
        reply_markup=_provider_keyboard(chat_id),
    )


async def handle_provider_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer()
    chat_id = query.message.chat_id if query.message else 0
    parts = query.data.split(":", 2)
    act = parts[1] if len(parts) > 1 else ""
    if act == "noop":
        return
    if act == "set" and len(parts) > 2:
        STATE.user_provider[chat_id] = parts[2]
        await query.edit_message_reply_markup(reply_markup=_provider_keyboard(chat_id))
        return
    if act == "or" and len(parts) > 2:
        mkey = parts[2]
        cur_list = STATE.get_or_models(chat_id)
        if not cur_list:
            cur_list = [k for k, _ in SELECTABLE_OPENROUTER_MODELS]
        if mkey in cur_list:
            if len(cur_list) > 1:
                cur_list.remove(mkey)
        else:
            cur_list.append(mkey)
        STATE.user_or_models[chat_id] = cur_list
        await query.edit_message_reply_markup(reply_markup=_provider_keyboard(chat_id))
        return
    if act == "orreset":
        STATE.user_or_models[chat_id] = []
        await query.edit_message_reply_markup(reply_markup=_provider_keyboard(chat_id))
        return
    if act == "togem":
        _uk, _enc, _q, sel_models, _pin = await _load_pin_state(context.bot, chat_id)
        await query.message.reply_text(
            "Select Gemini model priority:",
            reply_markup=_models_keyboard(sel_models),
        )
        return


async def cmd_orkey(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Set or clear OpenRouter API key (deletes the user's message immediately for security)."""
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    arg = " ".join(context.args).strip() if context.args else ""
    try:
        await update.message.delete()
    except Exception:
        pass
    if not arg:
        cur_k = STATE.get_or_keys(chat_id)
        has_env = bool(_env_openrouter_keys())
        status = f"Set ({len(cur_k)} key)" if cur_k else ("Owner env set" if has_env else "Not set")
        await context.bot.send_message(
            chat_id=chat_id,
            text=f"🔑 OpenRouter key: *{status}*\nUsage: `/orkey sk-or-...` or `/orkey clear`",
            parse_mode="Markdown",
        )
        return
    if arg.lower() in ("clear", "off", "delete", "remove"):
        STATE.user_or_keys.pop(chat_id, None)
        await context.bot.send_message(chat_id=chat_id, text="🗑 OpenRouter API key cleared.")
        return
    keys = parse_api_keys(arg)
    STATE.user_or_keys[chat_id] = keys
    await context.bot.send_message(
        chat_id=chat_id,
        text=f"✅ Saved {len(keys)} OpenRouter key(s) (`{mask_api_key(keys[0])}`). Message deleted for security!\nUse `/model` to switch to OpenRouter `:free` or Auto fallback.",
        parse_mode="Markdown",
    )


async def cmd_models(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    _keys, enc_tok, quota_state, cur_models, pin = await _load_pin_state(context.bot, chat_id)

    if context.args:
        raw = " ".join(context.args).strip()
        if raw.lower() in ("reset", "default", "auto", "clear"):
            await _save_pin_state(context.bot, chat_id, enc_tok, quota_state, [], existing_pin=pin)
            await update.message.reply_text("🔄 Model list reset to default priority chain (saved in pin).")
            return
        parsed = [m.strip() for m in raw.split(",") if m.strip()]
        if parsed:
            await _save_pin_state(context.bot, chat_id, enc_tok, quota_state, parsed, existing_pin=pin)
            await update.message.reply_text(
                f"✅ Saved {len(parsed)} model(s) in pinned state:\n" + "\n".join(f"• `{m}`" for m in parsed),
                parse_mode="Markdown",
            )
            return

    desc = ", ".join(f"`{m}`" for m in cur_models) if cur_models else "Default chain (tap to customize)"
    await update.message.reply_text(
        "🤖 *Select Gemini Models* (saved in pinned message across restarts)\n"
        f"Current: {desc}\n\n"
        "You can also pass any custom comma-separated list:\n"
        "`/models gemini-2.5-flash,gemini-2.5-flash-lite,gemini-2.5-pro`",
        parse_mode="Markdown",
        reply_markup=_models_keyboard(cur_models),
    )


async def handle_models_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    if not q:
        return
    await q.answer()
    chat_id = update.effective_chat.id
    choice = (q.data or "").split(":", 1)[1] if ":" in (q.data or "") else ""
    _keys, enc_tok, quota_state, cur_models, pin = await _load_pin_state(context.bot, chat_id)

    if choice == "__done__":
        desc = ", ".join(f"`{m}`" for m in cur_models) if cur_models else "Default chain"
        await q.edit_message_text(f"✅ Saved model priority: {desc}", parse_mode="Markdown")
        return
    if choice == "__reset__":
        cur_models = []
    else:
        if choice in cur_models:
            cur_models = [m for m in cur_models if m != choice]
        else:
            cur_models = list(cur_models) + [choice]

    await _save_pin_state(context.bot, chat_id, enc_tok, quota_state, cur_models, existing_pin=pin)
    desc = ", ".join(f"`{m}`" for m in cur_models) if cur_models else "Default chain"
    await q.edit_message_text(
        "🤖 *Select Gemini Models* (saved in pinned message across restarts)\n"
        f"Current: {desc}",
        parse_mode="Markdown",
        reply_markup=_models_keyboard(cur_models),
    )


async def cmd_quota(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    uid = update.effective_user.id if update.effective_user else None
    user_keys, enc_tok, quota_state, sel_models, pin = await _load_pin_state(context.bot, chat_id)
    target_chat = _resolve_quota_chat_id(chat_id, uid, bool(user_keys))
    if target_chat != chat_id:
        _uk2, enc_tok, quota_state, sel_models, pin = await _load_pin_state(context.bot, target_chat)

    arg = " ".join(context.args).strip().lower() if context.args else ""
    if arg in ("reset", "clear"):
        fresh = normalize_quota_state(None)
        await _save_pin_state(context.bot, target_chat, enc_tok, fresh, sel_models, existing_pin=pin)
        await update.message.reply_text("🔄 Reset today's Gemini quota counters & exhausted model flags.")
        return

    norm = normalize_quota_state(quota_state)
    total = sum(norm["c"].values())
    lines = [f"📊 *Gemini Daily Quota ({norm['d']} PT)*", f"• Total requests today: *{total}*"]
    if norm["c"]:
        lines.append("• Calls by key/model:")
        for k, v in sorted(norm["c"].items()):
            fp, mod = k.split(":", 1) if ":" in k else ("?", k)
            ex_mark = " ⛔ exhausted" if k in norm["x"] else ""
            lines.append(f"  - `{fp}` · `{mod}`: *{v}*{ex_mark}")
    elif norm["x"]:
        lines.append("• Exhausted today:")
        for k in norm["x"]:
            lines.append(f"  - `{k}` ⛔")
    else:
        lines.append("• No calls recorded today yet.")
    lines.append("\nUse `/quota reset` to clear today's counters & retry exhausted models.")
    await update.message.reply_text("\n".join(lines), parse_mode="Markdown")


async def cmd_mnet(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    arg = " ".join(context.args).strip() if context.args else ""
    if arg.lower() in ("off", "stop", "exit"):
        STATE.user_mnet_mode[chat_id] = False
        await update.message.reply_text("✅ Switched back to *Full AI + MinerU* mode.", parse_mode="Markdown")
        return
    if arg:
        STATE.user_pending_name[chat_id] = arg
        STATE.user_mnet_mode[chat_id] = True
        await update.message.reply_text(
            f"📦 *MinerU-only mode ON* — next PDF will be exported as *{arg}*.\n"
            "You'll receive `*_mineru.json` (with the full AI prompt already inside!), `.md`, and images `.zip`.\n"
            "Upload just 2 files to Gemini chat: your PDF + `*_mineru.json`.\n"
            "Use `/mnet off` to switch back.",
            parse_mode="Markdown",
        )
        return
    new_val = not STATE.is_mnet_mode(chat_id)
    STATE.user_mnet_mode[chat_id] = new_val
    if new_val:
        await update.message.reply_text(
            "📦 *MinerU-only mode ON*\n"
            "Send your PDF → you'll get `*_mineru.json` (with the full AI prompt already inside!), `.md`, and images `.zip`.\n"
            "Upload just 2 files to Gemini chat: your PDF + `*_mineru.json`, then send the final `.json` back here with `/build`!\n"
            "Send `/mnet` again or `/mnet off` to return to full AI mode.",
            parse_mode="Markdown",
        )
    else:
        await update.message.reply_text("✅ Switched back to *Full AI + MinerU* mode.", parse_mode="Markdown")


def _v3_session_keyboard(sess: dict[str, Any]) -> InlineKeyboardMarkup:
    cur_c = int(sess.get("current_chunk") or 1)
    tot_c = int(sess.get("total_chunks") or 1)
    rows: list[list[InlineKeyboardButton]] = []
    if cur_c < tot_c:
        rows.append([InlineKeyboardButton(f"✅ Done Chunk {cur_c} → Next", callback_data="v3:next")])
    rows.append([
        InlineKeyboardButton("🚀 Build Now", callback_data="v3:build"),
        InlineKeyboardButton("🗑 Cancel v3", callback_data="v3:cancel"),
    ])
    return InlineKeyboardMarkup(rows)


async def cmd_v4(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    arg = " ".join(context.args).strip() if context.args else ""
    if arg.lower() in ("off", "stop", "0", "ai"):
        STATE.user_v4_mode[chat_id] = False
        await update.message.reply_text("✅ v4 Hybrid mode *OFF*.", parse_mode="Markdown")
        return
    if arg:
        STATE.user_pending_name[chat_id] = arg
        STATE.user_v4_mode[chat_id] = True
        STATE.user_v3_mode[chat_id] = False
        STATE.user_mnet_mode[chat_id] = False
        STATE.user_allen_mode[chat_id] = None
        await update.message.reply_text(
            f"🧬 *v4 Hybrid mode ON* — next PDF as *{arg}*.\n"
            "Uses `parser.py` + `detector.py` for clean Q#/options/topics/AK + MinerU for formulas, HTML tables & images (0 Gemini calls).\n"
            "Use `/v4 off` to switch back.",
            parse_mode="Markdown",
        )
        return
    new_val = not STATE.is_v4_mode(chat_id)
    STATE.user_v4_mode[chat_id] = new_val
    if new_val:
        STATE.user_v3_mode[chat_id] = False
        STATE.user_mnet_mode[chat_id] = False
        STATE.user_allen_mode[chat_id] = None
        await update.message.reply_text(
            "🧬 *v4 Hybrid mode ON* (0 Gemini API calls)\n"
            "Send your PDF → PyMuPDF parses clean 2-col Q#/options/topics/AK, then merges MinerU LaTeX formulas, HTML tables & images by exact bbox!\n"
            "Also sends `*_v4_check.json` if you want to spot-check in Gemini chat.\n"
            "Use `/v4 off` to turn off.",
            parse_mode="Markdown",
        )
    else:
        await update.message.reply_text("✅ v4 Hybrid mode *OFF*.", parse_mode="Markdown")


async def cmd_v3(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    arg = " ".join(context.args).strip() if context.args else ""
    if arg.lower() in ("off", "stop", "0", "ai"):
        STATE.user_v3_mode[chat_id] = False
        await update.message.reply_text("✅ v3 (Gemini Check) mode *OFF*.", parse_mode="Markdown")
        return
    if arg:
        STATE.user_pending_name[chat_id] = arg
        STATE.user_v3_mode[chat_id] = True
        STATE.user_mnet_mode[chat_id] = False
        await update.message.reply_text(
            f"🔍 *v3 (Gemini Check) mode ON* — next PDF as *{arg}*.\n"
            "Bot runs MinerU → builds draft JSON (0 AI calls) → gives you 6-page PDF+JSON pairs.\n"
            "Paste Gemini's 3k-char patch boxes back one by one, then tap *🚀 Build Now*!\n"
            "Use `/v3 off` to switch back.",
            parse_mode="Markdown",
        )
        return
    new_val = not STATE.is_v3_mode(chat_id)
    STATE.user_v3_mode[chat_id] = new_val
    if new_val:
        STATE.user_mnet_mode[chat_id] = False
        await update.message.reply_text(
            "🔍 *v3 (Gemini Check) mode ON*\n"
            "1. Send your PDF → bot runs MinerU & creates draft Quizzy JSON (0 AI calls).\n"
            "2. Upload draft PDF + JSON to Gemini chat.\n"
            "3. Paste Gemini's 3k-char patch boxes back here one by one.\n"
            "4. Tap *✅ Done Chunk X* between chunks, and *🚀 Build Now* when finished!\n"
            "Use `/v3 off` to turn off.",
            parse_mode="Markdown",
        )
    else:
        await update.message.reply_text("✅ v3 (Gemini Check) mode *OFF*.", parse_mode="Markdown")


async def handle_v3_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Collect mobile copy-pasted JSON patch boxes (<= 3k chars each) during an active v3 or /allen fixer session."""
    if not _is_authorized(update) or not update.message or not update.message.text:
        return
    chat_id = update.effective_chat.id
    sess = STATE.v3_sessions.get(chat_id)
    allen_sess = None if sess else STATE.allen_sessions.get(chat_id)
    if not sess and not allen_sess:
        return
    txt = update.message.text.strip()
    if not ("{" in txt and ("patches" in txt or "op" in txt)):
        return

    from ai_v2.v3_draft import parse_patch_box

    if allen_sess is not None:
        try:
            box = parse_patch_box(txt)
        except Exception as exc:
            await update.message.reply_text(
                f"⚠️ Couldn't parse that patch box:\n`{str(exc)[:250]}`",
                parse_mode="Markdown",
            )
            return
        new_patches = box.get("patches") or []
        allen_sess["patches"].extend(new_patches)
        kb = InlineKeyboardMarkup([
            [InlineKeyboardButton("🔄 Rebuild HTML", callback_data="allen:rebuild")],
            [InlineKeyboardButton("🔧 Fix More Qs", callback_data="allen:grid:0")],
        ])
        await update.message.reply_text(
            f"✅ Added *{len(new_patches)}* fix patch(es) (*{len(allen_sess['patches'])}* total queued).\n"
            "Paste the next box or tap *🔄 Rebuild HTML*!",
            parse_mode="Markdown",
            reply_markup=kb,
        )
        return

    try:
        box = parse_patch_box(txt)
    except Exception as exc:
        await update.message.reply_text(
            f"⚠️ Couldn't parse that box as patch JSON:\n`{str(exc)[:250]}`\nPlease re-copy the full code block and send again.",
            parse_mode="Markdown",
            reply_markup=_v3_session_keyboard(sess),
        )
        return

    new_patches = box.get("patches") or []
    cur_c = int(sess.get("current_chunk") or 1)
    tot_c = int(sess.get("total_chunks") or 1)
    sess["patches"].extend(new_patches)
    bc = sess.setdefault("boxes_by_chunk", {})
    bc[cur_c] = bc.get(cur_c, 0) + 1
    pc = sess.setdefault("patches_by_chunk", {})
    pc[cur_c] = pc.get(cur_c, 0) + len(new_patches)

    await update.message.reply_text(
        f"✅ Chunk {cur_c}/{tot_c} · Box {bc[cur_c]} saved "
        f"(*{len(new_patches)}* patch(es) · *{pc[cur_c]}* in Chunk {cur_c} · *{len(sess['patches'])}* total)\n"
        "Paste the next box, or use the buttons below:",
        parse_mode="Markdown",
        reply_markup=_v3_session_keyboard(sess),
    )


async def handle_v3_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer()
    chat_id = query.message.chat_id if query.message else 0
    sess = STATE.v3_sessions.get(chat_id)
    if not sess:
        await query.edit_message_text("ℹ️ No active v3 session.")
        return

    action = query.data.split(":", 1)[1]
    if action == "cancel":
        STATE.v3_sessions.pop(chat_id, None)
        sdir = sess.get("session_dir")
        if sdir:
            shutil.rmtree(Path(sdir), ignore_errors=True)
        await query.edit_message_text("🗑 v3 session cancelled.")
        return

    if action == "next":
        cur_c = int(sess.get("current_chunk") or 1)
        tot_c = int(sess.get("total_chunks") or 1)
        if cur_c < tot_c:
            sess["current_chunk"] = cur_c + 1
        nxt = sess["current_chunk"]
        await query.edit_message_text(
            f"✅ Chunk {cur_c} locked (*{sess.get('patches_by_chunk', {}).get(cur_c, 0)}* patches).\n"
            f"Sending Chunk *{nxt}/{tot_c}* right below — no scrolling needed!",
            parse_mode="Markdown",
        )
        # Send the NEXT chunk pair right at the bottom of the chat!
        c_items = sess.get("chunk_items") or []
        c_rec = next((c for c in c_items if int(c.get("index") or 0) == nxt), None)
        if c_rec:
            pdf_p = Path(c_rec["pdf_path"])
            json_p = Path(c_rec["json_path"])
            lbl = c_rec.get("pages_label", "?")
            if pdf_p.is_file():
                await _send_doc(context.bot, chat_id, pdf_p, f"📤 Chunk {nxt}/{tot_c} (pages {lbl}) — PDF")
            if json_p.is_file():
                await _send_doc(
                    context.bot,
                    chat_id,
                    json_p,
                    f"📤 Chunk {nxt}/{tot_c} (pages {lbl}) — Draft JSON ({c_rec.get('q_count', '?')} Qs)",
                )
        await context.bot.send_message(
            chat_id=chat_id,
            text=f"Upload Chunk *{nxt}/{tot_c}* PDF + JSON to AI chat, then paste its 3k-char boxes here!",
            parse_mode="Markdown",
            reply_markup=_v3_session_keyboard(sess),
        )
        return

    if action == "build":
        from ai_v2.pipeline import apply_v3_patches_pipeline

        await query.edit_message_text(
            f"⏳ Applying *{len(sess['patches'])}* patch(es) and building final HTML + ZIP...",
            parse_mode="Markdown",
        )
        sdir = Path(sess["session_dir"])
        build_dir = sdir / "build_out"
        try:
            res = await asyncio.to_thread(
                apply_v3_patches_pipeline,
                Path(sess["draft_path"]),
                list(sess["patches"]),
                build_dir,
                sess.get("chapter"),
                sess.get("output_mode") or "quizzy",
                Path(sess["bundle_path"]) if sess.get("bundle_path") else None,
            )
            await _send_doc(context.bot, chat_id, Path(res["zip_path"]), f"📦 {res['chapter']} — v3 ZIP bundle")
            await _send_doc(context.bot, chat_id, Path(res["html_path"]), f"🌐 {res['chapter']} — v3 Standalone HTML")
            if res.get("compact_summary_html"):
                await context.bot.send_message(chat_id=chat_id, text=res["compact_summary_html"], parse_mode="HTML")
            audit = res.get("audit") or {}
            skipped = audit.get("skipped") or []
            if skipped:
                warn_lines = "\n".join(f"• {s}" for s in skipped[:25])
                await context.bot.send_message(
                    chat_id=chat_id,
                    text=f"⚠️ {len(skipped)} patch(es) skipped (please spot-check):\n{warn_lines}",
                )
        except Exception as exc:
            await context.bot.send_message(chat_id=chat_id, text=f"❌ v3 build failed: {str(exc)[:800]}")
        finally:
            STATE.v3_sessions.pop(chat_id, None)
            shutil.rmtree(sdir, ignore_errors=True)


def _allen_mode_keyboard(cur: str | None, dpi: int = 200) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(f"{'✅ ' if cur == 'old_allen' else ''}Old Allen", callback_data="allen:mode:old_allen"),
            InlineKeyboardButton(f"{'✅ ' if cur == 'new_allen' else ''}New Allen", callback_data="allen:mode:new_allen"),
        ],
        [
            InlineKeyboardButton(f"{'✅ ' if dpi == d else ''}{d} DPI", callback_data=f"allen:dpi:{d}")
            for d in (150, 180, 200, 250)
        ],
        [InlineKeyboardButton(f"{'✅ ' if not cur else ''}Off", callback_data="allen:mode:off")],
    ])


async def cmd_allen(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    arg = " ".join(context.args).strip().lower() if context.args else ""
    if arg.startswith("dpi"):
        m_dpi = re.search(r"(\d{3})", arg)
        if m_dpi:
            val = max(100, min(300, int(m_dpi.group(1))))
            STATE.user_allen_dpi[chat_id] = val
            await update.message.reply_text(f"✅ `/allen` crop DPI set to *{val}*.", parse_mode="Markdown")
        else:
            await update.message.reply_text(f"Current DPI: *{STATE.get_allen_dpi(chat_id)}*. Use `/allen dpi 180` (100–300).", parse_mode="Markdown")
        return
    if arg in ("off", "stop", "0"):
        STATE.user_allen_mode[chat_id] = None
        await update.message.reply_text("✅ `/allen` mode *OFF*.", parse_mode="Markdown")
        return
    if "old" in arg:
        STATE.user_allen_mode[chat_id] = "old_allen"
        STATE.user_v3_mode[chat_id] = False
        STATE.user_mnet_mode[chat_id] = False
        await update.message.reply_text(
            f"✂️ */allen ON (Old Allen · {STATE.get_allen_dpi(chat_id)} DPI)* — Zero Gemini calls.\nSend your Allen PDF!",
            parse_mode="Markdown",
        )
        return
    if "new" in arg:
        STATE.user_allen_mode[chat_id] = "new_allen"
        STATE.user_v3_mode[chat_id] = False
        STATE.user_mnet_mode[chat_id] = False
        await update.message.reply_text(
            f"✂️ */allen ON (New Allen · {STATE.get_allen_dpi(chat_id)} DPI)* — Zero Gemini calls.\nSend your Allen PDF!",
            parse_mode="Markdown",
        )
        return
    cur = STATE.get_allen_mode(chat_id)
    dpi = STATE.get_allen_dpi(chat_id)
    await update.message.reply_text(
        "✂️ */allen Mode — Zero-Gemini (1 Q/page · Max 100 Qs/PDF)*\n"
        "Crops every question onto its own page → MinerU single-batch → double AK check with red highlight box → multi-select 1-PDF Fixer.\n\n"
        f"Current: *{cur or 'Off'}* · DPI: *{dpi}*\n"
        "Tip: Use `150–180` for 300+ Q PDFs, `200–250` for smaller PDFs.",
        parse_mode="Markdown",
        reply_markup=_allen_mode_keyboard(cur, dpi),
    )


def _allen_fixer_keyboard(sess: dict[str, Any], page: int = 0) -> InlineKeyboardMarkup:
    all_qs: list[int] = list(sess.get("all_qnums") or [])
    flagged: list[int] = list(sess.get("flagged_qs") or [])
    selected: set[int] = set(sess.get("selected_qs") or [])
    rows: list[list[InlineKeyboardButton]] = []

    # Show flagged questions FIRST on top row(s)
    if flagged:
        f_btns: list[InlineKeyboardButton] = []
        for qn in flagged[:15]:
            lbl = f"{'✅' if qn in selected else '⚠️'} Q{qn}"
            f_btns.append(InlineKeyboardButton(lbl, callback_data=f"allen:tog:{qn}:{page}"))
        for i in range(0, len(f_btns), 5):
            rows.append(f_btns[i : i + 5])

    page_size = 25
    total_pages = max(1, (len(all_qs) + page_size - 1) // page_size)
    page = max(0, min(page, total_pages - 1))
    slice_qs = all_qs[page * page_size : (page + 1) * page_size]
    q_btns = [
        InlineKeyboardButton(
            f"{'✅ ' if qn in selected else ''}Q{qn}",
            callback_data=f"allen:tog:{qn}:{page}",
        )
        for qn in slice_qs
    ]
    for i in range(0, len(q_btns), 5):
        rows.append(q_btns[i : i + 5])

    if total_pages > 1:
        nav: list[InlineKeyboardButton] = []
        if page > 0:
            nav.append(InlineKeyboardButton("◀️ Prev", callback_data=f"allen:grid:{page - 1}"))
        nav.append(InlineKeyboardButton(f"{page + 1}/{total_pages}", callback_data=f"allen:grid:{page}"))
        if page + 1 < total_pages:
            nav.append(InlineKeyboardButton("Next ▶️", callback_data=f"allen:grid:{page + 1}"))
        rows.append(nav)

    sel_cnt = len(selected)
    rows.append([
        InlineKeyboardButton(f"🤖 Auto-Fix ({sel_cnt}) API", callback_data="allen:fixapi"),
        InlineKeyboardButton(f"📋 Manual ({sel_cnt}) 1 PDF", callback_data="allen:fixman"),
    ])
    rows.append([
        InlineKeyboardButton("🔄 Rebuild HTML", callback_data="allen:rebuild"),
        InlineKeyboardButton("🗑 Clear Sel", callback_data=f"allen:clr:{page}"),
    ])
    return InlineKeyboardMarkup(rows)


def _ak_lbl(val: int | None) -> str:
    return ["(a)", "(b)", "(c)", "(d)"][val] if val in (0, 1, 2, 3) else "missing"


async def _send_next_ak_mismatch(bot: Any, chat_id: int, sess: dict[str, Any]) -> None:
    mismatches: list[dict[str, Any]] = sess.get("ak_mismatches") or []
    idx = int(sess.get("ak_idx") or 0)
    if idx >= len(mismatches):
        kb = InlineKeyboardMarkup([
            [InlineKeyboardButton("🔧 Fix Any Question", callback_data="allen:grid:0")],
            [InlineKeyboardButton("🔄 Rebuild HTML", callback_data="allen:rebuild")],
        ])
        await bot.send_message(
            chat_id=chat_id,
            text="✅ All Answer Key mismatches reviewed!\nTap *🔄 Rebuild HTML* to apply fixes, or open *🔧 Fix Any Question*.",
            parse_mode="Markdown",
            reply_markup=kb,
        )
        return

    item = mismatches[idx]
    qn = int(item["q"])
    c_txt = _ak_lbl(item.get("cropper_ak"))
    m_txt = _ak_lbl(item.get("mineru_ak"))
    caption = (
        f"⚠️ AK Mismatch — Q{qn} ({idx + 1}/{len(mismatches)})\n"
        f"• Cropper: {c_txt}   • MinerU: {m_txt}\n"
        "Tap the correct option:"
    )
    kb = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("(a)", callback_data=f"allen:ak:{qn}:0"),
            InlineKeyboardButton("(b)", callback_data=f"allen:ak:{qn}:1"),
            InlineKeyboardButton("(c)", callback_data=f"allen:ak:{qn}:2"),
            InlineKeyboardButton("(d)", callback_data=f"allen:ak:{qn}:3"),
        ],
        [InlineKeyboardButton("Skip", callback_data=f"allen:ak:{qn}:-1")],
    ])
    from ai_v2.allen_mode import render_ak_highlight_image

    hl_path = Path(sess["session_dir"]) / f"ak_hl_q{qn}.png"
    rendered = await asyncio.to_thread(
        render_ak_highlight_image,
        Path(sess["orig_pdf_path"]) if sess.get("orig_pdf_path") else None,
        list(sess.get("ak_images") or []),
        qn,
        hl_path,
    )
    if rendered and rendered.is_file():
        with rendered.open("rb") as f:
            await bot.send_photo(chat_id=chat_id, photo=f, caption=caption, reply_markup=kb)
    else:
        await bot.send_message(chat_id=chat_id, text=caption, reply_markup=kb)


async def handle_allen_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data:
        return
    await query.answer()
    chat_id = query.message.chat_id if query.message else 0
    parts = query.data.split(":")
    sub = parts[1] if len(parts) > 1 else ""

    if sub == "mode":
        choice = parts[2] if len(parts) > 2 else "off"
        if choice == "off":
            STATE.user_allen_mode[chat_id] = None
            await query.edit_message_text("✅ `/allen` mode *OFF*.", parse_mode="Markdown")
        else:
            STATE.user_allen_mode[chat_id] = choice
            STATE.user_v3_mode[chat_id] = False
            STATE.user_mnet_mode[chat_id] = False
            label = "Old Allen" if choice == "old_allen" else "New Allen"
            await query.edit_message_text(
                f"✂️ */allen ON ({label} · {STATE.get_allen_dpi(chat_id)} DPI)* — Zero Gemini calls.\nSend your Allen PDF!",
                parse_mode="Markdown",
            )
        return

    if sub == "dpi":
        val = max(100, min(300, int(parts[2])))
        STATE.user_allen_dpi[chat_id] = val
        cur = STATE.get_allen_mode(chat_id)
        await query.edit_message_text(
            "✂️ */allen Mode — Zero-Gemini (1 Q/page · Max 100 Qs/PDF)*\n"
            f"Current: *{cur or 'Off'}* · DPI: *{val}*\n"
            "Tip: Use `150–180` for 300+ Q PDFs, `200–250` for smaller PDFs.",
            parse_mode="Markdown",
            reply_markup=_allen_mode_keyboard(cur, val),
        )
        return

    sess = STATE.allen_sessions.get(chat_id)
    if not sess:
        await query.edit_message_text("ℹ️ No active `/allen` session.", parse_mode="Markdown")
        return

    if sub == "ak":
        qn = int(parts[2])
        ans = int(parts[3])
        if ans in (0, 1, 2, 3):
            sess["patches"].append({"q": qn, "op": "set_correct", "value": ans})
        sess["ak_idx"] = int(sess.get("ak_idx") or 0) + 1
        try:
            await query.edit_message_reply_markup(reply_markup=None)
        except Exception:
            pass
        await _send_next_ak_mismatch(context.bot, chat_id, sess)
        return

    if sub == "grid":
        page = int(parts[2]) if len(parts) > 2 else 0
        sel_cnt = len(sess.get("selected_qs") or [])
        await query.message.reply_text(
            f"🔧 *Fix Questions* — tap Q#s to select (*{sel_cnt}* selected).\n"
            "⚠️ Flagged questions are shown first on top.",
            parse_mode="Markdown",
            reply_markup=_allen_fixer_keyboard(sess, page=page),
        )
        return

    if sub == "tog":
        qn = int(parts[2])
        page = int(parts[3]) if len(parts) > 3 else 0
        sel = set(sess.get("selected_qs") or [])
        if qn in sel:
            sel.remove(qn)
        else:
            sel.add(qn)
        sess["selected_qs"] = sorted(sel)
        await query.edit_message_reply_markup(reply_markup=_allen_fixer_keyboard(sess, page=page))
        return

    if sub == "clr":
        page = int(parts[2]) if len(parts) > 2 else 0
        sess["selected_qs"] = []
        await query.edit_message_reply_markup(reply_markup=_allen_fixer_keyboard(sess, page=page))
        return

    if sub in ("fixman", "fixapi"):
        selected = sorted(set(int(x) for x in (sess.get("selected_qs") or [])))
        if not selected:
            await context.bot.send_message(chat_id=chat_id, text="⚠️ Tap at least 1 question number first!")
            return
        from ai_v2.allen_mode import build_allen_fixer_prompt, build_fixer_pdf

        sdir = Path(sess["session_dir"])
        draft_data = json.loads(Path(sess["draft_path"]).read_text(encoding="utf-8"))
        draft_qs = list(draft_data.get("qs") or [])
        crops_map_raw = json.loads(Path(sess["crops_map_path"]).read_text(encoding="utf-8"))
        crops_map = {int(k): v for k, v in crops_map_raw.items() if str(k).isdigit()}
        fixer_pdf = sdir / f"fixer_{uuid.uuid4().hex[:6]}.pdf"
        await asyncio.to_thread(build_fixer_pdf, crops_map, selected, fixer_pdf)
        prompt_txt = build_allen_fixer_prompt(selected, draft_qs, sess.get("chapter") or "Chapter")

        if sub == "fixapi":
            uid = update.effective_user.id if update.effective_user else None
            user_keys, _enc, _q, sel_models, _pin = await _load_pin_state(context.bot, chat_id)
            allow_env = _is_owner(uid)
            or_keys = STATE.get_or_keys(chat_id) or (_env_openrouter_keys() if allow_env else [])
            prov = STATE.get_provider(chat_id)
            has_gem = bool(user_keys or (allow_env and _env_gemini_keys()))
            has_or = bool(or_keys)
            if (prov == "openrouter" and has_or) or (prov == "gemini" and has_gem) or (prov == "auto" and (has_gem or has_or)):
                try:
                    from ai_v2.router import create_router

                    router = create_router(
                        provider=prov,
                        api_keys=user_keys or None,
                        openrouter_api_keys=or_keys or None,
                        allow_env_keys=allow_env,
                        selected_models=sel_models or None,
                        selected_openrouter_models=STATE.get_or_models(chat_id) or None,
                    )
                    sel_img_paths = [
                        Path(crops_map[qn]) for qn in selected if qn in crops_map and Path(crops_map[qn]).is_file()
                    ]
                    raw_resp = await asyncio.to_thread(
                        router.generate_json,
                        prompt_txt,
                        sel_img_paths,
                        "fast",
                        "allen_fixer",
                    )
                    new_patches = raw_resp.get("patches") or [] if isinstance(raw_resp, dict) else []
                    sess["patches"].extend(new_patches)
                    sess["selected_qs"] = []
                    kb = InlineKeyboardMarkup([
                        [InlineKeyboardButton("🔄 Rebuild HTML", callback_data="allen:rebuild")],
                        [InlineKeyboardButton("🔧 Fix More Qs", callback_data="allen:grid:0")],
                    ])
                    await context.bot.send_message(
                        chat_id=chat_id,
                        text=f"🤖 Auto-Fix succeeded ({prov})! Applied *{len(new_patches)}* patch(es) for Q{selected}.",
                        parse_mode="Markdown",
                        reply_markup=kb,
                    )
                    return
                except Exception as exc:
                    await context.bot.send_message(
                        chat_id=chat_id,
                        text=f"⚠️ API failed to resolve (`{str(exc)[:220]}`). Fix manually using the PDF + prompt below:",
                        parse_mode="Markdown",
                    )
            else:
                await context.bot.send_message(
                    chat_id=chat_id,
                    text="⚠️ No matching API key set (`/apikey` or `/orkey`) — sending PDF + prompt for manual fix:",
                    parse_mode="Markdown",
                )

        # Manual path (also used on API failure fallback!)
        await _send_doc(
            context.bot,
            chat_id,
            fixer_pdf,
            f"📤 Fixer PDF ({len(selected)} Qs: {', '.join(f'Q{q}' for q in selected[:12])}) — upload to Gemini!",
        )
        # Send prompt (split safely if > 3800 chars)
        for i in range(0, len(prompt_txt), 3800):
            await context.bot.send_message(chat_id=chat_id, text=prompt_txt[i : i + 3800])
        sess["selected_qs"] = []
        await context.bot.send_message(
            chat_id=chat_id,
            text="Paste Gemini's 3k-char patch JSON box(es) back here, then tap *🔄 Rebuild HTML*!",
            parse_mode="Markdown",
            reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔄 Rebuild HTML", callback_data="allen:rebuild")]]),
        )
        return

    if sub == "rebuild":
        from ai_v2.pipeline import apply_v3_patches_pipeline

        await context.bot.send_message(
            chat_id=chat_id,
            text=f"⏳ Rebuilding HTML with *{len(sess['patches'])}* queued fix(es)...",
            parse_mode="Markdown",
        )
        sdir = Path(sess["session_dir"])
        build_dir = sdir / f"rebuild_{uuid.uuid4().hex[:5]}"
        try:
            res = await asyncio.to_thread(
                apply_v3_patches_pipeline,
                Path(sess["draft_path"]),
                list(sess["patches"]),
                build_dir,
                sess.get("chapter"),
                sess.get("output_mode") or "quizzy",
                Path(sess["bundle_path"]) if sess.get("bundle_path") else None,
            )
            await _send_doc(context.bot, chat_id, Path(res["zip_path"]), f"📦 {res['chapter']} — Updated ZIP")
            await _send_doc(context.bot, chat_id, Path(res["html_path"]), f"🌐 {res['chapter']} — Updated HTML")
            if res.get("compact_summary_html"):
                await context.bot.send_message(chat_id=chat_id, text=res["compact_summary_html"], parse_mode="HTML")
            audit = res.get("audit") or {}
            skipped = audit.get("skipped") or []
            if skipped:
                warn_lines = "\n".join(f"• {s}" for s in skipped[:25])
                await context.bot.send_message(chat_id=chat_id, text=f"⚠️ {len(skipped)} patch(es) skipped:\n{warn_lines}")
            await context.bot.send_message(
                chat_id=chat_id,
                text="Want to fix any other question?",
                reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔧 Fix More Qs", callback_data="allen:grid:0")]]),
            )
        except Exception as exc:
            await context.bot.send_message(chat_id=chat_id, text=f"❌ Rebuild failed: {str(exc)[:800]}")
        return


def _format_bundle_text(chat_id: int) -> str:
    b = STATE.test_bundles.get(chat_id) or {}
    tname = b.get("name") or STATE.user_pending_name.get(chat_id) or "(auto from Question Paper)"
    qp = f"✅ `{b['qp']['file_name']}`" if b.get("qp") else "⏳ waiting (required)"
    ak = f"✅ `{b['ak']['file_name']}`" if b.get("ak") else "⏳ optional"
    sol = f"✅ `{b['sol']['file_name']}`" if b.get("sol") else "⏳ optional"
    return (
        "🧪 *Multi-PDF Custom Test Bundle*\n"
        f"Name: *{tname}*\n"
        f"• 📝 Question Paper: {qp}\n"
        f"• 🔑 Answer Key: {ak}\n"
        f"• 💡 Solutions: {sol}\n\n"
        "Upload your PDFs (2 or 3 PDFs in any order). I'll ask you to confirm each PDF's role.\n"
        "_Tip: Solutions PDF works even with NO Answer Key — supports p.1 table & inline `1] a` format!_"
    )


def _bundle_keyboard(chat_id: int) -> InlineKeyboardMarkup:
    b = STATE.test_bundles.get(chat_id) or {}
    rows: list[list[InlineKeyboardButton]] = []
    if b.get("qp"):
        rows.append([InlineKeyboardButton("▶️ Start Building Test", callback_data="tmulti:start")])
    rows.append([
        InlineKeyboardButton("🔄 Reset Bundle", callback_data="tmulti:reset"),
        InlineKeyboardButton("❌ Exit Multi-PDF", callback_data="tmulti:exit"),
    ])
    return InlineKeyboardMarkup(rows)


async def cmd_test(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    arg = " ".join(context.args).strip() if context.args else ""
    if arg.lower() in ("off", "normal", "chapter", "quizzy"):
        STATE.user_output_mode[chat_id] = "quizzy"
        STATE.test_multi_mode[chat_id] = False
        STATE.test_bundles.pop(chat_id, None)
        STATE.user_pending_name.pop(chat_id, None)
        await update.message.reply_text("✅ Output mode set back to *Quizzy Chapter*.", parse_mode="Markdown")
        return
    if arg:
        STATE.user_pending_name[chat_id] = arg
    STATE.user_output_mode[chat_id] = "test"
    cur_name = STATE.user_pending_name.get(chat_id) or "(auto from PDF name)"
    kb = InlineKeyboardMarkup(
        [
            [InlineKeyboardButton("📄 1 PDF (All-in-one)", callback_data="tmode:single")],
            [InlineKeyboardButton("📚 Multiple PDFs (QP + AK / Sol)", callback_data="tmode:multi")],
            [InlineKeyboardButton("❌ Turn Off /test", callback_data="tmode:off")],
        ]
    )
    await update.message.reply_text(
        f"🧪 *Custom Test Mode*\nName: *{cur_name}*\n\n"
        "How are your test files split?",
        parse_mode="Markdown",
        reply_markup=kb,
    )


async def handle_test_mode_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    if not q:
        return
    await q.answer()
    chat_id = update.effective_chat.id
    choice = (q.data or "").split(":", 1)[1] if ":" in (q.data or "") else ""
    if choice == "off":
        STATE.user_output_mode[chat_id] = "quizzy"
        STATE.test_multi_mode[chat_id] = False
        STATE.test_bundles.pop(chat_id, None)
        await q.edit_message_text("✅ Output mode set back to *Quizzy Chapter*.", parse_mode="Markdown")
        return
    if choice == "single":
        STATE.user_output_mode[chat_id] = "test"
        STATE.test_multi_mode[chat_id] = False
        STATE.test_bundles.pop(chat_id, None)
        nm = STATE.user_pending_name.get(chat_id)
        await q.edit_message_text(
            "🧪 *Custom Test Mode (1 PDF)* ON"
            + (f" — Name: *{nm}*" if nm else "")
            + "\nSend your PDF (or final `.json`) and I'll build the Custom Test HTML!",
            parse_mode="Markdown",
        )
        return
    if choice == "multi":
        STATE.user_output_mode[chat_id] = "test"
        STATE.test_multi_mode[chat_id] = True
        STATE.test_bundles[chat_id] = {
            "name": STATE.user_pending_name.get(chat_id),
            "qp": None,
            "ak": None,
            "sol": None,
        }
        await q.edit_message_text(
            _format_bundle_text(chat_id),
            parse_mode="Markdown",
            reply_markup=_bundle_keyboard(chat_id),
        )


async def handle_test_role_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    if not q:
        return
    await q.answer()
    chat_id = update.effective_chat.id
    parts = (q.data or "").split(":", 2)
    if len(parts) != 3:
        return
    _, role, token = parts
    rec = STATE.pending_role_pdfs.pop(token, None)
    if not rec:
        await q.edit_message_text("This PDF confirmation expired.")
        return
    if role == "skip":
        await q.edit_message_text(f"🗑 Skipped `{rec['file_name']}`.", parse_mode="Markdown")
        return
    if role not in ("qp", "ak", "sol"):
        return
    bundle = STATE.test_bundles.setdefault(
        chat_id,
        {"name": STATE.user_pending_name.get(chat_id), "qp": None, "ak": None, "sol": None},
    )
    bundle[role] = {"file_id": rec["file_id"], "file_name": rec["file_name"]}
    role_lbl = {"qp": "📝 Question Paper", "ak": "🔑 Answer Key", "sol": "💡 Solutions"}[role]
    await q.edit_message_text(
        f"✅ Confirmed *{role_lbl}*: `{rec['file_name']}`\n\n" + _format_bundle_text(chat_id),
        parse_mode="Markdown",
        reply_markup=_bundle_keyboard(chat_id),
    )


async def handle_test_multi_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    if not q:
        return
    await q.answer()
    chat_id = update.effective_chat.id
    user_id = update.effective_user.id if update.effective_user else None
    action = (q.data or "").split(":", 1)[1] if ":" in (q.data or "") else ""
    if action == "exit":
        STATE.test_multi_mode[chat_id] = False
        STATE.test_bundles.pop(chat_id, None)
        await q.edit_message_text("Exited Multi-PDF Custom Test mode.")
        return
    if action == "reset":
        STATE.test_bundles[chat_id] = {
            "name": STATE.user_pending_name.get(chat_id),
            "qp": None,
            "ak": None,
            "sol": None,
        }
        await q.edit_message_text(
            "🔄 Bundle cleared.\n\n" + _format_bundle_text(chat_id),
            parse_mode="Markdown",
            reply_markup=_bundle_keyboard(chat_id),
        )
        return
    if action == "start":
        bundle = STATE.test_bundles.get(chat_id) or {}
        qp = bundle.get("qp")
        if not qp:
            await q.answer("Please confirm a Question Paper PDF first!", show_alert=True)
            return
        ak = bundle.get("ak")
        sol = bundle.get("sol")
        tname = bundle.get("name") or STATE.user_pending_name.pop(chat_id, None)
        if not STATE.is_mnet_mode(chat_id):
            pinned_keys, _enc, _q, _m, _pin = await _load_pin_state(context.bot, chat_id)
            if not pinned_keys and not (_is_owner(user_id) and _env_gemini_keys()):
                await q.edit_message_text(
                    "🔑 No Gemini API key found.\nSet one with `/apikey YOUR_KEY` or toggle `/mnet` for MinerU-only.",
                    parse_mode="Markdown",
                )
                return

        job_id = uuid.uuid4().hex[:8]
        pos = len(STATE.pending_jobs) + (1 if STATE.active_job else 0) + 1
        extras = []
        if ak:
            extras.append("AK")
        if sol:
            extras.append("Sol")
        extra_txt = f" + {'+'.join(extras)}" if extras else ""
        status_msg = await q.message.reply_text(
            f"📥 Queued #{pos}: {qp['file_name']}{extra_txt} (multi-pdf test)"
            + (f" — as: {tname}" if tname else ""),
            reply_markup=_cancel_markup(job_id),
        )
        job = PdfJob(
            job_id=job_id,
            chat_id=chat_id,
            user_id=user_id,
            file_id=qp["file_id"],
            file_name=qp["file_name"],
            status_message_id=status_msg.message_id,
            chapter_override=tname,
            cropper=STATE.get_cropper(chat_id),
            mode="mnet" if STATE.is_mnet_mode(chat_id) else "ai",
            output_mode="test",
            ak_pdf_file_id=ak["file_id"] if ak else None,
            ak_pdf_name=ak["file_name"] if ak else None,
            sol_pdf_file_id=sol["file_id"] if sol else None,
            sol_pdf_name=sol["file_name"] if sol else None,
        )
        STATE.test_bundles.pop(chat_id, None)
        STATE.test_multi_mode[chat_id] = False
        STATE.pending_jobs.append(job)
        await STATE.queue.put(job)
        _ensure_worker_started(context.application)
        await q.edit_message_text(f"🚀 Started building Custom Test from `{qp['file_name']}{extra_txt}`!", parse_mode="Markdown")


async def cmd_build(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    chat_id = update.effective_chat.id
    arg = " ".join(context.args).strip() if context.args else ""
    if arg:
        STATE.user_pending_name[chat_id] = arg
        await update.message.reply_text(
            f"📥 Next `.json` file you upload will be built as *{arg}* "
            f"({'Custom Test HTML' if STATE.get_output_mode(chat_id) == 'test' else 'Quizzy Chapter HTML'}).",
            parse_mode="Markdown",
        )
        return
    await update.message.reply_text(
        "🛠️ *JSON → HTML Builder (0 AI calls)*\n"
        "1. Upload the final `.json` produced by Gemini/AI chat (add a caption for a custom name, or run `/build My Name` first).\n"
        "2. For Custom Test HTML, toggle `/test` first (or use a `sections` JSON).\n"
        "3. I'll reply with your standalone `.html`, `.zip`, and 4-point + table audit summary!",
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
        lines.append(f"▶️ Running: `{STATE.active_job.file_name}` [{STATE.active_job.mode}/{STATE.active_job.output_mode}] (id: `{STATE.active_job.job_id}`)")
    if STATE.pending_jobs:
        lines.append(f"⏳ Queued ({len(STATE.pending_jobs)}):")
        for i, pj in enumerate(STATE.pending_jobs, 1):
            lines.append(f"  {i}. `{pj.file_name}` [{pj.mode}/{pj.output_mode}] (id: `{pj.job_id}`)")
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


def _count_local_image_refs(text: str) -> int:
    return len(set(re.findall(r"images/[A-Za-z0-9_.\-]+\.(?:png|jpg|jpeg|webp|svg|gif)", text or "", re.IGNORECASE)))


async def _enqueue_build_job(
    update_or_msg: Any,
    app: Application,
    chat_id: int,
    user_id: int | None,
    json_file_id: str,
    json_file_name: str,
    custom_name: str | None,
    out_mode: str,
    images_zip_file_id: str | None = None,
    images_zip_name: str | None = None,
) -> None:
    job_id = uuid.uuid4().hex[:8]
    pos = len(STATE.pending_jobs) + (1 if STATE.active_job else 0) + 1
    img_note = f" + {images_zip_name}" if images_zip_name else " (no zip)"
    status_msg = await update_or_msg.reply_text(
        f"📥 Queued #{pos}: {json_file_name}{img_note} (build/{out_mode})"
        + (f" — as: {custom_name}" if custom_name else ""),
        reply_markup=_cancel_markup(job_id),
    )
    job = PdfJob(
        job_id=job_id,
        chat_id=chat_id,
        user_id=user_id,
        file_id=json_file_id,
        file_name=json_file_name,
        status_message_id=status_msg.message_id,
        chapter_override=custom_name,
        mode="build",
        output_mode=out_mode,
        images_zip_file_id=images_zip_file_id,
        images_zip_name=images_zip_name,
    )
    STATE.pending_jobs.append(job)
    await STATE.queue.put(job)
    _ensure_worker_started(app)


async def handle_build_noimg_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    if not q:
        return
    await q.answer()
    chat_id = update.effective_chat.id
    pending = STATE.pending_build_json.pop(chat_id, None)
    if not pending:
        await q.edit_message_text("This pending JSON build already started or expired.")
        return
    await q.edit_message_text(f"Building `{pending['file_name']}` without images zip...", parse_mode="Markdown")
    await _enqueue_build_job(
        q.message,
        context.application,
        chat_id=chat_id,
        user_id=pending.get("user_id"),
        json_file_id=pending["file_id"],
        json_file_name=pending["file_name"],
        custom_name=pending.get("custom_name"),
        out_mode=pending.get("out_mode", "quizzy"),
    )


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message:
        return
    doc = update.message.document
    if not doc:
        return
    fname = (doc.file_name or "").strip()
    low_name = fname.lower()
    chat_id = update.effective_chat.id
    user_id = update.effective_user.id if update.effective_user else None
    raw_caption = (update.message.caption or "").strip()

    is_json = low_name.endswith(".json")
    is_pdf = low_name.endswith(".pdf")
    is_zip = low_name.endswith(".zip")
    is_img = low_name.endswith((".png", ".jpg", ".jpeg", ".webp"))
    if not is_pdf and not is_json and not is_zip and not is_img:
        await update.message.reply_text("Please send a `.pdf`, `.json`, images `.zip`, or Answer Key image (`.png`/`.jpg`/`.webp`).", parse_mode="Markdown")
        return

    if is_img:
        if STATE.test_multi_mode.get(chat_id):
            tok = uuid.uuid4().hex[:8]
            STATE.pending_role_pdfs[tok] = {"file_id": doc.file_id, "file_name": fname}
            kb = InlineKeyboardMarkup(
                [[
                    InlineKeyboardButton("🔑 Answer Key", callback_data=f"trole:ak:{tok}"),
                    InlineKeyboardButton("🗑 Skip", callback_data=f"trole:skip:{tok}"),
                ]]
            )
            await update.message.reply_text(
                f"🖼️ Received image `{fname}`.\nUse this as the Answer Key?",
                parse_mode="Markdown",
                reply_markup=kb,
            )
            return
        await update.message.reply_text(
            "Image Answer Keys are supported in *Multiple PDFs* `/test` mode! Run `/test` → *Multiple PDFs* first.",
            parse_mode="Markdown",
        )
        return

    out_mode = STATE.get_output_mode(chat_id)
    if "test" in raw_caption.lower().split():
        out_mode = "test"

    pending_name = STATE.user_pending_name.pop(chat_id, None) if not is_zip else None
    caption_crop = parse_cropper_from_text(raw_caption)
    chosen_cropper = caption_crop if caption_crop is not None else STATE.get_cropper(chat_id)

    custom_name = raw_caption or pending_name or None
    if caption_crop is not None and raw_caption.lower().replace("_", " ") in (
        "old allen", "new allen", "allen old", "allen new", "off", "none", "no crop", "nocrop"
    ):
        custom_name = pending_name or None
    if raw_caption.lower() in ("mnet", "mineru"):
        custom_name = pending_name or None

    reply_doc = getattr(getattr(update.message, "reply_to_message", None), "document", None)
    reply_name = (getattr(reply_doc, "file_name", None) or "").lower() if reply_doc else ""

    # Case A: User uploaded a MinerU images `.zip`
    if is_zip:
        pending_j = STATE.pending_build_json.pop(chat_id, None)
        if pending_j:
            await _enqueue_build_job(
                update.message,
                context.application,
                chat_id=chat_id,
                user_id=user_id,
                json_file_id=pending_j["file_id"],
                json_file_name=pending_j["file_name"],
                custom_name=pending_j.get("custom_name") or custom_name,
                out_mode=pending_j.get("out_mode") or out_mode,
                images_zip_file_id=doc.file_id,
                images_zip_name=fname,
            )
            return
        if reply_doc and reply_name.endswith(".json"):
            await _enqueue_build_job(
                update.message,
                context.application,
                chat_id=chat_id,
                user_id=user_id,
                json_file_id=reply_doc.file_id,
                json_file_name=reply_doc.file_name,
                custom_name=custom_name,
                out_mode=out_mode,
                images_zip_file_id=doc.file_id,
                images_zip_name=fname,
            )
            return
        await update.message.reply_text(
            "📦 Got your images `.zip`! Now *reply to it with your final `.json`* file to build the HTML.",
            parse_mode="Markdown",
        )
        return

    # Case B: User uploaded a `.json` file -> pair with replied `.zip`, ask for `.zip` if refs found, or build right away
    if is_json:
        if reply_doc and reply_name.endswith(".zip"):
            await _enqueue_build_job(
                update.message,
                context.application,
                chat_id=chat_id,
                user_id=user_id,
                json_file_id=doc.file_id,
                json_file_name=fname,
                custom_name=custom_name,
                out_mode=out_mode,
                images_zip_file_id=reply_doc.file_id,
                images_zip_name=reply_doc.file_name,
            )
            return

        # Quick lightweight scan to see if the JSON references MinerU `images/...` files
        ref_count = 0
        tmp_scan = JOBS_DIR / f"scan_{uuid.uuid4().hex[:8]}.json"
        try:
            await _download_tg_file(context.bot, doc.file_id, tmp_scan, label=fname)
            ref_count = _count_local_image_refs(tmp_scan.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            ref_count = 0
        finally:
            try:
                tmp_scan.unlink()
            except OSError:
                pass

        if ref_count > 0:
            STATE.pending_build_json[chat_id] = {
                "file_id": doc.file_id,
                "file_name": fname,
                "custom_name": custom_name,
                "out_mode": out_mode,
                "user_id": user_id,
            }
            kb = InlineKeyboardMarkup(
                [[InlineKeyboardButton("⚡ Build without images", callback_data="bnoimg:go")]]
            )
            await update.message.reply_text(
                f"🖼️ Found *{ref_count}* MinerU image reference(s) (`images/...`) in `{fname}`.\n\n"
                "Please **send or reply with your `*_mineru_images.zip` file** so I can embed every image into the HTML!\n"
                "Or tap below to build without images.",
                parse_mode="Markdown",
                reply_markup=kb,
            )
            return

        await _enqueue_build_job(
            update.message,
            context.application,
            chat_id=chat_id,
            user_id=user_id,
            json_file_id=doc.file_id,
            json_file_name=fname,
            custom_name=custom_name,
            out_mode=out_mode,
        )
        return

    # Multi-PDF Custom Test mode: ask user to confirm the role of every uploaded PDF
    if is_pdf and STATE.test_multi_mode.get(chat_id):
        if raw_caption:
            b = STATE.test_bundles.setdefault(chat_id, {"name": raw_caption, "qp": None, "ak": None, "sol": None})
            b["name"] = raw_caption
        tok = uuid.uuid4().hex[:8]
        STATE.pending_role_pdfs[tok] = {"file_id": doc.file_id, "file_name": fname}
        kb = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("📝 Question Paper", callback_data=f"trole:qp:{tok}"),
                    InlineKeyboardButton("🔑 Answer Key", callback_data=f"trole:ak:{tok}"),
                ],
                [
                    InlineKeyboardButton("💡 Solutions", callback_data=f"trole:sol:{tok}"),
                    InlineKeyboardButton("🗑 Skip", callback_data=f"trole:skip:{tok}"),
                ],
            ]
        )
        await update.message.reply_text(
            f"📄 Received `{fname}`.\nConfirm which file this is:",
            parse_mode="Markdown",
            reply_markup=kb,
        )
        return

    allen_crop = STATE.get_allen_mode(chat_id)
    if allen_crop:
        job_mode = "allen"
    elif STATE.is_v4_mode(chat_id) or raw_caption.lower() in ("v4", "hybrid"):
        job_mode = "v4"
    elif STATE.is_v3_mode(chat_id) or raw_caption.lower() in ("v3", "check"):
        job_mode = "v3"
    elif STATE.is_mnet_mode(chat_id) or raw_caption.lower() in ("mnet", "mineru"):
        job_mode = "mnet"
    elif _active_pipeline_id(chat_id) == "p5" or raw_caption.lower() in ("p5", "direct"):
        job_mode = "p5"
    elif _active_pipeline_id(chat_id) == "p7" or raw_caption.lower() in ("p7", "antigravity", "ag"):
        job_mode = "p7"
    else:
        job_mode = "ai"

    if job_mode in ("ai", "p5"):
        pinned_keys, _enc, _q, _m, _pin = await _load_pin_state(context.bot, chat_id)
        has_env_access = _is_owner(user_id) and bool(_env_gemini_keys())
        has_or_access = bool(STATE.get_or_keys(chat_id) or _env_openrouter_keys())
        prov = STATE.get_provider(chat_id)
        ok_gem = bool(pinned_keys or has_env_access)
        if (prov == "gemini" and not ok_gem) or (prov == "openrouter" and not has_or_access) or (prov == "auto" and not (ok_gem or has_or_access)):
            await update.message.reply_text(
                "🔑 No AI API key found for provider *" + prov + "*.\n"
                "• Set Gemini with `/apikey YOUR_KEY`, OR OpenRouter with `/orkey sk-or-...`\n"
                "• Or switch with `/model` / use `/v4`, `/allen`, `/v3`, `/mnet` (0 AI calls)!",
                parse_mode="Markdown",
            )
            return
        if prov == "openrouter":
            key_tag = "openrouter:free"
        elif prov == "auto" and has_or_access:
            key_tag = (f"pin×{len(pinned_keys)}" if pinned_keys else "owner-env") + "+or:free"
        else:
            key_tag = f"pin×{len(pinned_keys)}" if pinned_keys else "owner-env"
    elif job_mode == "allen":
        key_tag = f"allen:{allen_crop}"
    elif job_mode == "v4":
        key_tag = "v4-hybrid"
    elif job_mode == "v3":
        key_tag = "v3-draft"
    elif job_mode == "mnet":
        key_tag = "mineru-only"
    else:
        key_tag = "json-build"

    job_id = uuid.uuid4().hex[:8]
    pos = len(STATE.pending_jobs) + (1 if STATE.active_job else 0) + 1
    status_msg = await update.message.reply_text(
        f"📥 Queued #{pos}: {fname} ({job_mode}/{out_mode}, {key_tag})"
        + (f" — as: {custom_name}" if custom_name else ""),
        reply_markup=_cancel_markup(job_id),
    )
    job = PdfJob(
        job_id=job_id,
        chat_id=chat_id,
        user_id=user_id,
        file_id=doc.file_id,
        file_name=fname,
        status_message_id=status_msg.message_id,
        chapter_override=custom_name,
        cropper=allen_crop if job_mode == "allen" else chosen_cropper,
        mode=job_mode,
        output_mode=out_mode,
    )
    STATE.pending_jobs.append(job)
    await STATE.queue.put(job)
    _ensure_worker_started(context.application)


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not _is_authorized(update) or not update.message or not update.message.photo:
        return
    chat_id = update.effective_chat.id
    if not STATE.test_multi_mode.get(chat_id):
        await update.message.reply_text(
            "Photo Answer Keys are supported in *Multiple PDFs* `/test` mode! Run `/test` → *Multiple PDFs* first.",
            parse_mode="Markdown",
        )
        return
    photo = update.message.photo[-1]  # highest resolution
    fname = f"answer_key_{uuid.uuid4().hex[:6]}.jpg"
    tok = uuid.uuid4().hex[:8]
    STATE.pending_role_pdfs[tok] = {"file_id": photo.file_id, "file_name": fname}
    kb = InlineKeyboardMarkup(
        [[
            InlineKeyboardButton("🔑 Answer Key", callback_data=f"trole:ak:{tok}"),
            InlineKeyboardButton("🗑 Skip", callback_data=f"trole:skip:{tok}"),
        ]]
    )
    await update.message.reply_text(
        f"🖼️ Received Answer Key photo (`{fname}`).\nConfirm using this as the Answer Key?",
        parse_mode="Markdown",
        reply_markup=kb,
    )


async def _run_job(app: Application, job: PdfJob) -> None:
    job_dir = JOBS_DIR / job.job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    job_dir.mkdir(parents=True, exist_ok=True)
    in_path = job_dir / job.file_name
    result_path = job_dir / "result.json"
    status_file = job_dir / "status.txt"
    quota_file = job_dir / "quota.json"
    stderr_log = job_dir / "stderr.log"

    user_keys, enc_tok, pinned_quota, selected_models, existing_pin = await _load_pin_state(app.bot, job.chat_id)
    quota_chat_id = _resolve_quota_chat_id(job.chat_id, job.user_id, bool(user_keys))
    if quota_chat_id != job.chat_id:
        _uk2, q_enc_tok, pinned_quota, q_models, q_pin = await _load_pin_state(app.bot, quota_chat_id)
    else:
        q_enc_tok, q_models, q_pin = enc_tok, selected_models, existing_pin

    initial_quota = normalize_quota_state(pinned_quota)
    quota_file.write_text(json.dumps(initial_quota, ensure_ascii=True), encoding="utf-8")

    try:
        await _safe_edit(app, job.chat_id, job.status_message_id, f"⬇️ Downloading {job.file_name}...", _cancel_markup(job.job_id))
        await _download_tg_file(app.bot, job.file_id, in_path, label=job.file_name)
        if job.cancelled:
            return

        cmd = [
            sys.executable,
            str(BOT_DIR / "worker.py"),
            str(in_path),
            "--work-dir",
            str(job_dir / "work"),
            "--result-json",
            str(result_path),
            "--status-file",
            str(status_file),
            "--quota-file",
            str(quota_file),
            "--cropper",
            job.cropper,
            "--mode",
            job.mode,
            "--output-mode",
            job.output_mode,
        ]
        if job.mode == "allen":
            cmd.extend(["--crop-dpi", str(STATE.get_allen_dpi(job.chat_id))])
        if job.images_zip_file_id:
            zip_in_path = job_dir / (job.images_zip_name or "images.zip")
            await _safe_edit(app, job.chat_id, job.status_message_id, f"⬇️ Downloading images zip {zip_in_path.name}...", _cancel_markup(job.job_id))
            await _download_tg_file(app.bot, job.images_zip_file_id, zip_in_path, label=zip_in_path.name)
            if job.cancelled:
                return
            cmd.extend(["--images-zip", str(zip_in_path)])
        if job.ak_pdf_file_id:
            ak_in_path = job_dir / (job.ak_pdf_name or "answer_key.pdf")
            await _safe_edit(app, job.chat_id, job.status_message_id, f"⬇️ Downloading Answer Key {ak_in_path.name}...", _cancel_markup(job.job_id))
            await _download_tg_file(app.bot, job.ak_pdf_file_id, ak_in_path, label=ak_in_path.name)
            if job.cancelled:
                return
            cmd.extend(["--ak-pdf", str(ak_in_path)])
        if job.sol_pdf_file_id:
            sol_in_path = job_dir / (job.sol_pdf_name or "solutions.pdf")
            await _safe_edit(app, job.chat_id, job.status_message_id, f"⬇️ Downloading Solutions {sol_in_path.name}...", _cancel_markup(job.job_id))
            await _download_tg_file(app.bot, job.sol_pdf_file_id, sol_in_path, label=sol_in_path.name)
            if job.cancelled:
                return
            cmd.extend(["--sol-pdf", str(sol_in_path)])
        if job.chapter_override:
            cmd.extend(["--chapter", job.chapter_override])
        if selected_models:
            cmd.extend(["--models", ",".join(selected_models)])
        raw_prov = STATE.get_provider(job.chat_id)
        cmd.extend(["--provider", raw_prov if raw_prov in ("auto", "gemini", "openrouter") else "auto"])
        if job.mode == "v3" and raw_prov != "chat":
            cmd.append("--use-api")
        sel_or_models = STATE.get_or_models(job.chat_id)
        if sel_or_models:
            cmd.extend(["--or-models", ",".join(sel_or_models)])

        env = os.environ.copy()
        env["SKIP_RAPIDOCR"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if user_keys:
            env["USER_GEMINI_API_KEYS"] = ",".join(user_keys)
        else:
            env.pop("USER_GEMINI_API_KEYS", None)
        or_keys = STATE.get_or_keys(job.chat_id)
        if or_keys:
            env["USER_OPENROUTER_API_KEYS"] = ",".join(or_keys)
        else:
            env.pop("USER_OPENROUTER_API_KEYS", None)
        allow_env = _is_owner(job.user_id)
        env["ALLOW_ENV_GEMINI_KEYS"] = "1" if allow_env else "0"
        if not allow_env:
            env.pop("GEMINI_API_KEY", None)
            env.pop("GOOGLE_API_KEY", None)

        max_worker_attempts = 2
        res: dict[str, Any] = {}
        for attempt in range(1, max_worker_attempts + 1):
            if attempt > 1:
                try:
                    result_path.unlink()
                except OSError:
                    pass
                await _safe_edit(
                    app,
                    job.chat_id,
                    job.status_message_id,
                    f"⏳ Timeout on {job.file_name} — retrying (attempt {attempt}/{max_worker_attempts})...",
                    _cancel_markup(job.job_id),
                )
                await asyncio.sleep(5)
                if job.cancelled:
                    await _safe_edit(app, job.chat_id, job.status_message_id, f"❌ Cancelled: {job.file_name}")
                    return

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
                is_timeout = "timed out" in err_tail.lower() or "timeouterror" in err_tail.lower()
                if is_timeout and attempt < max_worker_attempts:
                    continue
                oom_hint = " (likely out-of-memory kill on Render Free 512MB)" if rc in (137, -9) else ""
                raise RuntimeError(f"Worker exited with code {rc}{oom_hint}\n{err_tail}")
            res = json.loads(result_path.read_text(encoding="utf-8"))
            if not res.get("ok"):
                err_str = str(res.get("error") or "Processing failed")
                is_timeout = "timed out" in err_str.lower() or "timeouterror" in err_str.lower()
                if is_timeout and attempt < max_worker_attempts:
                    continue
                raise RuntimeError(err_str)
            break

        if res.get("mode") == "mineru_only":
            items = res.get("send_items") or [
                {"path": fp_str, "caption": f"📄 {Path(fp_str).name}"}
                for fp_str in res.get("files_to_send") or []
            ]
            for it in items:
                fp = Path(it["path"])
                if fp.is_file():
                    await _send_doc(app.bot, job.chat_id, fp, it["caption"])
            await app.bot.send_message(chat_id=job.chat_id, text=res["compact_summary"])
            await _safe_edit(app, job.chat_id, job.status_message_id, f"✅ MinerU Done: {job.file_name}")
            return

        if res.get("mode") == "antigravity_pack":
            zp = Path(res["zip_path"])
            fallback_zp = Path(res["fallback_zip_path"]) if res.get("fallback_zip_path") else None
            sent_fallback = False
            try:
                cap = (
                    f"🛸 {res['chapter']} — Antigravity ZIP (MinerU + PDF)"
                    if res.get("includes_pdf")
                    else f"📦 {res['chapter']} — MinerU Bundle ZIP (fallback)"
                )
                await _send_doc(app.bot, job.chat_id, zp, cap)
            except Exception as send_exc:
                err_low = str(send_exc).lower()
                if (
                    fallback_zp
                    and fallback_zp.is_file()
                    and fallback_zp != zp
                    and any(k in err_low for k in ("too big", "413", "entity too large", "file is too big"))
                ):
                    await _send_doc(
                        app.bot,
                        job.chat_id,
                        fallback_zp,
                        f"📦 {res['chapter']} — MinerU Bundle ZIP (PDF excluded: upload cap)",
                    )
                    sent_fallback = True
                else:
                    raise
            summary_msg = res["compact_summary"]
            if sent_fallback:
                summary_msg = (
                    f"🛸 P7 Antigravity Pack: {res['chapter']} ({res.get('elapsed_text', '')})\n"
                    "Telegram rejected the combined PDF + MinerU ZIP (over upload cap), so I sent the MinerU-only ZIP like P4.\n"
                    "Upload this ZIP + your original PDF to Antigravity with the repo link!"
                )
            await app.bot.send_message(chat_id=job.chat_id, text=summary_msg)
            await _safe_edit(app, job.chat_id, job.status_message_id, f"✅ P7 Antigravity Done: {job.file_name}")
            return

        if res.get("mode") == "v4_hybrid":
            await _send_doc(app.bot, job.chat_id, Path(res["zip_path"]), f"🧬 {res['chapter']} — /v4 ZIP bundle")
            await _send_doc(app.bot, job.chat_id, Path(res["html_path"]), f"🌐 {res['chapter']} — /v4 Standalone HTML")
            if res.get("check_json_path") and Path(res["check_json_path"]).is_file():
                await _send_doc(
                    app.bot,
                    job.chat_id,
                    Path(res["check_json_path"]),
                    f"📤 Optional Gemini Check JSON (upload w/ PDF): {Path(res['check_json_path']).name}",
                )
            if res.get("bundle_zip_path") and Path(res["bundle_zip_path"]).is_file():
                await _send_doc(
                    app.bot,
                    job.chat_id,
                    Path(res["bundle_zip_path"]),
                    f"🗄️ MinerU Bundle ZIP (keep for /build): {Path(res['bundle_zip_path']).name}",
                )
            if res.get("compact_summary_html"):
                await app.bot.send_message(chat_id=job.chat_id, text=res["compact_summary_html"], parse_mode="HTML")
            else:
                await app.bot.send_message(chat_id=job.chat_id, text=res["compact_summary"])
            flagged = res.get("flagged_qs") or []
            if flagged:
                await app.bot.send_message(
                    chat_id=job.chat_id,
                    text=f"⚠️ Flagged Q#s to spot-check ({len(flagged)}): {', '.join(f'Q{q}' for q in flagged[:40])}",
                )
            await _safe_edit(app, job.chat_id, job.status_message_id, f"✅ /v4 Hybrid Done: {job.file_name}")
            return

        if res.get("mode") == "v3_api_done":
            await _send_doc(app.bot, job.chat_id, Path(res["zip_path"]), f"📦 {res['chapter']} — P2 API ZIP")
            await _send_doc(app.bot, job.chat_id, Path(res["html_path"]), f"🌐 {res['chapter']} — P2 API HTML")
            if res.get("compact_summary_html"):
                await app.bot.send_message(chat_id=job.chat_id, text=res["compact_summary_html"], parse_mode="HTML")
            else:
                await app.bot.send_message(chat_id=job.chat_id, text=res["compact_summary"])
            audit = res.get("audit") or {}
            skipped = audit.get("skipped") or []
            if skipped:
                warn_lines = "\n".join(f"• {s}" for s in skipped[:25])
                await app.bot.send_message(
                    chat_id=job.chat_id,
                    text=f"⚠️ {len(skipped)} patch(es) skipped (please spot-check):\n{warn_lines}",
                )
            await _safe_edit(app, job.chat_id, job.status_message_id, f"✅ P2 API Done: {job.file_name}")
            return

        if res.get("mode") == "v3_draft":
            # Persist draft JSON, bundle ZIP, and ALL chunk PDF+JSON files outside job_dir
            sdir = JOBS_DIR / f"v3_{job.chat_id}_{uuid.uuid4().hex[:6]}"
            sdir.mkdir(parents=True, exist_ok=True)
            saved_draft = sdir / Path(res["draft_json_path"]).name
            shutil.copy2(res["draft_json_path"], saved_draft)
            saved_bundle: Path | None = None
            if res.get("bundle_zip_path") and Path(res["bundle_zip_path"]).is_file():
                saved_bundle = sdir / Path(res["bundle_zip_path"]).name
                shutil.copy2(res["bundle_zip_path"], saved_bundle)

            saved_chunks: list[dict[str, Any]] = []
            chunks_store = sdir / "chunks"
            for c_rec in res.get("chunk_items") or []:
                chunks_store.mkdir(parents=True, exist_ok=True)
                cp_pdf = Path(c_rec["pdf_path"])
                cp_json = Path(c_rec["json_path"])
                dst_pdf = chunks_store / cp_pdf.name
                dst_json = chunks_store / cp_json.name
                if cp_pdf.is_file():
                    shutil.copy2(cp_pdf, dst_pdf)
                if cp_json.is_file():
                    shutil.copy2(cp_json, dst_json)
                saved_chunks.append({
                    **c_rec,
                    "pdf_path": str(dst_pdf),
                    "json_path": str(dst_json),
                })

            old_sess = STATE.v3_sessions.pop(job.chat_id, None)
            if old_sess and old_sess.get("session_dir"):
                shutil.rmtree(Path(old_sess["session_dir"]), ignore_errors=True)
            sess = {
                "session_dir": str(sdir),
                "draft_path": str(saved_draft),
                "bundle_path": str(saved_bundle) if saved_bundle else None,
                "chunk_items": saved_chunks,
                "chapter": res.get("chapter"),
                "output_mode": res.get("output_mode") or "quizzy",
                "total_chunks": int(res.get("total_chunks") or 1),
                "current_chunk": 1,
                "patches": [],
                "boxes_by_chunk": {},
                "patches_by_chunk": {},
            }
            STATE.v3_sessions[job.chat_id] = sess

            # Zero-scroll delivery: send bundle ZIP + ONLY Chunk 1 (or single draft JSON)
            if saved_bundle and saved_bundle.is_file():
                await _send_doc(app.bot, job.chat_id, saved_bundle, f"🗄️ Bundle ZIP (keep for /build): {saved_bundle.name}")
            if saved_chunks:
                c1 = saved_chunks[0]
                tot_c = int(c1.get("total") or len(saved_chunks))
                lbl = c1.get("pages_label", "?")
                if Path(c1["pdf_path"]).is_file():
                    await _send_doc(app.bot, job.chat_id, Path(c1["pdf_path"]), f"📤 Chunk 1/{tot_c} (pages {lbl}) — PDF")
                if Path(c1["json_path"]).is_file():
                    await _send_doc(
                        app.bot,
                        job.chat_id,
                        Path(c1["json_path"]),
                        f"📤 Chunk 1/{tot_c} (pages {lbl}) — Draft JSON ({c1.get('q_count', '?')} Qs)",
                    )
            else:
                for it in res.get("send_items") or []:
                    fp = Path(it["path"])
                    if fp.is_file() and fp.name != (saved_bundle.name if saved_bundle else ""):
                        await _send_doc(app.bot, job.chat_id, fp, it["caption"])
            await app.bot.send_message(
                chat_id=job.chat_id,
                text=res["compact_summary"],
                reply_markup=_v3_session_keyboard(sess),
            )
            await _safe_edit(app, job.chat_id, job.status_message_id, f"✅ P2 Draft Ready: {job.file_name}")
            return

        if res.get("mode") == "allen_mode":
            sdir = JOBS_DIR / f"allen_{job.chat_id}_{uuid.uuid4().hex[:6]}"
            sdir.mkdir(parents=True, exist_ok=True)
            saved_draft = sdir / Path(res["draft_json_path"]).name
            shutil.copy2(res["draft_json_path"], saved_draft)
            saved_crops_map = sdir / Path(res["crops_map_path"]).name
            shutil.copy2(res["crops_map_path"], saved_crops_map)
            saved_orig = sdir / Path(res["orig_pdf_path"]).name
            shutil.copy2(res["orig_pdf_path"], saved_orig)
            saved_bundle: Path | None = None
            if res.get("bundle_zip_path") and Path(res["bundle_zip_path"]).is_file():
                saved_bundle = sdir / Path(res["bundle_zip_path"]).name
                shutil.copy2(res["bundle_zip_path"], saved_bundle)
            # Copy per-Q crop images into sdir/q_crops so Fixer PDFs survive job_dir cleanup
            q_crops_dir = sdir / "q_crops"
            q_crops_dir.mkdir(parents=True, exist_ok=True)
            cm_raw = json.loads(saved_crops_map.read_text(encoding="utf-8"))
            cm_persisted: dict[str, str] = {}
            for k, v in cm_raw.items():
                vp = Path(v)
                if vp.is_file():
                    dst = q_crops_dir / f"q{k}{vp.suffix}"
                    shutil.copy2(vp, dst)
                    cm_persisted[k] = str(dst)
            saved_crops_map.write_text(json.dumps(cm_persisted, ensure_ascii=False, indent=2), encoding="utf-8")
            # Copy AK images into sdir/ak_imgs
            ak_dir = sdir / "ak_imgs"
            ak_dir.mkdir(parents=True, exist_ok=True)
            saved_ak_imgs: list[str] = []
            for p_str in res.get("ak_images") or []:
                ap = Path(p_str)
                if ap.is_file():
                    dst = ak_dir / ap.name
                    shutil.copy2(ap, dst)
                    saved_ak_imgs.append(str(dst))

            old_a = STATE.allen_sessions.pop(job.chat_id, None)
            if old_a and old_a.get("session_dir"):
                shutil.rmtree(Path(old_a["session_dir"]), ignore_errors=True)
            a_sess = {
                "session_dir": str(sdir),
                "draft_path": str(saved_draft),
                "crops_map_path": str(saved_crops_map),
                "orig_pdf_path": str(saved_orig),
                "bundle_path": str(saved_bundle) if saved_bundle else None,
                "ak_images": saved_ak_imgs,
                "chapter": res.get("chapter"),
                "output_mode": res.get("output_mode") or "quizzy",
                "all_qnums": list(res.get("all_qnums") or []),
                "flagged_qs": list(res.get("flagged_qs") or []),
                "ak_mismatches": list(res.get("ak_mismatches") or []),
                "ak_idx": 0,
                "selected_qs": [],
                "patches": [],
            }
            STATE.allen_sessions[job.chat_id] = a_sess

            await _send_doc(app.bot, job.chat_id, Path(res["zip_path"]), f"📦 {res['chapter']} — /allen ZIP")
            await _send_doc(app.bot, job.chat_id, Path(res["html_path"]), f"🌐 {res['chapter']} — /allen HTML")
            if res.get("compact_summary_html"):
                await app.bot.send_message(chat_id=job.chat_id, text=res["compact_summary_html"], parse_mode="HTML")
            if a_sess["ak_mismatches"]:
                await _send_next_ak_mismatch(app.bot, job.chat_id, a_sess)
            else:
                kb = InlineKeyboardMarkup([[InlineKeyboardButton("🔧 Fix Any Question", callback_data="allen:grid:0")]])
                await app.bot.send_message(
                    chat_id=job.chat_id,
                    text="✅ All Answer Keys matched! Need to fix any question/table?",
                    reply_markup=kb,
                )
            await _safe_edit(app, job.chat_id, job.status_message_id, f"✅ /allen Done: {job.file_name}")
            return

        zip_path = Path(res["zip_path"])
        html_path = Path(res["html_path"])
        tag = "⚠️ PARTIAL" if res.get("partial") else ("🧪 TEST" if res.get("mode") == "test_v2" or res.get("output_mode") == "test" else "📦")
        await _send_doc(app.bot, job.chat_id, zip_path, f"{tag} {res['chapter']} — ZIP bundle")
        await _send_doc(app.bot, job.chat_id, html_path, f"🌐 {res['chapter']} — Standalone HTML")

        if res.get("partial"):
            if res.get("mode") == "p5_direct":
                await app.bot.send_message(
                    chat_id=job.chat_id,
                    text=(
                        f"⚠️ P5 Direct stopped partway ({res.get('total_questions', 0)} Qs saved).\n"
                        f"Reason: {str(res.get('partial_error') or '')[:300]}\n\n"
                        "• Fix your key / switch model in /models or /keys, then re-run P5 or finish in P2 Check."
                    ),
                )
            else:
                p_items = res.get("partial_items") or [
                    {"path": fp_str, "caption": f"🧩 Partial resume file: {Path(fp_str).name}"}
                    for fp_str in res.get("partial_files") or []
                ]
                for it in p_items:
                    fp = Path(it["path"])
                    if fp.is_file():
                        await _send_doc(app.bot, job.chat_id, fp, it["caption"])
                rem_count = len(res.get("partial_remaining") or [])
                if rem_count > 6:
                    resume_hint = (
                        "• Keep `*_mineru_bundle.zip` for `/build` later (do NOT upload it to Gemini).\n"
                        "• Upload each chunk pair (PDF + matching JSON, which already has the prompt + MinerU draft!) "
                        "to Gemini chat one chunk at a time, then send the final merged `.json` back with `/build`!"
                    )
                else:
                    resume_hint = (
                        "• Keep `*_mineru_bundle.zip` for `/build` later (do NOT upload it to Gemini).\n"
                        "• Upload just 2 files to Gemini chat: your PDF + `*_partial_progress.json` "
                        "(prompt + already-extracted Qs + full MinerU draft are all inside!), "
                        "then send the final `.json` back with `/build`!"
                    )
                await app.bot.send_message(
                    chat_id=job.chat_id,
                    text=(
                        f"⚠️ Stopped after page {res.get('partial_last_page')}/{res.get('total_pages')} "
                        f"({res.get('total_questions')} Qs saved).\n"
                        f"Reason: {str(res.get('partial_error') or '')[:300]}\n\n"
                        f"{resume_hint}"
                    ),
                )

        if res.get("compact_summary_html"):
            await app.bot.send_message(chat_id=job.chat_id, text=res["compact_summary_html"], parse_mode="HTML")
        else:
            await app.bot.send_message(chat_id=job.chat_id, text=res["compact_summary"])
        done_label = f"⚠️ Partial Done: {job.file_name}" if res.get("partial") else f"✅ Done: {job.file_name}"
        await _safe_edit(app, job.chat_id, job.status_message_id, done_label)
    except Exception as exc:
        err_msg = f"❌ Failed: {job.file_name}\n{str(exc)[:900]}"
        await _safe_edit(app, job.chat_id, job.status_message_id, err_msg)
        # Always send a visible message too so failures never silently disappear
        try:
            await app.bot.send_message(chat_id=job.chat_id, text=err_msg)
        except Exception:
            pass
    finally:
        if job.mode in ("ai", "p5") and quota_file.is_file():
            try:
                updated_q = normalize_quota_state(json.loads(quota_file.read_text(encoding="utf-8")))
                if updated_q != initial_quota or q_pin is None:
                    await _save_pin_state(app.bot, quota_chat_id, q_enc_tok, updated_q, q_models, existing_pin=q_pin)
            except Exception as q_exc:
                print(f"[BOT] Could not save pinned quota state: {q_exc}", flush=True)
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
    if STATE.worker_task is None or STATE.worker_task.done():
        STATE.worker_task = asyncio.create_task(_worker_loop(app))
        print("[BOT] Queue worker loop started.", flush=True)


async def _post_init(app: Application) -> None:
    await app.bot.set_my_commands(
        [
            BotCommand("start", "Control Panel (Provider, Pipeline, Mode, Output)"),
            BotCommand("keys", "Manage Gemini & OpenRouter API keys"),
            BotCommand("models", "Switch provider & pick Gemini / :free models"),
            BotCommand("queue", "Show or cancel running & queued jobs"),
            BotCommand("help", "Guide to all pipelines (P1-P5)"),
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
    app = (
        Application.builder()
        .token(token)
        .connect_timeout(30.0)
        .read_timeout(120.0)
        .write_timeout(120.0)
        .pool_timeout(30.0)
        .media_write_timeout(300.0)
        .post_init(_post_init)
        .build()
    )
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("keys", cmd_keys))
    app.add_handler(CommandHandler("apikey", cmd_apikey))
    app.add_handler(CommandHandler("model", cmd_model))
    app.add_handler(CommandHandler("orkey", cmd_orkey))
    app.add_handler(CommandHandler("models", cmd_models))
    app.add_handler(CommandHandler("quota", cmd_quota))
    app.add_handler(CommandHandler("mnet", cmd_mnet))
    app.add_handler(CommandHandler("v4", cmd_v4))
    app.add_handler(CommandHandler("allen", cmd_allen))
    app.add_handler(CommandHandler("v3", cmd_v3))
    app.add_handler(CommandHandler("test", cmd_test))
    app.add_handler(CommandHandler("build", cmd_build))
    app.add_handler(CommandHandler("crop", cmd_crop))
    app.add_handler(CommandHandler("queue", cmd_queue))
    app.add_handler(CommandHandler("cancel", cmd_cancel))
    app.add_handler(CallbackQueryHandler(handle_panel_callback, pattern=r"^pan:"))
    app.add_handler(CallbackQueryHandler(handle_provider_callback, pattern=r"^prov:"))
    app.add_handler(CallbackQueryHandler(handle_models_callback, pattern=r"^mod:"))
    app.add_handler(CallbackQueryHandler(handle_allen_callback, pattern=r"^allen:"))
    app.add_handler(CallbackQueryHandler(handle_v3_callback, pattern=r"^v3:"))
    app.add_handler(CallbackQueryHandler(handle_test_mode_callback, pattern=r"^tmode:"))
    app.add_handler(CallbackQueryHandler(handle_test_role_callback, pattern=r"^trole:"))
    app.add_handler(CallbackQueryHandler(handle_test_multi_callback, pattern=r"^tmulti:"))
    app.add_handler(CallbackQueryHandler(handle_build_noimg_callback, pattern=r"^bnoimg:"))
    app.add_handler(CallbackQueryHandler(handle_crop_callback, pattern=r"^crop:"))
    app.add_handler(CallbackQueryHandler(handle_cancel_callback, pattern=r"^cancel:"))
    app.add_handler(
        MessageHandler(
            filters.Document.PDF
            | filters.Document.FileExtension("pdf")
            | filters.Document.FileExtension("json")
            | filters.Document.FileExtension("zip")
            | filters.Document.FileExtension("png")
            | filters.Document.FileExtension("jpg")
            | filters.Document.FileExtension("jpeg")
            | filters.Document.FileExtension("webp"),
            handle_document,
        )
    )
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_v3_text_message))

    render_url = (os.environ.get("RENDER_EXTERNAL_URL") or "").strip()
    if render_url:
        port = int(os.environ.get("PORT", "10000"))
        asyncio.run(_run_webhook(app, render_url, port))
    else:
        print("[BOT] AI v2 running in POLLING mode (local)", flush=True)
        app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
