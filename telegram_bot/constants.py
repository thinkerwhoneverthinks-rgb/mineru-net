"""Zero-dependency shared constants and pure-stdlib helpers for the Telegram bot."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None  # type: ignore[assignment]


DEFAULT_MODEL_PREFERENCES = [
    "gemini-4-hydrogen",
    "gemini-helium",
    "gemini-3.8-flash",
]

SELECTABLE_MODELS: list[tuple[str, str]] = [
    ("gemini-2.5-flash", "Gemini 2.5 Flash (Fast, high limit)"),
    ("gemini-2.5-flash-lite", "Gemini 2.5 Flash-Lite (Cheapest)"),
    ("gemini-2.5-pro", "Gemini 2.5 Pro (Best accuracy)"),
    ("gemini-3-flash-preview", "Gemini 3 Flash Preview"),
    ("gemini-3.8-flash", "Gemini 3.8 Flash"),
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    ("gemini-helium", "Gemini Helium"),
]

SELECTABLE_OPENROUTER_MODELS: list[tuple[str, str]] = [
    ("nvidia/nemotron-3.5-super-vl:free", "Nemotron 3.5 Super VL (1M ctx, vision)"),
    ("google/gemma-4-31b-it:free", "Gemma 4 31B (262K ctx, vision)"),
    ("google/gemma-4-26b-a4b-it:free", "Gemma 4 26B A4B (262K ctx, vision)"),
    ("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", "Nemotron 3 Nano Omni (256K ctx, vision)"),
    ("openrouter/free", "OpenRouter Auto Free Router"),
]

SELECTABLE_PROVIDERS: list[tuple[str, str]] = [
    ("auto", "Auto (Gemini → OpenRouter :free)"),
    ("gemini", "Gemini Only"),
    ("openrouter", "OpenRouter :free Only"),
]

SELECTABLE_CROPPERS: list[tuple[str, str]] = [
    ("none", "Off (MinerU + Gemini only)"),
    ("old_allen", "Old Allen Cropper"),
    ("new_allen", "New Allen Cropper"),
]


def norm_model_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def build_model_chain(primary: str | None, default_chain: list[str] | None = None) -> list[str]:
    """Put manually chosen model first, keeping top models after it for auto-fallback."""
    base = list(default_chain or DEFAULT_MODEL_PREFERENCES)
    pref = (primary or "").strip()
    if not pref or pref.lower() == "auto":
        return base
    chain = [pref]
    for m in base:
        if norm_model_name(m) != norm_model_name(pref):
            chain.append(m)
    return chain


def model_label(model_key: str) -> str:
    for k, label in SELECTABLE_MODELS:
        if k == model_key:
            return label
    return model_key


def parse_cropper_from_text(text: str | None) -> str | None:
    """Detect 'old allen' or 'new allen' from a PDF caption or command text."""
    low = (text or "").strip().lower()
    if not low:
        return None
    if "old allen" in low or "old_allen" in low or "allen old" in low or "oldallen" in low:
        return "old_allen"
    if "new allen" in low or "new_allen" in low or "allen new" in low or "newallen" in low:
        return "new_allen"
    if low in ("off", "none", "no crop", "nocrop"):
        return "none"
    return None


ENCRYPTED_KEY_PREFIX = "MIN_KEY_V1:"
QUOTA_STATE_PREFIX = "MIN_QUOTA_V1:"
MODELS_STATE_PREFIX = "MIN_MODELS_V1:"


def encode_models_state(models: list[str]) -> str:
    clean = [m.strip() for m in models if (m or "").strip()]
    return MODELS_STATE_PREFIX + ",".join(clean)


def decode_models_state(text: str | None) -> list[str]:
    s = (text or "").strip()
    if MODELS_STATE_PREFIX not in s:
        return []
    m = re.search(rf"{re.escape(MODELS_STATE_PREFIX)}([A-Za-z0-9._\-:,]+)", s)
    if not m:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for part in m.group(1).split(","):
        k = part.strip()
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def key_fingerprint(key: str) -> str:
    """Short non-reversible fingerprint of an API key for quota tracking."""
    return hashlib.sha256((key or "").strip().encode("utf-8")).hexdigest()[:8]


def gemini_quota_date() -> str:
    """Return today's date in US Pacific Time (when Gemini free-tier RPD resets)."""
    if ZoneInfo is not None:
        try:
            return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d")
        except Exception:
            pass
    return datetime.now(timezone(timedelta(hours=-8))).strftime("%Y-%m-%d")


def normalize_quota_state(state: dict[str, Any] | None, today: str | None = None) -> dict[str, Any]:
    """Ensure quota dict has today's date, call counts `c`, and exhausted list `x`."""
    cur_day = today or gemini_quota_date()
    if not isinstance(state, dict) or state.get("d") != cur_day:
        return {"d": cur_day, "c": {}, "x": []}
    raw_c = state.get("c")
    calls: dict[str, int] = {}
    if isinstance(raw_c, dict):
        for k, v in raw_c.items():
            try:
                calls[str(k)] = max(0, int(v))
            except (TypeError, ValueError):
                pass
    raw_x = state.get("x")
    exhausted = sorted({str(it).strip() for it in raw_x if str(it).strip()}) if isinstance(raw_x, list) else []
    return {"d": cur_day, "c": calls, "x": exhausted}


def encode_quota_state(state: dict[str, Any]) -> str:
    norm = normalize_quota_state(state, today=str(state.get("d") or "") or None)
    return QUOTA_STATE_PREFIX + json.dumps(norm, separators=(",", ":"), ensure_ascii=True)


def decode_quota_state(text: str | None) -> dict[str, Any] | None:
    """Extract and normalize MIN_QUOTA_V1:{...} from a pinned message."""
    s = (text or "").strip()
    if QUOTA_STATE_PREFIX not in s:
        return None
    m = re.search(rf"{re.escape(QUOTA_STATE_PREFIX)}(\{{[^\r\n]+\}})", s)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    return normalize_quota_state(parsed)


def parse_api_keys(raw: str | None) -> list[str]:
    """Split comma-separated API keys and deduplicate while preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for part in (raw or "").split(","):
        k = part.strip()
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def mask_api_key(key: str) -> str:
    s = (key or "").strip()
    if len(s) <= 8:
        return "****"
    return f"{s[:4]}…{s[-4:]}"


def _derive_enc_mac_keys(secret: str) -> tuple[bytes, bytes]:
    seed = (secret or "").encode("utf-8")
    enc_key = hashlib.sha256(seed + b":minerunet-enc-v1").digest()
    mac_key = hashlib.sha256(seed + b":minerunet-mac-v1").digest()
    return enc_key, mac_key


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(enc_key + nonce + counter.to_bytes(4, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def encrypt_api_key(plaintext: str, secret: str) -> str:
    """Encrypt API key(s) using pure-stdlib SHA-256 stream cipher + HMAC-SHA256 tag."""
    raw = (plaintext or "").encode("utf-8")
    enc_key, mac_key = _derive_enc_mac_keys(secret)
    nonce = secrets.token_bytes(16)
    ks = _keystream(enc_key, nonce, len(raw))
    ct = bytes(a ^ b for a, b in zip(raw, ks))
    tag = hmac.new(mac_key, nonce + ct, hashlib.sha256).digest()[:16]
    return ENCRYPTED_KEY_PREFIX + base64.urlsafe_b64encode(nonce + tag + ct).decode("ascii")


def decrypt_api_key(token: str, secret: str) -> str | None:
    """Decrypt and verify a `MIN_KEY_V1:` token; returns None if invalid or tampered."""
    s = (token or "").strip()
    if ENCRYPTED_KEY_PREFIX not in s:
        return None
    m = re.search(rf"{re.escape(ENCRYPTED_KEY_PREFIX)}([A-Za-z0-9_\-=]+)", s)
    if not m:
        return None
    try:
        blob = base64.urlsafe_b64decode(m.group(1).encode("ascii"))
    except Exception:
        return None
    if len(blob) < 32:
        return None
    nonce, tag, ct = blob[:16], blob[16:32], blob[32:]
    enc_key, mac_key = _derive_enc_mac_keys(secret)
    expected = hmac.new(mac_key, nonce + ct, hashlib.sha256).digest()[:16]
    if not hmac.compare_digest(tag, expected):
        return None
    ks = _keystream(enc_key, nonce, len(ct))
    try:
        return bytes(a ^ b for a, b in zip(ct, ks)).decode("utf-8").strip()
    except UnicodeDecodeError:
        return None


def parse_owner_user_ids() -> set[int]:
    """Read OWNER_USER_IDS and/or OWNER_USER_ID (comma-separated ints) from env."""
    raw = ",".join(
        p for p in (os.environ.get("OWNER_USER_IDS") or "", os.environ.get("OWNER_USER_ID") or "") if p.strip()
    )
    return {int(p.strip()) for p in raw.split(",") if p.strip().isdigit()}


def cropper_label(key: str) -> str:
    for k, label in SELECTABLE_CROPPERS:
        if k == key:
            return label
    return key


def load_dotenv_light(env_path: Path) -> None:
    """Load KEY=VALUE pairs from `.env` without importing heavy pipeline modules."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ and val:
            os.environ[key] = val
