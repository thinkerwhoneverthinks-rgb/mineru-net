"""Zero-dependency shared constants and pure-stdlib helpers for the Telegram bot."""

from __future__ import annotations

import os
import re
from pathlib import Path


DEFAULT_MODEL_PREFERENCES = [
    "gemini-4-hydrogen",
    "gemini-helium",
    "gemini-3.8-flash",
]

SELECTABLE_MODELS: list[tuple[str, str]] = [
    ("auto", "Auto (Hydrogen → Helium → 3.8 Flash)"),
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    ("gemini-helium", "Gemini Helium"),
    ("gemini-3.8-flash", "Gemini 3.8 Flash"),
    ("gemini-3.6-flash", "Gemini 3.6 Flash"),
    ("gemini-3-flash", "Gemini 3 Flash"),
]

SELECTABLE_CROPPERS: list[tuple[str, str]] = [
    ("none", "Off (MinerU + Gemini only)"),
    ("old_allen", "Old Allen Cropper"),
    ("new_allen", "New Allen Cropper"),
]

SELECTABLE_PROVIDERS: list[tuple[str, str]] = [
    ("auto", "Auto (OpenRouter → Gemini)"),
    ("openrouter", "OpenRouter only"),
    ("gemini", "Gemini only"),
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


def cropper_label(key: str) -> str:
    for k, label in SELECTABLE_CROPPERS:
        if k == key:
            return label
    return key


def parse_provider_from_text(text: str | None) -> str | None:
    """Parse AI provider override ('openrouter', 'gemini', 'auto') from command text."""
    low = (text or "").strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if low in ("openrouter", "or"):
        return "openrouter"
    if low in ("gemini", "google"):
        return "gemini"
    if low in ("auto", "both"):
        return "auto"
    return None


def provider_label(key: str) -> str:
    for k, label in SELECTABLE_PROVIDERS:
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
