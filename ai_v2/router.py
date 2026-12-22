"""Gemini-only Vision JSON router with multi-key rotation, smart retry, and model fallback."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]


DEFAULT_GEMINI_FAST = ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-helium"]
DEFAULT_GEMINI_STRONG = ["gemini-4-hydrogen", "gemini-helium", "gemini-3.8-flash"]

RETRY_DELAY_RE = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE)
RETRY_IN_RE = re.compile(r"retry in\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
DAILY_HINTS = ("perday", "per day", "rpd", "daily quota", "requests per day", "generate_content_free_tier_requests")
KEY_INVALID_HINTS = (
    "api_key_invalid",
    "api key not valid",
    "invalid api key",
    "permission_denied",
    "unauthenticated",
    "401",
    "403",
)
PERMANENT_MODEL_HINTS = ("404", "not found", "no longer available", "model_not_found")
TRANSIENT_HINTS = ("429", "502", "503", "504", "resource_exhausted", "overloaded", "unavailable", "timeout", "rate limit")


def _split_csv(raw: str | None, default: list[str] | None = None) -> list[str]:
    if not raw or not raw.strip():
        return list(default or [])
    return [x.strip() for x in raw.split(",") if x.strip()]


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for it in items:
        s = (it or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def strip_json_fences(text: str) -> str:
    s = (text or "").strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", s, re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    if not s.startswith("{") and not s.startswith("["):
        i = s.find("{")
        j = s.rfind("}")
        if i != -1 and j > i:
            s = s[i : j + 1]
    return s


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _resolve_gemini_models(client: Any, prefs: list[str]) -> list[str]:
    try:
        available = list(client.models.list())
    except Exception:
        return list(prefs)
    by_id: dict[str, str] = {}
    by_disp: dict[str, str] = {}
    for m in available:
        raw = str(getattr(m, "name", "") or "")
        sid = raw.split("/")[-1] if "/" in raw else raw
        disp = str(getattr(m, "display_name", "") or "")
        if sid:
            by_id[_norm(sid)] = sid
        if disp:
            by_disp[_norm(disp)] = sid
    out: list[str] = []
    for p in prefs:
        k = _norm(p)
        chosen = by_id.get(k) or by_disp.get(k) or p
        if chosen not in out:
            out.append(chosen)
    return out or list(prefs)


class GeminiRouter:
    """Routes Vision JSON calls across one or more Gemini API keys with automatic rotation & fallback."""

    def __init__(
        self,
        pace_seconds: float = 4.0,
        max_retries: int = 2,
        on_status: Callable[[str], None] | None = None,
        api_keys: list[str] | str | None = None,
        allow_env_keys: bool = True,
    ) -> None:
        self.pace_seconds = max(0.0, float(pace_seconds))
        self.max_retries = max(1, int(max_retries))
        self.on_status = on_status
        self._last_ts = 0.0
        self._exhausted_key_models: set[tuple[int, str]] = set()
        self._bad_keys: set[int] = set()

        keys: list[str] = []
        if isinstance(api_keys, str):
            keys.extend(_split_csv(api_keys))
        elif isinstance(api_keys, list):
            keys.extend(str(k).strip() for k in api_keys if str(k).strip())

        if allow_env_keys:
            keys.extend(_split_csv(os.environ.get("GEMINI_API_KEY")))
            keys.extend(_split_csv(os.environ.get("GOOGLE_API_KEY")))

        self.api_keys = _dedupe_preserve_order(keys)
        self.clients: list[Any] = []
        self.routes: dict[str, list[tuple[int, str]]] = {"fast": [], "strong": []}

        if genai is not None and self.api_keys:
            g_fast_pref = _split_csv(os.environ.get("AI_V2_FAST_GEMINI_MODELS"), DEFAULT_GEMINI_FAST)
            g_strong_pref = _split_csv(os.environ.get("GEMINI_MODELS"), DEFAULT_GEMINI_STRONG)

            resolved_fast: list[str] | None = None
            resolved_strong: list[str] | None = None

            for idx, key in enumerate(self.api_keys):
                client = genai.Client(api_key=key)
                self.clients.append(client)
                if resolved_fast is None:
                    resolved_fast = _resolve_gemini_models(client, g_fast_pref)
                    resolved_strong = _resolve_gemini_models(client, g_strong_pref)
                # Prefer trying the same best model across all keys before stepping down,
                # or key rotation on exhaustion/rate limit.
                for m in (resolved_fast or g_fast_pref):
                    self.routes["fast"].append((idx, m))
                for m in (resolved_strong or g_strong_pref):
                    self.routes["strong"].append((idx, m))

            # Reorder so each model tries every key before falling back to a weaker model
            for tier in ("fast", "strong"):
                models_in_order = _dedupe_preserve_order([m for _, m in self.routes[tier]])
                reordered: list[tuple[int, str]] = []
                for m in models_in_order:
                    for k_idx in range(len(self.clients)):
                        reordered.append((k_idx, m))
                self.routes[tier] = reordered

        self.stats: dict[str, Any] = {
            "calls": 0,
            "in_tokens": 0,
            "out_tokens": 0,
            "by_model": {},
        }

    def has_any_provider(self) -> bool:
        return bool(self.clients and (self.routes["fast"] or self.routes["strong"]))

    def _emit(self, msg: str) -> None:
        print(msg, flush=True)
        if self.on_status:
            try:
                self.on_status(msg)
            except Exception:
                pass

    def _pace(self) -> None:
        if self._last_ts > 0 and self.pace_seconds > 0:
            gap = time.time() - self._last_ts
            if gap < self.pace_seconds:
                time.sleep(self.pace_seconds - gap)

    def _record(self, label_model: str, in_tok: int, out_tok: int) -> None:
        self.stats["calls"] += 1
        self.stats["in_tokens"] += in_tok
        self.stats["out_tokens"] += out_tok
        self.stats["by_model"][label_model] = self.stats["by_model"].get(label_model, 0) + 1

    def _call_gemini(
        self,
        key_idx: int,
        model_id: str,
        prompt: str,
        image_paths: list[Path],
        max_tokens: int,
    ) -> tuple[str, int, int]:
        assert genai_types is not None
        client = self.clients[key_idx]
        parts: list[Any] = [prompt]
        for p in image_paths:
            if p.is_file():
                mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
                parts.append(genai_types.Part.from_bytes(data=p.read_bytes(), mime_type=mime))
        resp = client.models.generate_content(
            model=model_id,
            contents=parts,
            config=genai_types.GenerateContentConfig(
                temperature=0.05,
                max_output_tokens=max_tokens,
                response_mime_type="application/json",
            ),
        )
        um = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(um, "prompt_token_count", 0) or 0) if um else 0
        out_tok = int(getattr(um, "candidates_token_count", 0) or 0) if um else 0
        return resp.text or "{}", in_tok, out_tok

    def generate_json(
        self,
        prompt: str,
        image_paths: list[Path],
        tier: str = "fast",
        label: str = "ai_call",
        max_tokens: int = 8192,
    ) -> dict[str, Any]:
        candidates = list(self.routes.get(tier) or [])
        fallback_tier = "strong" if tier == "fast" else "fast"
        for c in self.routes.get(fallback_tier) or []:
            if c not in candidates:
                candidates.append(c)
        if not candidates:
            raise RuntimeError("No Gemini API key configured. Set GEMINI_API_KEY or use /apikey in Telegram.")

        last_err: Exception | None = None
        has_multi_keys = len(self.clients) > 1
        for key_idx, model_id in candidates:
            if key_idx in self._bad_keys or (key_idx, model_id) in self._exhausted_key_models:
                continue
            tag = f"k{key_idx + 1}:{model_id}" if has_multi_keys else model_id
            for attempt in range(self.max_retries):
                self._pace()
                try:
                    raw_txt, in_tok, out_tok = self._call_gemini(key_idx, model_id, prompt, image_paths, max_tokens)
                    self._last_ts = time.time()
                    self._record(tag, in_tok, out_tok)
                    cleaned = strip_json_fences(raw_txt)
                    return json.loads(cleaned)
                except Exception as exc:
                    self._last_ts = time.time()
                    last_err = exc
                    err_txt = str(exc)
                    low = err_txt.lower()
                    if any(h in low for h in KEY_INVALID_HINTS):
                        self._bad_keys.add(key_idx)
                        self._emit(f"⚠️ Gemini key #{key_idx + 1} invalid/unauthorized on {label}; skipping key...")
                        break
                    if any(h in low for h in DAILY_HINTS):
                        self._exhausted_key_models.add((key_idx, model_id))
                        self._emit(f"⚠️ {tag} hit daily limit on {label}; rotating key/model...")
                        break
                    if any(h in low for h in PERMANENT_MODEL_HINTS):
                        self._exhausted_key_models.add((key_idx, model_id))
                        self._emit(f"⚠️ {tag} unavailable on {label}; skipping...")
                        break
                    if any(h in low for h in TRANSIENT_HINTS) and attempt + 1 < self.max_retries:
                        # If we have multiple keys, rotate right away instead of sleeping long
                        if has_multi_keys and attempt == 0:
                            self._emit(f"⏳ {tag} busy on {label}; trying next key/model...")
                            break
                        m = RETRY_DELAY_RE.search(err_txt) or RETRY_IN_RE.search(err_txt)
                        wait_s = max(5.0, min(60.0, float(m.group(1)) + 1.5)) if m else 12.0 * (attempt + 1)
                        self._emit(f"⏳ {tag} busy on {label}; retrying in {int(wait_s)}s...")
                        time.sleep(wait_s)
                        continue
                    self._emit(f"⚠️ {tag} failed on {label}: {err_txt[:150]}")
                    break
        raise RuntimeError(f"All Gemini keys/models failed for {label}: {last_err}")

    def format_usage_line(self) -> str:
        if not self.stats["by_model"]:
            return "Gemini calls: 0"
        top = ", ".join(f"{k}×{v}" for k, v in self.stats["by_model"].items())
        return (
            f"Gemini calls: {self.stats['calls']} ({top}) | "
            f"tokens: {self.stats['in_tokens']:,} in / {self.stats['out_tokens']:,} out"
        )


# Backwards-compatible alias for extractor.py / svg_gen.py
MultiProviderRouter = GeminiRouter
