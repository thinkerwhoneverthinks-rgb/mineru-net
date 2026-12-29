"""Gemini-only Vision JSON router with multi-key rotation, smart retry, and model fallback."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

from telegram_bot.constants import key_fingerprint, normalize_quota_state

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]


DEFAULT_GEMINI_FAST = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.8-flash",
    "gemini-helium",
]
DEFAULT_GEMINI_STRONG = [
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-4-hydrogen",
    "gemini-helium",
    "gemini-3.8-flash",
]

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
        quota_state: dict[str, Any] | None = None,
        rpd_limit: int | None = None,
        selected_models: list[str] | None = None,
        on_quota_change: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.pace_seconds = max(0.0, float(pace_seconds))
        self.max_retries = max(1, int(max_retries))
        self.on_status = on_status
        self.on_quota_change = on_quota_change
        self._last_ts = 0.0
        self._exhausted_key_models: set[tuple[int, str]] = set()
        self._bad_keys: set[int] = set()
        if rpd_limit is None:
            try:
                rpd_limit = int(os.environ.get("GEMINI_RPD_LIMIT", "0") or "0")
            except ValueError:
                rpd_limit = 0
        self.rpd_limit = max(0, int(rpd_limit))
        self._quota = normalize_quota_state(quota_state)
        self._selected_models = _dedupe_preserve_order(list(selected_models or []))

        keys: list[str] = []
        if isinstance(api_keys, str):
            keys.extend(_split_csv(api_keys))
        elif isinstance(api_keys, list):
            keys.extend(str(k).strip() for k in api_keys if str(k).strip())

        if allow_env_keys:
            keys.extend(_split_csv(os.environ.get("GEMINI_API_KEY")))
            keys.extend(_split_csv(os.environ.get("GOOGLE_API_KEY")))

        self.api_keys = _dedupe_preserve_order(keys)
        self._key_fps = [key_fingerprint(k) for k in self.api_keys]
        self.clients: list[Any] = []
        self.routes: dict[str, list[tuple[int, str]]] = {"fast": [], "strong": []}

        if genai is not None and self.api_keys:
            if self._selected_models:
                g_fast_pref = list(self._selected_models)
                g_strong_pref = list(self._selected_models)
            else:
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

            # Pre-skip any key+model already marked exhausted in pinned quota state
            exhausted_set = set(self._quota.get("x") or [])
            skipped_tags: list[str] = []
            for tier in ("fast", "strong"):
                for k_idx, m in self.routes[tier]:
                    fp_m = self._fp_model(k_idx, m)
                    cnt = int(self._quota["c"].get(fp_m, 0))
                    if fp_m in exhausted_set or (self.rpd_limit > 0 and cnt >= self.rpd_limit):
                        if (k_idx, m) not in self._exhausted_key_models:
                            self._exhausted_key_models.add((k_idx, m))
                            tag = f"k{k_idx + 1}:{m}" if len(self.clients) > 1 else m
                            skipped_tags.append(tag)
            if skipped_tags:
                self._emit(f"⏭️ Skipping quota-exhausted model(s) from pinned state: {', '.join(skipped_tags)}")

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

    def _fp_model(self, key_idx: int, model_id: str) -> str:
        fp = self._key_fps[key_idx] if 0 <= key_idx < len(self._key_fps) else f"k{key_idx}"
        return f"{fp}:{model_id}"

    def _notify_quota(self) -> None:
        if self.on_quota_change is not None:
            try:
                self.on_quota_change(self.export_quota_state())
            except Exception:
                pass

    def _mark_exhausted(self, key_idx: int, model_id: str) -> None:
        self._exhausted_key_models.add((key_idx, model_id))
        fp_m = self._fp_model(key_idx, model_id)
        if fp_m not in self._quota["x"]:
            self._quota["x"].append(fp_m)
        self._notify_quota()

    def export_quota_state(self) -> dict[str, Any]:
        return normalize_quota_state(self._quota, today=self._quota["d"])

    def _record(self, label_model: str, key_idx: int, model_id: str, in_tok: int, out_tok: int) -> None:
        self.stats["calls"] += 1
        self.stats["in_tokens"] += in_tok
        self.stats["out_tokens"] += out_tok
        self.stats["by_model"][label_model] = self.stats["by_model"].get(label_model, 0) + 1
        fp_m = self._fp_model(key_idx, model_id)
        new_cnt = int(self._quota["c"].get(fp_m, 0)) + 1
        self._quota["c"][fp_m] = new_cnt
        if self.rpd_limit > 0 and new_cnt >= self.rpd_limit:
            self._mark_exhausted(key_idx, model_id)
        else:
            self._notify_quota()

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
                    self._record(tag, key_idx, model_id, in_tok, out_tok)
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
                        self._mark_exhausted(key_idx, model_id)
                        self._emit(f"⚠️ {tag} hit daily limit on {label}; rotating key/model...")
                        break
                    if any(h in low for h in PERMANENT_MODEL_HINTS):
                        self._mark_exhausted(key_idx, model_id)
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


# ---------------------------------------------------------------------------
# OpenRouter router — free models only, OpenAI-compatible chat completions
# ---------------------------------------------------------------------------

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

DEFAULT_OPENROUTER_FREE_MODELS: list[str] = [
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "openrouter/free",
]

DEFAULT_OPENROUTER_FAST = [
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
    "openrouter/free",
]
DEFAULT_OPENROUTER_STRONG = [
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "google/gemma-4-26b-a4b-it:free",
    "openrouter/free",
]


def is_allowed_free_openrouter_model(model_id: str) -> bool:
    """Hard guard: allow ONLY OpenRouter free model IDs (`:free` suffix or `openrouter/free`)."""
    m = (model_id or "").strip().lower()
    return bool(m) and (m == "openrouter/free" or m.endswith(":free"))


def _openrouter_free_models() -> list[str]:
    raw = os.environ.get("OPENROUTER_FREE_MODELS")
    if raw and raw.strip():
        filtered = [m for m in _split_csv(raw) if is_allowed_free_openrouter_model(m)]
        if filtered:
            return filtered
    return list(DEFAULT_OPENROUTER_FREE_MODELS)


class OpenRouterRouter:
    """Routes Vision JSON calls across OpenRouter `:free` models ONLY."""

    def __init__(
        self,
        pace_seconds: float = 2.0,
        max_retries: int = 2,
        on_status: Callable[[str], None] | None = None,
        api_keys: list[str] | str | None = None,
        quota_state: dict[str, Any] | None = None,
        selected_models: list[str] | None = None,
    ) -> None:
        self.pace_seconds = max(0.0, float(pace_seconds))
        self.max_retries = max(1, int(max_retries))
        self.on_status = on_status
        self._last_ts = 0.0
        self._exhausted_models: set[str] = set()
        self._quota = normalize_quota_state(quota_state)

        keys: list[str] = []
        if isinstance(api_keys, str):
            keys.extend(_split_csv(api_keys))
        elif isinstance(api_keys, list):
            keys.extend(str(k).strip() for k in api_keys if str(k).strip())
        keys.extend(_split_csv(os.environ.get("OPENROUTER_API_KEY")))
        self.api_keys = _dedupe_preserve_order(keys)
        self.api_key = self.api_keys[0] if self.api_keys else ""

        allowed_list = _openrouter_free_models()
        allowed = set(allowed_list)

        sel_free = [
            m.strip()
            for m in (selected_models or [])
            if is_allowed_free_openrouter_model(m)
        ]
        if sel_free:
            self.fast_models = _dedupe_preserve_order(sel_free)
            self.strong_models = _dedupe_preserve_order(sel_free)
        else:
            fast_pref = [
                m for m in (_split_csv(os.environ.get("OPENROUTER_FAST_MODELS")) or list(DEFAULT_OPENROUTER_FAST))
                if is_allowed_free_openrouter_model(m)
            ]
            strong_pref = [
                m for m in (_split_csv(os.environ.get("OPENROUTER_STRONG_MODELS")) or list(DEFAULT_OPENROUTER_STRONG))
                if is_allowed_free_openrouter_model(m)
            ]
            self.fast_models = [m for m in fast_pref if m in allowed] or list(allowed_list)
            self.strong_models = [m for m in strong_pref if m in allowed] or list(allowed_list)

        self.routes: dict[str, list[str]] = {
            "fast": self.fast_models,
            "strong": self.strong_models,
        }

        exhausted_set = set(self._quota.get("x") or [])
        skipped: list[str] = []
        for tier in ("fast", "strong"):
            for m in self.routes[tier]:
                fp_m = f"or:{m}"
                cnt = int(self._quota["c"].get(fp_m, 0))
                if fp_m in exhausted_set:
                    if m not in self._exhausted_models:
                        self._exhausted_models.add(m)
                        skipped.append(m)
        if skipped:
            self._emit(f"⏭️ Skipping quota-exhausted OpenRouter model(s): {', '.join(skipped)}")

        self.stats: dict[str, Any] = {
            "calls": 0,
            "in_tokens": 0,
            "out_tokens": 0,
            "by_model": {},
        }

    def has_any_provider(self) -> bool:
        return bool(self.api_key) and bool(self.routes["fast"] or self.routes["strong"])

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

    def _mark_exhausted(self, model_id: str) -> None:
        self._exhausted_models.add(model_id)
        fp_m = f"or:{model_id}"
        if fp_m not in self._quota["x"]:
            self._quota["x"].append(fp_m)

    def export_quota_state(self) -> dict[str, Any]:
        return normalize_quota_state(self._quota, today=self._quota["d"])

    def _record(self, label_model: str, model_id: str, in_tok: int, out_tok: int) -> None:
        self.stats["calls"] += 1
        self.stats["in_tokens"] += in_tok
        self.stats["out_tokens"] += out_tok
        self.stats["by_model"][label_model] = self.stats["by_model"].get(label_model, 0) + 1
        fp_m = f"or:{model_id}"
        new_cnt = int(self._quota["c"].get(fp_m, 0)) + 1
        self._quota["c"][fp_m] = new_cnt

    def _encode_image(self, path: Path) -> str:
        import base64

        data = path.read_bytes()
        b64 = base64.b64encode(data).decode("ascii")
        mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        return f"data:{mime};base64,{b64}"

    def _call_openrouter(
        self,
        model_id: str,
        prompt: str,
        image_paths: list[Path],
        max_tokens: int,
    ) -> tuple[str, int, int]:
        import requests

        if not is_allowed_free_openrouter_model(model_id):
            raise RuntimeError(f"Blocked non-free OpenRouter model: {model_id}")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/minerunet/telegram-bot",
            "X-Title": "Minerunet Telegram Bot",
        }

        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            }
        ]
        for p in image_paths:
            if p.is_file():
                messages[0]["content"].append(
                    {"type": "image_url", "image_url": {"url": self._encode_image(p)}}
                )

        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": 0.05,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }

        resp = requests.post(
            f"{OPENROUTER_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=120,
        )
        if resp.status_code == 402:
            raise RuntimeError(f"HTTP 402 Payment Required for {model_id}: {resp.text[:200]}")
        resp.raise_for_status()
        data = resp.json()

        usage = data.get("usage", {}) or {}
        in_tok = int(usage.get("prompt_tokens", 0) or 0)
        out_tok = int(usage.get("completion_tokens", 0) or 0)

        choices = data.get("choices", []) or []
        if not choices:
            raise RuntimeError("OpenRouter returned no choices")
        text = choices[0].get("message", {}).get("content", "") or "{}"
        return text, in_tok, out_tok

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
        for m in self.routes.get(fallback_tier) or []:
            if m not in candidates:
                candidates.append(m)
        candidates = [m for m in candidates if is_allowed_free_openrouter_model(m)]
        if not candidates:
            raise RuntimeError("No OpenRouter `:free` models configured. Set OPENROUTER_API_KEY.")

        last_err: Exception | None = None
        for model_id in candidates:
            if model_id in self._exhausted_models:
                continue
            tag = f"or:{model_id}"
            for attempt in range(self.max_retries):
                self._pace()
                try:
                    raw_txt, in_tok, out_tok = self._call_openrouter(
                        model_id, prompt, image_paths, max_tokens
                    )
                    self._last_ts = time.time()
                    self._record(tag, model_id, in_tok, out_tok)
                    cleaned = strip_json_fences(raw_txt)
                    return json.loads(cleaned)
                except Exception as exc:
                    self._last_ts = time.time()
                    last_err = exc
                    err_txt = str(exc)
                    low = err_txt.lower()
                    if any(h in low for h in ("401", "403", "unauthorized", "invalid api key")):
                        self._emit(f"⚠️ OpenRouter key invalid/unauthorized on {label}; stopping OpenRouter...")
                        self._exhausted_models.update(candidates)
                        break
                    if any(h in low for h in ("402", "payment required", "insufficient credits", "blocked non-free")):
                        self._mark_exhausted(model_id)
                        self._emit(f"⏭️ {tag} is not free (402) on {label}; skipping immediately...")
                        break
                    if any(h in low for h in ("404", "not found", "model_not_found")):
                        self._mark_exhausted(model_id)
                        self._emit(f"⚠️ {tag} not found on {label}; skipping...")
                        break
                    if any(h in low for h in ("perday", "per day", "rpd", "daily quota", "rate limit")):
                        self._mark_exhausted(model_id)
                        self._emit(f"⚠️ {tag} hit daily limit on {label}; rotating model...")
                        break
                    if any(h in low for h in ("429", "502", "503", "504", "resource_exhausted", "overloaded", "unavailable", "timeout")):
                        if attempt + 1 < self.max_retries:
                            self._emit(f"⏳ {tag} busy on {label}; trying next model...")
                            break
                        m = RETRY_DELAY_RE.search(err_txt) or RETRY_IN_RE.search(err_txt)
                        wait_s = max(5.0, min(60.0, float(m.group(1)) + 1.5)) if m else 12.0 * (attempt + 1)
                        self._emit(f"⏳ {tag} busy on {label}; retrying in {int(wait_s)}s...")
                        time.sleep(wait_s)
                        continue
                    self._emit(f"⚠️ {tag} failed on {label}: {err_txt[:150]}")
                    break
        raise RuntimeError(f"All OpenRouter free models failed for {label}: {last_err}")

    def format_usage_line(self) -> str:
        if not self.stats["by_model"]:
            return "OpenRouter calls: 0"
        top = ", ".join(f"{k}×{v}" for k, v in self.stats["by_model"].items())
        return (
            f"OpenRouter calls: {self.stats['calls']} ({top}) | "
            f"tokens: {self.stats['in_tokens']:,} in / {self.stats['out_tokens']:,} out"
        )


class HybridRouter:
    """Routes calls to Gemini first and automatically falls back to OpenRouter `:free` vision models."""

    def __init__(
        self,
        gemini_router: GeminiRouter | None,
        openrouter_router: OpenRouterRouter | None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self.gemini = gemini_router
        self.openrouter = openrouter_router
        self.on_status = on_status

    @property
    def _quota(self) -> dict[str, Any]:
        if self.gemini is not None:
            return self.gemini._quota
        if self.openrouter is not None:
            return self.openrouter._quota
        return normalize_quota_state(None)

    def has_any_provider(self) -> bool:
        return bool(
            (self.gemini and self.gemini.has_any_provider())
            or (self.openrouter and self.openrouter.has_any_provider())
        )

    def export_quota_state(self) -> dict[str, Any]:
        base = self.gemini.export_quota_state() if self.gemini else normalize_quota_state(None)
        if self.openrouter:
            oq = self.openrouter.export_quota_state()
            for k, v in oq.get("c", {}).items():
                base["c"][k] = max(int(base["c"].get(k, 0)), int(v))
            merged_x = sorted(set(base.get("x") or []) | set(oq.get("x") or []))
            base["x"] = merged_x
        return base

    def generate_json(
        self,
        prompt: str,
        image_paths: list[Path],
        tier: str = "fast",
        label: str = "ai_call",
        max_tokens: int = 8192,
    ) -> dict[str, Any]:
        g_err: Exception | None = None
        if self.gemini and self.gemini.has_any_provider():
            try:
                return self.gemini.generate_json(prompt, image_paths, tier=tier, label=label, max_tokens=max_tokens)
            except Exception as exc:
                g_err = exc
                if self.openrouter and self.openrouter.has_any_provider():
                    msg = f"🔄 Gemini unavailable on {label} ({str(exc)[:90]}); switching to OpenRouter :free..."
                    print(msg, flush=True)
                    if self.on_status:
                        try:
                            self.on_status(msg)
                        except Exception:
                            pass
                else:
                    raise
        if self.openrouter and self.openrouter.has_any_provider():
            return self.openrouter.generate_json(prompt, image_paths, tier=tier, label=label, max_tokens=max_tokens)
        raise RuntimeError(f"No AI provider available for {label}: {g_err}")

    def format_usage_line(self) -> str:
        parts: list[str] = []
        if self.gemini and self.gemini.stats.get("calls"):
            parts.append(self.gemini.format_usage_line())
        if self.openrouter and self.openrouter.stats.get("calls"):
            parts.append(self.openrouter.format_usage_line())
        return " | ".join(parts) if parts else "AI calls: 0"


def create_router(
    provider: str,
    *,
    pace_seconds: float = 4.0,
    max_retries: int = 2,
    on_status: Callable[[str], None] | None = None,
    api_keys: list[str] | str | None = None,
    openrouter_api_keys: list[str] | str | None = None,
    allow_env_keys: bool = True,
    quota_state: dict[str, Any] | None = None,
    selected_models: list[str] | None = None,
    selected_openrouter_models: list[str] | None = None,
) -> Any:
    """Factory: returns GeminiRouter, OpenRouterRouter, or HybridRouter (auto fallback)."""
    prov = (provider or "gemini").strip().lower()
    if prov in ("openrouter", "or"):
        return OpenRouterRouter(
            pace_seconds=min(pace_seconds, 2.0),
            max_retries=max_retries,
            on_status=on_status,
            api_keys=openrouter_api_keys or api_keys,
            quota_state=quota_state,
            selected_models=selected_openrouter_models,
        )
    if prov in ("auto", "hybrid", "both"):
        gem = GeminiRouter(
            pace_seconds=pace_seconds,
            max_retries=max_retries,
            on_status=on_status,
            api_keys=api_keys,
            allow_env_keys=allow_env_keys,
            quota_state=quota_state,
            selected_models=selected_models,
        )
        orr = OpenRouterRouter(
            pace_seconds=min(pace_seconds, 2.0),
            max_retries=max_retries,
            on_status=on_status,
            api_keys=openrouter_api_keys,
            quota_state=quota_state,
            selected_models=selected_openrouter_models,
        )
        return HybridRouter(gem, orr, on_status=on_status)
    return GeminiRouter(
        pace_seconds=pace_seconds,
        max_retries=max_retries,
        on_status=on_status,
        api_keys=api_keys,
        allow_env_keys=allow_env_keys,
        quota_state=quota_state,
        selected_models=selected_models,
    )
