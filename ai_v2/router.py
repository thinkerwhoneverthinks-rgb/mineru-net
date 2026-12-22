"""Multi-provider Vision JSON router supporting Gemini + OpenRouter with smart fallback."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

import requests

try:
    from google import genai
    from google.genai import types as genai_types
except Exception:
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]


DEFAULT_GEMINI_FAST = ["gemini-3.8-flash", "gemini-2.5-flash", "gemini-helium"]
DEFAULT_GEMINI_STRONG = ["gemini-4-hydrogen", "gemini-helium", "gemini-3.8-flash"]
DEFAULT_OR_FAST = [
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
]
DEFAULT_OR_STRONG = [
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
]

RETRY_DELAY_RE = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", re.IGNORECASE)
RETRY_IN_RE = re.compile(r"retry in\s+(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
DAILY_HINTS = ("perday", "per day", "rpd", "daily quota", "requests per day", "generate_content_free_tier_requests")
PERMANENT_HINTS = ("402", "insufficient credits", "404", "no longer available", "not found", "no provider serves", "model_not_found")
TRANSIENT_HINTS = ("429", "502", "503", "504", "resource_exhausted", "overloaded", "unavailable", "timeout", "rate limit")


def _split_csv(raw: str | None, default: list[str]) -> list[str]:
    if not raw or not raw.strip():
        return list(default)
    return [x.strip() for x in raw.split(",") if x.strip()]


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


class MultiProviderRouter:
    """Routes Vision JSON calls across Gemini and OpenRouter with automatic retry & fallback."""

    def __init__(
        self,
        pace_seconds: float = 4.0,
        max_retries: int = 2,
        on_status: Callable[[str], None] | None = None,
        provider_override: str | None = None,
    ) -> None:
        self.gemini_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        self.openrouter_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
        self.pace_seconds = max(0.0, float(pace_seconds))
        self.max_retries = max(1, int(max_retries))
        self.on_status = on_status
        self._last_ts = 0.0
        self._exhausted: set[str] = set()

        pref = (provider_override or "").strip().lower()
        if pref in ("gemini", "openrouter"):
            self.provider_order = [pref]
        else:
            self.provider_order = _split_csv(os.environ.get("AI_V2_PROVIDER_ORDER"), ["openrouter", "gemini"])
        self.gemini_client = None
        if self.gemini_key and genai is not None:
            self.gemini_client = genai.Client(api_key=self.gemini_key)

        g_fast = _split_csv(os.environ.get("AI_V2_FAST_GEMINI_MODELS"), DEFAULT_GEMINI_FAST)
        g_strong = _split_csv(os.environ.get("GEMINI_MODELS"), DEFAULT_GEMINI_STRONG)
        if self.gemini_client is not None:
            g_fast = _resolve_gemini_models(self.gemini_client, g_fast)
            g_strong = _resolve_gemini_models(self.gemini_client, g_strong)

        self.routes: dict[str, list[tuple[str, str]]] = {"fast": [], "strong": []}
        or_fast = _split_csv(os.environ.get("AI_V2_FAST_OPENROUTER_MODELS"), DEFAULT_OR_FAST)
        or_strong = _split_csv(os.environ.get("AI_V2_STRONG_OPENROUTER_MODELS"), DEFAULT_OR_STRONG)

        for tier, g_list, o_list in (("fast", g_fast, or_fast), ("strong", g_strong, or_strong)):
            for prov in self.provider_order:
                p = prov.lower()
                if p == "gemini" and self.gemini_client is not None:
                    self.routes[tier].extend(("gemini", m) for m in g_list)
                elif p == "openrouter" and self.openrouter_key:
                    self.routes[tier].extend(("openrouter", m) for m in o_list)

        self.stats: dict[str, Any] = {
            "calls": 0,
            "in_tokens": 0,
            "out_tokens": 0,
            "by_model": {},
        }

    def has_any_provider(self) -> bool:
        return bool(self.routes["fast"] or self.routes["strong"])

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

    def _call_gemini(self, model_id: str, prompt: str, image_paths: list[Path], max_tokens: int) -> tuple[str, int, int]:
        assert self.gemini_client is not None and genai_types is not None
        parts: list[Any] = [prompt]
        for p in image_paths:
            if p.is_file():
                mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
                parts.append(genai_types.Part.from_bytes(data=p.read_bytes(), mime_type=mime))
        resp = self.gemini_client.models.generate_content(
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

    def _call_openrouter(self, model_id: str, prompt: str, image_paths: list[Path], max_tokens: int) -> tuple[str, int, int]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in image_paths:
            if p.is_file():
                mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

        headers = {
            "Authorization": f"Bearer {self.openrouter_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/minerunet",
            "X-Title": "Minerunet AI v2",
        }
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.05,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=180,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:260]}")
        body = resp.json()
        txt = ""
        choices = body.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            txt = str(msg.get("content") or "")
        usage = body.get("usage") or {}
        return txt, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)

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
            raise RuntimeError("No AI provider configured (set OPENROUTER_API_KEY and/or GEMINI_API_KEY).")

        last_err: Exception | None = None
        for prov, model_id in candidates:
            key = f"{prov}:{model_id}"
            if key in self._exhausted:
                continue
            for attempt in range(self.max_retries):
                self._pace()
                try:
                    if prov == "gemini":
                        raw_txt, in_tok, out_tok = self._call_gemini(model_id, prompt, image_paths, max_tokens)
                    else:
                        raw_txt, in_tok, out_tok = self._call_openrouter(model_id, prompt, image_paths, max_tokens)
                    self._last_ts = time.time()
                    self._record(key, in_tok, out_tok)
                    cleaned = strip_json_fences(raw_txt)
                    return json.loads(cleaned)
                except Exception as exc:
                    self._last_ts = time.time()
                    last_err = exc
                    err_txt = str(exc)
                    low = err_txt.lower()
                    if any(h in low for h in DAILY_HINTS):
                        self._exhausted.add(key)
                        self._emit(f"⚠️ {key} hit daily limit on {label}; switching provider/model...")
                        break
                    if any(h in low for h in PERMANENT_HINTS):
                        self._exhausted.add(key)
                        self._emit(f"⚠️ {key} unavailable on {label} (skipping for this run): {err_txt[:150]}")
                        break
                    if any(h in low for h in TRANSIENT_HINTS) and attempt + 1 < self.max_retries:
                        m = RETRY_DELAY_RE.search(err_txt) or RETRY_IN_RE.search(err_txt)
                        wait_s = max(5.0, min(60.0, float(m.group(1)) + 1.5)) if m else 12.0 * (attempt + 1)
                        self._emit(f"⏳ {key} busy on {label}; retrying in {int(wait_s)}s...")
                        time.sleep(wait_s)
                        continue
                    self._emit(f"⚠️ {key} failed on {label}: {err_txt[:150]}")
                    break
        raise RuntimeError(f"All AI providers failed for {label}: {last_err}")

    def format_usage_line(self) -> str:
        if not self.stats["by_model"]:
            return "AI calls: 0"
        top = ", ".join(f"{k.split(':', 1)[1]}×{v}" for k, v in self.stats["by_model"].items())
        return f"AI calls: {self.stats['calls']} ({top}) | tokens: {self.stats['in_tokens']:,} in / {self.stats['out_tokens']:,} out"
