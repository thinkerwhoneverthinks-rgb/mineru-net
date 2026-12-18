"""Per-model Gemini quota tracker (RPD / RPM / TPM) with daily PT reset."""

from __future__ import annotations

import json
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


PT_TZ = ZoneInfo("America/Los_Angeles")
IST_TZ = ZoneInfo("Asia/Kolkata")


def _current_pt_day() -> str:
    return datetime.now(PT_TZ).strftime("%Y-%m-%d")


def _seconds_until_next_pt_midnight() -> int:
    now_pt = datetime.now(PT_TZ)
    next_mid = (now_pt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(0, int((next_mid - now_pt).total_seconds()))


def _format_duration(seconds: int) -> str:
    hrs, rem = divmod(max(0, seconds), 3600)
    mins = rem // 60
    if hrs > 0:
        return f"{hrs}h {mins}m"
    return f"{mins}m"


class QuotaTracker:
    """Tracks daily requests (RPD), 60-second RPM/TPM peaks, and per-PDF stats."""

    def __init__(
        self,
        models: list[str],
        rpd_limit: int = 20,
        rpm_limit: int = 5,
        tpm_limit: int = 250_000,
        state_path: Path | None = None,
    ) -> None:
        self.models = list(models)
        self.rpd_limit = rpd_limit
        self.rpm_limit = rpm_limit
        self.tpm_limit = tpm_limit
        self.state_path = state_path

        self.day_key = _current_pt_day()
        self.daily_requests: dict[str, int] = {m: 0 for m in self.models}
        self.daily_tokens: dict[str, int] = {m: 0 for m in self.models}
        self.exhausted_models: set[str] = set()

        # Sliding 60s window for RPM / TPM
        self._recent_calls: deque[tuple[float, int, str]] = deque()
        self._pdf_peak_rpm: int = 0
        self._pdf_peak_tpm: int = 0
        self._pdf_calls: int = 0
        self._pdf_in_tokens: int = 0
        self._pdf_out_tokens: int = 0
        self._pdf_models_used: dict[str, int] = {}

        if self.state_path and self.state_path.is_file():
            self._load()

    def _roll_day_if_needed(self) -> None:
        today = _current_pt_day()
        if today != self.day_key:
            self.day_key = today
            self.daily_requests = {m: 0 for m in self.models}
            self.daily_tokens = {m: 0 for m in self.models}
            self.exhausted_models.clear()
            self._save()

    def _prune_window(self, now_ts: float) -> None:
        cutoff = now_ts - 60.0
        while self._recent_calls and self._recent_calls[0][0] < cutoff:
            self._recent_calls.popleft()

    def start_pdf_session(self) -> None:
        self._roll_day_if_needed()
        self._pdf_peak_rpm = 0
        self._pdf_peak_tpm = 0
        self._pdf_calls = 0
        self._pdf_in_tokens = 0
        self._pdf_out_tokens = 0
        self._pdf_models_used = {}

    def register_model(self, model_name: str) -> None:
        if model_name not in self.models:
            self.models.append(model_name)
        self.daily_requests.setdefault(model_name, 0)
        self.daily_tokens.setdefault(model_name, 0)

    def mark_exhausted(self, model_name: str) -> None:
        self._roll_day_if_needed()
        self.register_model(model_name)
        self.exhausted_models.add(model_name)
        self.daily_requests[model_name] = max(self.daily_requests.get(model_name, 0), self.rpd_limit)
        self._save()

    def is_available(self, model_name: str) -> bool:
        self._roll_day_if_needed()
        self.register_model(model_name)
        return (
            model_name not in self.exhausted_models
            and self.daily_requests.get(model_name, 0) < self.rpd_limit
        )

    def record_call(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int | None = None,
    ) -> None:
        self._roll_day_if_needed()
        self.register_model(model_name)
        now_ts = time.time()
        toks = int(total_tokens if total_tokens is not None else (input_tokens + output_tokens))

        self.daily_requests[model_name] = self.daily_requests.get(model_name, 0) + 1
        self.daily_tokens[model_name] = self.daily_tokens.get(model_name, 0) + toks
        if self.daily_requests[model_name] >= self.rpd_limit:
            self.exhausted_models.add(model_name)

        self._recent_calls.append((now_ts, toks, model_name))
        self._prune_window(now_ts)

        cur_rpm = sum(1 for _, _, m in self._recent_calls if m == model_name)
        cur_tpm = sum(t for _, t, m in self._recent_calls if m == model_name)
        self._pdf_peak_rpm = max(self._pdf_peak_rpm, cur_rpm)
        self._pdf_peak_tpm = max(self._pdf_peak_tpm, cur_tpm)
        self._pdf_calls += 1
        self._pdf_in_tokens += int(input_tokens)
        self._pdf_out_tokens += int(output_tokens)
        self._pdf_models_used[model_name] = self._pdf_models_used.get(model_name, 0) + 1
        self._save()

    def snapshot(self) -> dict[str, Any]:
        self._roll_day_if_needed()
        reset_secs = _seconds_until_next_pt_midnight()
        return {
            "day_pt": self.day_key,
            "reset_in": _format_duration(reset_secs),
            "rpd_limit": self.rpd_limit,
            "rpm_limit": self.rpm_limit,
            "tpm_limit": self.tpm_limit,
            "pdf_calls": self._pdf_calls,
            "pdf_input_tokens": self._pdf_in_tokens,
            "pdf_output_tokens": self._pdf_out_tokens,
            "pdf_total_tokens": self._pdf_in_tokens + self._pdf_out_tokens,
            "pdf_peak_rpm": self._pdf_peak_rpm,
            "pdf_peak_tpm": self._pdf_peak_tpm,
            "pdf_models_used": dict(self._pdf_models_used),
            "models": {
                m: {
                    "used": self.daily_requests.get(m, 0),
                    "limit": self.rpd_limit,
                    "tokens": self.daily_tokens.get(m, 0),
                    "exhausted": m in self.exhausted_models,
                }
                for m in self.models
            },
            "all_exhausted": all(not self.is_available(m) for m in self.models) if self.models else True,
        }

    def format_pdf_usage_text(self) -> str:
        snap = self.snapshot()
        lines = [
            f"• Gemini calls (this PDF): {snap['pdf_calls']}",
            f"• Tokens: {snap['pdf_input_tokens']:,} in / {snap['pdf_output_tokens']:,} out",
            f"• Peak RPM (last min): {snap['pdf_peak_rpm']} / {snap['rpm_limit']}",
            f"• Peak TPM (last min): {snap['pdf_peak_tpm']:,} / {snap['tpm_limit']:,}",
            f"• Daily Quota (RPD, resets in {snap['reset_in']}):",
        ]
        for m, info in snap["models"].items():
            flag = " [LIMIT HIT]" if info["exhausted"] else ""
            lines.append(f"  - {m}: {info['used']} / {info['limit']}{flag}")
        if snap["all_exhausted"]:
            lines.append(f"⛔ All top models hit daily quota — wait {snap['reset_in']} for reset.")
        return "\n".join(lines)

    def format_quota_command(self) -> str:
        snap = self.snapshot()
        now_ist = datetime.now(IST_TZ).strftime("%d %b, %I:%M %p IST")
        lines = [
            f"📊 Gemini Quota Status ({now_ist})",
            f"Reset window: in {snap['reset_in']} (midnight PT)",
            f"Limits per model: {snap['rpm_limit']} RPM | {snap['tpm_limit']:,} TPM | {snap['rpd_limit']} RPD",
            "",
        ]
        for m, info in snap["models"].items():
            status = "LIMIT HIT" if info["exhausted"] else "OK"
            lines.append(f"• {m}: {info['used']}/{info['limit']} RPD ({info['tokens']:,} tok) [{status}]")
        return "\n".join(lines)

    def _save(self) -> None:
        if not self.state_path:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "day_key": self.day_key,
                "daily_requests": self.daily_requests,
                "daily_tokens": self.daily_tokens,
                "exhausted_models": sorted(self.exhausted_models),
            }
            self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _load(self) -> None:
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if raw.get("day_key") != self.day_key:
            return
        for k, v in (raw.get("daily_requests") or {}).items():
            self.daily_requests[k] = int(v)
        for k, v in (raw.get("daily_tokens") or {}).items():
            self.daily_tokens[k] = int(v)
        self.exhausted_models = set(raw.get("exhausted_models") or [])
