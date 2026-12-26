"""Telegram delivery for Smart Radar signals.

Security rules:
- The bot token is read from GitHub Secrets (env vars) and is NEVER logged,
  printed, or included in exception messages.
- Only the configured chat_id is used; nothing is broadcast elsewhere.
- Only sendMessage / sendPhoto endpoints are used. No trading endpoints.
"""
from __future__ import annotations

import io
import logging

import requests

LOG = logging.getLogger(__name__)
API_BASE = "https://api.telegram.org"


class TelegramError(RuntimeError):
    """Telegram API failure. The message never contains the bot token."""


def _api_url(token: str, method: str) -> str:
    return f"{API_BASE}/bot{token}/{method}"


def _check(response: requests.Response, what: str) -> dict:
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if response.status_code >= 400 or not payload.get("ok"):
        # Deliberately do NOT include the request URL (it contains the token).
        desc = payload.get("description", f"HTTP {response.status_code}")
        raise TelegramError(f"Telegram {what} failed: {desc}")
    return payload


def build_signal_text(symbol, signal) -> str:
    direction = "خرید" if signal["direction"] == "BUY" else "فروش"
    targets = signal["targets"]
    rr = signal.get("risk_reward") or []
    rr_text = f" | R:R = 1:{rr[0]} / 1:{rr[1]} / 1:{rr[2]}" if len(rr) == 3 else ""
    return (
        f"🚨 SMART RADAR | سیگنال تأییدشده\n"
        f"نماد: {symbol}\nجهت: {direction}\n"
        f"تایم‌فریم: 5 دقیقه\n"
        f"ورود مرجع: {signal['entry']}\nحد ضرر: {signal['stop']}\n"
        f"TP1: {targets[0]}\nTP2: {targets[1]}\nTP3: {targets[2]}{rr_text}\n"
        f"امتیاز قوانین: {signal['score']}/9\n"
        f"زمان کندل بسته‌شده: {signal['signal_time']}\n"
        f"استراتژی: {signal['strategy']}\n"
        f"این پیام صرفاً تحلیل است، توصیه مالی نیست و هیچ معامله‌ای اجرا نمی‌شود."
    )


def render_chart_png(frame, signal) -> bytes | None:
    """Render a small M5 chart image when matplotlib is available.

    Returns None if charting is unavailable; the caller then sends text only.
    Only closed candles (already provided in `frame`) are drawn.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    try:
        tail = frame.tail(120)
        fig, ax = plt.subplots(figsize=(10, 4.5), dpi=110)
        ax.plot(tail.index, tail["Close"], color="#1565c0", linewidth=1.1, label="Close (closed candles)")
        entry, stop = signal["entry"], signal["stop"]
        for y, color, lab in [(entry, "#2e7d32", "Entry ref"), (stop, "#c62828", "Stop"),
                              (signal["targets"][0], "#ef6c00", "TP1")]:
            ax.axhline(y, color=color, linewidth=0.9, linestyle="--")
            ax.text(tail.index[0], y, f" {lab}: {y}", color=color, fontsize=8, va="bottom")
        ax.set_title(f"{signal.get('symbol', '')} M5 | {signal['direction']} | candle {signal['signal_time']}")
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        return buf.getvalue()
    except Exception as exc:  # chart failure must never block the text signal
        LOG.warning("Chart rendering failed (%s); sending text only", exc)
        return None


def send_signal(token, chat_id, symbol, signal, frame=None) -> bool:
    """Send one confirmed signal to the configured chat only.

    Sends the chart photo (with the signal text as caption) when a chart can
    be rendered from the closed-candle frame; otherwise sends text only.
    Returns True on success. Raises TelegramError on API failure — the caller
    must then NOT mark the signal as sent, so it can be retried next run.
    The token is never logged or included in errors.
    """
    if not token or not chat_id:
        raise TelegramError("Telegram token/chat_id missing (check GitHub Secrets).")
    text = build_signal_text(symbol, signal)
    image = render_chart_png(frame, signal) if frame is not None else None
    try:
        if image:
            response = requests.post(
                _api_url(token, "sendPhoto"),
                data={"chat_id": chat_id, "caption": text[:1000]},
                files={"photo": ("smart_radar_chart.png", image, "image/png")},
                timeout=30,
            )
        else:
            response = requests.post(
                _api_url(token, "sendMessage"),
                data={"chat_id": chat_id, "text": text},
                timeout=20,
            )
    except requests.RequestException as exc:
        raise TelegramError(f"Telegram network error: {exc.__class__.__name__}") from None
    _check(response, "sendPhoto" if image else "sendMessage")
    return True


def send_test_message(token, chat_id) -> bool:
    """Send a short test message (used only when explicitly requested)."""
    if not token or not chat_id:
        raise TelegramError("Telegram token/chat_id missing (check GitHub Secrets).")
    text = "✅ SMART RADAR | پیام آزمایشی اتصال تلگرام\nارسال واقعی سیگنال فعال است. هیچ معامله‌ای اجرا نمی‌شود."
    try:
        response = requests.post(
            _api_url(token, "sendMessage"),
            data={"chat_id": chat_id, "text": text},
            timeout=20,
        )
    except requests.RequestException as exc:
        raise TelegramError(f"Telegram network error: {exc.__class__.__name__}") from None
    _check(response, "sendMessage (test)")
    return True
