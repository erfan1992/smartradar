#!/usr/bin/env python3
"""Smart Radar: multi-market M5 scanner with research-only learning/evaluation.

Signals only. No order execution, no broker/exchange connection.
Uses Yahoo Finance (no market-data API key). Telegram delivery is enabled
via the TELEGRAM_ENABLED variable and the TELEGRAM_BOT_TOKEN /
TELEGRAM_CHAT_ID GitHub Secrets; the token is never logged.
"""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from engine.config import SYMBOLS, INTERVAL, PERIOD, MIN_BARS, STALE_MINUTES, SCAN_PAUSE
from engine.data import fetch_ohlcv
from engine.strategy import analyze
from engine.state import load_state, save_state, signal_key, already_sent, mark_sent
from telegram.sender import send_signal

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger("smartradar")


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def scan_symbol(symbol, ticker, state, state_path, token, chat_id, telegram_enabled) -> str:
    """Scan one symbol. Returns a short status string; never raises.

    A failure for one symbol (stale/closed market, network, Telegram) is
    isolated: the scan of all other symbols always continues.
    """
    frame = fetch_ohlcv(
        ticker=ticker,
        period=PERIOD,
        interval=INTERVAL,
        min_bars=MIN_BARS,
        stale_minutes=STALE_MINUTES,
    )
    if frame is None:
        return "no_fresh_data"

    result = analyze(symbol, frame)
    if not result:
        return "no_signal"

    key = signal_key(symbol, result["direction"], result["signal_time"])
    if already_sent(state, key):
        return "duplicate_skipped"

    record = {
        "symbol": symbol,
        "ticker": ticker,
        "direction": result["direction"],
        "signal_time": result["signal_time"],
        "entry_reference": result["entry"],
        "stop": result["stop"],
        "targets": result["targets"],
        "risk_reward": result.get("risk_reward"),
        "score": result["score"],
        "strategy": result["strategy"],
        "signal_key": key,
        "created_at": utc_iso(),
        "telegram_sent": False,
    }

    if telegram_enabled:
        # Send first; only a successful send is recorded as sent. On failure
        # the record stays unsent and will be retried on the next run, while
        # the rest of the scan continues unaffected.
        try:
            send_signal(token, chat_id, symbol, result, frame=frame)
        except Exception as exc:
            LOG.error("%s: Telegram delivery failed (%s); will retry next run", symbol, exc)
            record["telegram_error"] = str(exc)
            state["signals"].append(record)
            state["signals"] = state["signals"][-2000:]
            save_state(state, state_path)
            return "telegram_failed"
        record["telegram_sent"] = True
        state["signals"].append(record)
        state["signals"] = state["signals"][-2000:]
        mark_sent(state, key, utc_iso())
        save_state(state, state_path)
        return "sent"
    else:
        # Telegram disabled: keep one research record per unique signal,
        # but never create duplicate records on reruns.
        state["signals"].append(record)
        state["signals"] = state["signals"][-2000:]
        mark_sent(state, key, utc_iso())
        save_state(state, state_path)
        LOG.info("%s %s candidate (Telegram disabled)", symbol, result["direction"])
        return "candidate_only"


def main() -> int:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    state_path = ROOT / "data" / "state.json"
    state = load_state(state_path)
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    telegram_enabled = os.getenv("TELEGRAM_ENABLED", "true").lower() == "true"

    if telegram_enabled and (not token or not chat_id):
        LOG.error("TELEGRAM_ENABLED=true but Telegram secrets are missing.")
        return 2

    LOG.info("Starting Smart Radar | timeframe=%s | markets=%d | telegram=%s",
             INTERVAL, len(SYMBOLS), "on" if telegram_enabled else "off")
    counts = {"sent": 0, "candidate_only": 0, "duplicate_skipped": 0,
              "telegram_failed": 0, "no_fresh_data": 0, "no_signal": 0, "error": 0}
    for symbol, ticker in SYMBOLS.items():
        try:
            status = scan_symbol(symbol, ticker, state, state_path, token, chat_id, telegram_enabled)
            counts[status] = counts.get(status, 0) + 1
            if status in ("sent", "candidate_only", "duplicate_skipped"):
                LOG.info("%s: %s", symbol, status)
        except Exception:
            # One symbol must never stop the scan of the others.
            counts["error"] += 1
            LOG.exception("Scan failed for %s (%s)", symbol, ticker)
        finally:
            # Correct call: save_state(state, path) — definition in engine/state.py.
            try:
                save_state(state, state_path)
            except Exception:
                LOG.exception("Failed to persist state after %s", symbol)
        time.sleep(SCAN_PAUSE)

    save_state(state, state_path)
    LOG.info("Scan complete | telegram_sent=%d | %s", counts["sent"], counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
