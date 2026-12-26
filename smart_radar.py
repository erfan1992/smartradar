#!/usr/bin/env python3
"""Smart Radar: multi-market M5 scanner with research-only learning/evaluation.

Signals only. No order execution. Uses Yahoo Finance (no market-data API key).
Telegram delivery is optional and should be enabled only after validation.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

from engine.config import SYMBOLS, INTERVAL, PERIOD, MIN_BARS, STALE_MINUTES, SCAN_PAUSE
from engine.data import fetch_ohlcv
from engine.strategy import analyze
from engine.state import load_state, save_state
from telegram.sender import send_signal

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger("smartradar")


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    state_path = ROOT / "data" / "state.json"
    state = load_state(state_path)
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    telegram_enabled = os.getenv("TELEGRAM_ENABLED", "false").lower() == "true"

    if telegram_enabled and (not token or not chat_id):
        LOG.error("TELEGRAM_ENABLED=true but Telegram secrets are missing.")
        return 2

    LOG.info("Starting Smart Radar | timeframe=%s | markets=%d", INTERVAL, len(SYMBOLS))
    sent_count = 0
    for symbol, ticker in SYMBOLS.items():
        try:
            frame = fetch_ohlcv(
                ticker=ticker,
                period=PERIOD,
                interval=INTERVAL,
                min_bars=MIN_BARS,
                stale_minutes=STALE_MINUTES,
            )
            if frame is None:
                LOG.info("%s: no fresh usable data", symbol)
                continue

            result = analyze(symbol, frame)
            if not result:
                continue

            signal_key = f"{symbol}:{result['direction']}:{result['signal_time']}"
            if signal_key in state["sent"]:
                LOG.info("%s: duplicate skipped", symbol)
                continue

            # Store a research record even when Telegram is disabled.
            state["signals"].append({
                "symbol": symbol,
                "ticker": ticker,
                "direction": result["direction"],
                "signal_time": result["signal_time"],
                "entry_reference": result["entry"],
                "stop": result["stop"],
                "targets": result["targets"],
                "score": result["score"],
                "strategy": result["strategy"],
                "created_at": utc_iso(),
                "telegram_sent": False,
            })
            state["signals"] = state["signals"][-2000:]

            if telegram_enabled:
                send_signal(token, chat_id, symbol, result)
                state["sent"][signal_key] = utc_iso()
                state["signals"][-1]["telegram_sent"] = True
                sent_count += 1
            else:
                LOG.info("%s %s candidate (Telegram disabled)", symbol, result["direction"])

        except Exception:
            LOG.exception("Scan failed for %s (%s)", symbol, ticker)
        finally:
            save_state(state_path)
        time.sleep(SCAN_PAUSE)

    save_state(state_path)
    LOG.info("Scan complete | telegram_sent=%d", sent_count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
