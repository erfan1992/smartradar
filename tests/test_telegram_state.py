"""Tests for the save_state fix, Telegram delivery, and duplicate guard."""
from pathlib import Path
from unittest.mock import patch

import pytest
import requests

from engine.state import load_state, save_state, signal_key, already_sent, mark_sent
from telegram.sender import TelegramError, build_signal_text, send_signal, _check


SIGNAL = {
    "direction": "BUY",
    "signal_time": "2026-12-26T10:15:00+00:00",
    "entry": 100.0,
    "stop": 98.5,
    "targets": [101.5, 103.0, 104.5],
    "risk_reward": [1.0, 2.0, 3.0],
    "score": 8,
    "strategy": "confirmed_structure_breakout_v1",
}


def test_save_state_roundtrip(tmp_path):
    path = tmp_path / "state.json"
    state = {"sent": {"A:BUY:t": "now"}, "signals": []}
    save_state(state, path)  # must accept (state, path) — the original bug
    assert load_state(path) == state


def test_save_state_missing_argument_regression(tmp_path):
    # Old buggy call save_state(path) must be impossible to repeat silently:
    path = tmp_path / "state.json"
    with pytest.raises(TypeError):
        save_state(path)  # noqa: the original crash


def test_signal_key_unique_per_symbol_direction_candle():
    k1 = signal_key("XAUUSD", "BUY", "2026-12-26T10:15:00+00:00")
    k2 = signal_key("XAUUSD", "BUY", "2026-12-26T10:20:00+00:00")
    k3 = signal_key("EURUSD", "BUY", "2026-12-26T10:15:00+00:00")
    assert len({k1, k2, k3}) == 3


def test_duplicate_guard_survives_reload(tmp_path):
    path = tmp_path / "state.json"
    state = load_state(path)
    key = signal_key("BTCUSD", "SELL", "2026-12-26T10:15:00+00:00")
    assert not already_sent(state, key)
    mark_sent(state, key, "2026-12-26T10:16:00+00:00")
    save_state(state, path)
    reloaded = load_state(path)  # simulates the next GitHub Actions run
    assert already_sent(reloaded, key)


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {"ok": True}

    def json(self):
        return self._payload


def test_send_signal_text_only_without_frame():
    with patch("telegram.sender.requests.post", return_value=FakeResponse()) as post:
        assert send_signal("TOKEN", "123", "XAUUSD", SIGNAL) is True
    url = post.call_args[0][0]
    assert url.endswith("/sendMessage") and "123" in post.call_args.kwargs["data"]["chat_id"]


def test_send_signal_never_leaks_token_on_error():
    bad = FakeResponse(401, {"ok": False, "description": "Unauthorized"})
    with patch("telegram.sender.requests.post", return_value=bad):
        with pytest.raises(TelegramError) as excinfo:
            send_signal("SECRET-TOKEN-XYZ", "123", "XAUUSD", SIGNAL)
    assert "SECRET-TOKEN-XYZ" not in str(excinfo.value)


def test_send_signal_network_error_is_typed_and_token_free():
    with patch("telegram.sender.requests.post", side_effect=requests.ConnectionError("boom")):
        with pytest.raises(TelegramError) as excinfo:
            send_signal("SECRET-TOKEN-XYZ", "123", "XAUUSD", SIGNAL)
    assert "SECRET-TOKEN-XYZ" not in str(excinfo.value)


def test_check_rejects_non_ok_payload():
    with pytest.raises(TelegramError):
        _check(FakeResponse(200, {"ok": False, "description": "chat not found"}), "sendMessage")


def test_signal_text_contains_required_fields():
    text = build_signal_text("XAUUSD", SIGNAL)
    for needle in ("XAUUSD", "100.0", "98.5", "101.5", "103.0", "104.5", "R:R"):
        assert needle in text


def test_scan_symbol_failed_send_is_not_marked_sent(tmp_path):
    """A failed Telegram send must not be recorded as sent (retry next run),
    and must not raise (other symbols keep scanning)."""
    import smart_radar

    path = tmp_path / "state.json"
    state = load_state(path)
    frame = object()  # analyze/fetch are patched below

    with patch.object(smart_radar, "fetch_ohlcv", return_value=frame), \
         patch.object(smart_radar, "analyze", return_value=dict(SIGNAL)), \
         patch.object(smart_radar, "send_signal", side_effect=TelegramError("down")):
        status = smart_radar.scan_symbol("XAUUSD", "GC=F", state, path, "tok", "1", True)
    assert status == "telegram_failed"
    key = signal_key("XAUUSD", "BUY", SIGNAL["signal_time"])
    assert not already_sent(state, key)


def test_scan_symbol_duplicate_skipped_without_send(tmp_path):
    import smart_radar

    path = tmp_path / "state.json"
    state = load_state(path)
    mark_sent(state, signal_key("XAUUSD", "BUY", SIGNAL["signal_time"]), "t0")
    save_state(state, path)

    with patch.object(smart_radar, "fetch_ohlcv", return_value=object()), \
         patch.object(smart_radar, "analyze", return_value=dict(SIGNAL)), \
         patch.object(smart_radar, "send_signal") as sender:
        status = smart_radar.scan_symbol("XAUUSD", "GC=F", state, path, "tok", "1", True)
    assert status == "duplicate_skipped"
    sender.assert_not_called()


def test_one_symbol_error_does_not_stop_others(tmp_path):
    """If fetch/analyze raises for one symbol, the loop continues."""
    import smart_radar

    path = tmp_path / "state.json"
    state = load_state(path)

    def fetch(ticker, **kw):
        if ticker == "BAD":
            raise RuntimeError("boom")
        return object()

    with patch.object(smart_radar, "fetch_ohlcv", side_effect=fetch), \
         patch.object(smart_radar, "analyze", return_value=None):
        counts = []
        for symbol, ticker in (("BAD", "BAD"), ("OK", "OK")):
            try:
                counts.append(smart_radar.scan_symbol(symbol, ticker, state, path, "t", "1", False))
            except Exception:
                counts.append("error")
    assert counts == ["error", "no_signal"]


def test_no_automatic_order_execution_anywhere():
    """The project must contain no order/trade execution code or endpoints."""
    root = Path(__file__).resolve().parents[1]
    forbidden = [
        "create_order", "place_order", "submit_order", "send_order",
        "/v1/order", "market_order", "limit_order", "execute_trade",
        "ccxt", "binance.client", "mt5", "MetaTrader5",
    ]
    for py in root.rglob("*.py"):
        if ".git" in py.parts or "tests" in py.parts:
            continue
        text = py.read_text(encoding="utf-8", errors="ignore").lower()
        for needle in forbidden:
            assert needle.lower() not in text, f"{needle!r} found in {py}"
