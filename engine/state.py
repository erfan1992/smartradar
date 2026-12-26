import json
from pathlib import Path


def load_state(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return {"sent": {}, "signals": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("sent", {})
        data.setdefault("signals", [])
        return data
    except Exception:
        # Preserve corrupt state for diagnosis; start a fresh in-memory state.
        backup = path.with_suffix(".corrupt.json")
        path.replace(backup)
        return {"sent": {}, "signals": []}


def save_state(state, path: Path):
    """Persist state atomically. Signature: save_state(state, path)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def signal_key(symbol: str, direction: str, signal_time: str) -> str:
    """Unique ID for one signal on one closed candle of one symbol.

    The same closed candle must never be sent twice, even across reruns.
    """
    return f"{symbol}:{direction}:{signal_time}"


def already_sent(state, key: str) -> bool:
    return key in state.get("sent", {})


def mark_sent(state, key: str, sent_at_iso: str) -> None:
    state.setdefault("sent", {})[key] = sent_at_iso
