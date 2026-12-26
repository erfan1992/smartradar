from __future__ import annotations
import math
from .config import ATR_PERIOD, PIVOT_LEFT, PIVOT_RIGHT, MIN_SIGNAL_SCORE
from .indicators import add_atr, confirmed_pivots


def analyze(symbol, raw):
    """Conservative breakout/retest candidate generator; not a profitability claim.

    Strategy rules are unchanged from the original project. This version only
    adds explicit validation of the produced signal (finite entry/stop/targets,
    correct ordering, risk:reward) before anything is sent to Telegram.
    Only closed candles are used (the live candle is dropped in engine.data).
    """
    if raw is None or len(raw) < 60:
        return None
    df = add_atr(raw, ATR_PERIOD).dropna()
    if len(df) < 40:
        return None
    highs, lows = confirmed_pivots(df, PIVOT_LEFT, PIVOT_RIGHT)
    if len(highs) < 2 or len(lows) < 2:
        return None

    last = df.iloc[-1]
    prev = df.iloc[-2]
    atr = float(last["ATR"])
    close = float(last["Close"])
    if not math.isfinite(atr) or atr <= 0:
        return None
    if not math.isfinite(close):
        return None

    recent_high = max(p["price"] for p in highs[-3:])
    recent_low = min(p["price"] for p in lows[-3:])
    direction = None
    # Require a closed-candle close outside the recent confirmed structure.
    if close > recent_high and float(prev["Close"]) <= recent_high:
        direction = "BUY"
    elif close < recent_low and float(prev["Close"]) >= recent_low:
        direction = "SELL"
    if not direction:
        return None

    # Score is a transparent rule score, not a neural-network probability.
    score = 5
    body = abs(float(last["Close"]) - float(last["Open"]))
    if body >= 0.5 * atr:
        score += 1
    if float(last["Volume"]) > float(df["Volume"].tail(20).median()):
        score += 1
    if direction == "BUY" and float(last["Close"]) > float(last["Open"]):
        score += 1
    if direction == "SELL" and float(last["Close"]) < float(last["Open"]):
        score += 1
    if score < MIN_SIGNAL_SCORE:
        return None

    entry = close
    stop = entry - 1.5 * atr if direction == "BUY" else entry + 1.5 * atr
    risk = abs(entry - stop)
    if risk <= 0 or not math.isfinite(risk):
        return None
    sign = 1 if direction == "BUY" else -1
    targets = [entry + sign * risk * r for r in (1, 2, 3)]

    # --- Validation: only a complete, correctly ordered signal may be sent ---
    values = [entry, stop, *targets]
    if not all(math.isfinite(v) for v in values):
        return None
    if direction == "BUY":
        if not (stop < entry < targets[0] < targets[1] < targets[2]):
            return None
    else:
        if not (stop > entry > targets[0] > targets[1] > targets[2]):
            return None
    rr = [round(abs(t - entry) / risk, 2) for t in targets]

    return {
        "direction": direction,
        "signal_time": df.index[-1].isoformat(),
        "entry": round(entry, 8),
        "stop": round(stop, 8),
        "targets": [round(x, 8) for x in targets],
        "risk_reward": rr,
        "score": score,
        "strategy": "confirmed_structure_breakout_v1",
        "atr": round(atr, 8),
    }
