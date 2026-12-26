"""Simple chronological event backtest; use only for preliminary research."""
from dataclasses import dataclass


@dataclass
class Trade:
    direction: str
    entry: float
    stop: float
    target: float
    result_r: float


def summarize(trades):
    if not trades:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "net_r": 0.0}
    wins = [t.result_r for t in trades if t.result_r > 0]
    losses = [-t.result_r for t in trades if t.result_r < 0]
    gross_loss = sum(losses)
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades),
        "profit_factor": (sum(wins) / gross_loss) if gross_loss else float("inf"),
        "net_r": sum(t.result_r for t in trades),
    }


def walk_forward_labels(df, signals):
    """Evaluate a signal on subsequent bars; stop-first on same-bar ambiguity."""
    trades = []
    for sig in signals:
        i = sig["index"]
        entry = float(df["Open"].iloc[i + 1]) if i + 1 < len(df) else None
        if entry is None:
            continue
        stop = float(sig["stop"])
        target = float(sig["target"])
        risk = abs(entry - stop)
        if risk <= 0:
            continue
        direction = sig["direction"]
        result = None
        for j in range(i + 1, len(df)):
            hi, lo = float(df["High"].iloc[j]), float(df["Low"].iloc[j])
            if direction == "BUY":
                hit_stop, hit_target = lo <= stop, hi >= target
            else:
                hit_stop, hit_target = hi >= stop, lo <= target
            if hit_stop:
                result = -1.0
                break
            if hit_target:
                result = abs(target - entry) / risk
                break
        if result is not None:
            trades.append(Trade(direction, entry, stop, target, result))
    return summarize(trades)
