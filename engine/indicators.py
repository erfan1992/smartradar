import numpy as np
import pandas as pd


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    out = df.copy()
    prev = out["Close"].shift(1)
    tr = pd.concat([
        out["High"] - out["Low"],
        (out["High"] - prev).abs(),
        (out["Low"] - prev).abs()
    ], axis=1).max(axis=1)
    out["ATR"] = tr.rolling(period).mean()
    return out


def confirmed_pivots(df, left=3, right=3):
    """Return pivots only after `right` later closed candles exist."""
    highs, lows = [], []
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    for i in range(left, len(df) - right):
        wh = h[i-left:i+right+1]
        wl = l[i-left:i+right+1]
        if h[i] == np.max(wh) and np.sum(wh == h[i]) == 1:
            highs.append({"i": i, "time": df.index[i].isoformat(), "price": float(h[i])})
        if l[i] == np.min(wl) and np.sum(wl == l[i]) == 1:
            lows.append({"i": i, "time": df.index[i].isoformat(), "price": float(l[i])})
    return highs, lows
