import os
import json
import time
import logging
from pathlib import Path
from datetime import datetime, timezone

import requests
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / "state.json"
CHART_DIR = ROOT / "charts"
CHART_DIR.mkdir(exist_ok=True)

# ===== تایم‌فریم اصلی نمودار و خطوط روند (همان 5 دقیقه) =====
INTERVAL = "15m"
PERIOD = "1mo"

# ===== تایم‌فریم فقط برای باکس سبز (S1) و قرمز (R1) =====
# گزینه‌ها: "1h" یا "4h"
SR_TIMEFRAME = "4h"

MIN_BARS = 100
PIVOT_LEFT = 2
PIVOT_RIGHT = 2
ATR_PERIOD = 14
BREAKOUT_BUFFER_ATR = 0.08
RANGE_SLOPE_ATR_LIMIT = 0.50
MAX_SETUP_AGE_HOURS = 36
MAX_TREND_AGE_HOURS = 72
EXTEND_BARS = 5

# تنظیمات دانلود تایم‌فریم باکس‌ها
if SR_TIMEFRAME == "1h":
    SR_INTERVAL = "1h"
    SR_PERIOD = "60d"
    SR_RESAMPLE = None
elif SR_TIMEFRAME == "4h":
    SR_INTERVAL = "1h"
    SR_PERIOD = "1y"
    SR_RESAMPLE = "4h"
else:
    SR_INTERVAL = INTERVAL
    SR_PERIOD = PERIOD
    SR_RESAMPLE = None

SYMBOLS = {
    "XAUUSD": "GC=F", "XAGUSD": "SI=F",
    "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X", "AUDUSD": "AUDUSD=X",
    "USDCAD": "CAD=X", "USDCHF": "CHF=X",
    "NZDUSD": "NZDUSD=X", "EURJPY": "EURJPY=X",
    "GBPJPY": "GBPJPY=X",
    "US30": "^DJI", "NAS100": "^NDX", "SPX500": "^GSPC",
    "GER40": "^GDAXI", "UK100": "^FTSE", "JP225": "^N225",
    "BTCUSD": "BTC-USD", "ETHUSD": "ETH-USD",
    "SOLUSD": "SOL-USD", "BNBUSD": "BNB-USD",
    "XRPUSD": "XRP-USD", "ADAUSD": "ADA-USD",
    "DOGEUSD": "DOGE-USD", "LTCUSD": "LTC-USD",
    "GRAMUSD": "GRAM-USD",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

def utc_now():
    return datetime.now(timezone.utc)

def iso_now():
    return utc_now().isoformat()

def parse_time(value):
    try:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert("UTC")
    except Exception:
        return None

def load_state():
    if not STATE_FILE.exists():
        return {"setups": {}, "trends": {}, "sent": {}}
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        data.setdefault("setups", {})
        data.setdefault("trends", {})
        data.setdefault("sent", {})
        return data
    except Exception as exc:
        logging.error("Could not read state.json: %s", exc)
        return {"setups": {}, "trends": {}, "sent": {}}

def save_state(state):
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_FILE)

def fetch_data(ticker):
    try:
        df = yf.download(ticker, period=PERIOD, interval=INTERVAL,
                         auto_adjust=False, progress=False, threads=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        required = ["Open", "High", "Low", "Close", "Volume"]
        if not all(c in df.columns for c in required):
            return None
        df = df[required].copy().dropna(subset=["Open", "High", "Low", "Close"])
        df.index = pd.to_datetime(df.index, utc=True)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        if len(df) > 1:
            df = df.iloc[:-1].copy()
        if len(df) < MIN_BARS:
            return None
        if (utc_now() - df.index[-1].to_pydatetime()).total_seconds() > 30 * 60:
            logging.info("Stale data rejected: %s", ticker)
            return None
        return df
    except Exception as exc:
        logging.warning("Download failed %s: %s", ticker, exc)
        return None

def fetch_htf_sr(ticker):
    """محاسبه باکس S1/R1 از تایم‌فریم بالاتر"""
    try:
        df = yf.download(ticker, period=SR_PERIOD, interval=SR_INTERVAL,
                         auto_adjust=False, progress=False, threads=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        required = ["Open", "High", "Low", "Close", "Volume"]
        if not all(c in df.columns for c in required):
            return None
        df = df[required].copy().dropna(subset=["Open", "High", "Low", "Close"])
        df.index = pd.to_datetime(df.index, utc=True)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        if len(df) > 1:
            df = df.iloc[:-1].copy()
        if SR_RESAMPLE:
            df = df.resample(SR_RESAMPLE, label="left", closed="left").agg({
                "Open": "first", "High": "max", "Low": "min",
                "Close": "last", "Volume": "sum"
            }).dropna(subset=["Open", "High", "Low", "Close"])
            if len(df) > 1:
                df = df.iloc[:-1].copy()
        if len(df) < 30:
            return None
        df = add_indicators(df)
        highs, lows = confirmed_pivots(df, left=2, right=2)
        if len(highs) < 3 or len(lows) < 3:
            return None
        hs, ls = highs[-3:], lows[-3:]
        return {
            "timeframe": SR_TIMEFRAME,
            "res_high": float(np.max([p["price"] for p in hs])),
            "res_low": float(np.min([p["price"] for p in hs])),
            "sup_high": float(np.max([p["price"] for p in ls])),
            "sup_low": float(np.min([p["price"] for p in ls])),
        }
    except Exception as exc:
        logging.warning("HTF SR failed %s: %s", ticker, exc)
        return None

def add_indicators(df):
    out = df.copy()
    prev_close = out["Close"].shift(1)
    tr = pd.concat([
        out["High"] - out["Low"],
        (out["High"] - prev_close).abs(),
        (out["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    out["ATR"] = tr.rolling(ATR_PERIOD).mean()
    return out

def confirmed_pivots(df, left=PIVOT_LEFT, right=PIVOT_RIGHT):
    highs, lows = [], []
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    for i in range(left, len(df) - right):
        if h[i] >= np.max(h[i-left:i+right+1]) and \
           np.sum(h[i] == h[i-left:i+right+1]) == 1:
            highs.append({"i": i, "time": df.index[i].isoformat(), "price": float(h[i]), "label": "HH"})
        if l[i] <= np.min(l[i-left:i+right+1]) and \
           np.sum(l[i] == l[i-left:i+right+1]) == 1:
            lows.append({"i": i, "time": df.index[i].isoformat(), "price": float(l[i]), "label": "LL"})
    for idx in range(1, len(highs)):
        highs[idx]["label"] = "HH" if highs[idx]["price"] > highs[idx-1]["price"] else "LH"
    for idx in range(1, len(lows)):
        lows[idx]["label"] = "HL" if lows[idx]["price"] > lows[idx-1]["price"] else "LL"
    if highs:
        highs[0]["label"] = "HH"
    if lows:
        lows[0]["label"] = "LL"
    return highs, lows

def line_slope_atr(p1, p2, atr):
    t1, t2 = parse_time(p1["time"]), parse_time(p2["time"])
    if t1 is None or t2 is None or t2 == t1:
        return 0.0
    dt_hours = (t2 - t1).total_seconds() / 3600.0
    if dt_hours == 0:
        return 0.0
    return (float(p2["price"]) - float(p1["price"])) / dt_hours / max(atr, 1e-9)

def trendline_value_at(points, when):
    if not points or len(points) < 2:
        return None
    p1, p2 = points[-2], points[-1]
    t1, t2 = parse_time(p1["time"]), parse_time(p2["time"])
    t = parse_time(when)
    if t1 is None or t2 is None or t is None or t2 == t1:
        return None
    slope = (float(p2["price"]) - float(p1["price"])) / (t2 - t1).total_seconds()
    return float(p2["price"]) + slope * (t - t2).total_seconds()

def classify_pattern(highs, lows, atr):
    if len(highs) < 3 or len(lows) < 3:
        return None
    hs, ls = highs[-3:], lows[-3:]
    hvals = np.array([p["price"] for p in hs], dtype=float)
    lvals = np.array([p["price"] for p in ls], dtype=float)
    dr_slope = line_slope_atr(hs[-2], hs[-1], atr)
    ds_slope = line_slope_atr(ls[-2], ls[-1], atr)
    limit = RANGE_SLOPE_ATR_LIMIT
    if dr_slope > limit * 0.1 and ds_slope > limit * 0.1 and lvals[-1] > lvals[0]:
        return "Uptrend"
    if dr_slope < -limit * 0.1 and ds_slope < -limit * 0.1 and hvals[-1] < hvals[0]:
        return "Downtrend"
    h_flat = (np.max(hvals) - np.min(hvals)) <= limit * atr
    l_flat = (np.max(lvals) - np.min(lvals)) <= limit * atr
    if h_flat and l_flat:
        return "Sideways"
    if (dr_slope <= 0 and ds_slope >= 0) or (dr_slope >= 0 and ds_slope <= 0):
        return "Sideways"
    return "Sideways"

def detect_structure(df, highs, lows, htf_sr=None):
    if len(highs) < 3 or len(lows) < 3:
        return None
    atr = float(df["ATR"].iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        return None
    kind = classify_pattern(highs, lows, atr)
    if not kind:
        return None
    hs, ls = highs[-3:], lows[-3:]
    return {
        "kind": kind,
        "resistance": float(np.mean([p["price"] for p in hs])),
        "support": float(np.mean([p["price"] for p in ls])),
        "res_high": float(np.max([p["price"] for p in hs])),
        "res_low": float(np.min([p["price"] for p in hs])),
        "sup_high": float(np.max([p["price"] for p in ls])),
        "sup_low": float(np.min([p["price"] for p in ls])),
        "atr": atr,
        "formed_at": df.index[-1].isoformat(),
        "res_points": hs,
        "sup_points": ls,
        "htf_sr": htf_sr,
    }

def find_new_breakout(df, structure):
    if not structure:
        return None
    atr = structure["atr"]
    buffer = BREAKOUT_BUFFER_ATR * atr
    res_points = structure.get("res_points", [])
    sup_points = structure.get("sup_points", [])
    htf_sr = structure.get("htf_sr")
    if htf_sr:
        res_level = htf_sr["res_high"]
        sup_level = htf_sr["sup_low"]
    else:
        res_level = structure["res_high"]
        sup_level = structure["sup_low"]

    check_bars = min(PIVOT_RIGHT + 1, len(df) - 1)
    for offset in range(check_bars - 1, -1, -1):
        idx = len(df) - 1 - offset
        if idx < 1:
            continue
        when = df.index[idx]
        prev_when = df.index[idx - 1]
        close = float(df["Close"].iloc[idx])
        prev_close = float(df["Close"].iloc[idx - 1])

        dr_now = trendline_value_at(res_points, when)
        dr_prev = trendline_value_at(res_points, prev_when)
        ds_now = trendline_value_at(sup_points, when)
        ds_prev = trendline_value_at(sup_points, prev_when)

        long_break = False
        if dr_now is not None and dr_prev is not None:
            if close > dr_now + buffer and prev_close <= dr_prev + buffer:
                long_break = True
        if close > res_level + buffer and prev_close <= res_level + buffer:
            long_break = True

        if long_break:
            return {
                "direction": "LONG", "phase": "WAIT_HIGHER_HIGH",
                "breakout_time": when.isoformat(),
                "breakout_close": close,
                "structure": structure, "created_at": iso_now()
            }

        short_break = False
        if ds_now is not None and ds_prev is not None:
            if close < ds_now - buffer and prev_close >= ds_prev - buffer:
                short_break = True
        if close < sup_level - buffer and prev_close >= sup_level - buffer:
            short_break = True

        if short_break:
            return {
                "direction": "SHORT", "phase": "WAIT_LOWER_LOW",
                "breakout_time": when.isoformat(),
                "breakout_close": close,
                "structure": structure, "created_at": iso_now()
            }
    return None

def get_pivots_after(pivots, timestamp):
    base = parse_time(timestamp)
    return [p for p in pivots if parse_time(p["time"]) is not None and parse_time(p["time"]) > base]

def build_chart(symbol, df, direction, signal_time, trend_points, structure):
    path = CHART_DIR / f"{symbol}_{direction}_{int(time.time())}.png"
    data = df.tail(100).copy()
    fig, ax = plt.subplots(figsize=(13, 7), dpi=150)
    fig.patch.set_facecolor("#07111d")
    ax.set_facecolor("#07111d")
    x = mdates.date2num(data.index.to_pydatetime())
    width = (x[1] - x[0]) * 0.62 if len(x) > 1 else 0.002

    bar_step = (x[-1] - x[-2]) if len(x) > 1 else 0.002
    extend = EXTEND_BARS * bar_step

    for xi, (_, row) in zip(x, data.iterrows()):
        up = row["Close"] >= row["Open"]
        color = "#00d39a" if up else "#ff5364"
        ax.vlines(xi, row["Low"], row["High"], color=color, linewidth=1.0)
        lower = min(row["Open"], row["Close"])
        height = max(abs(row["Close"] - row["Open"]), 1e-8)
        ax.add_patch(Rectangle((xi-width/2, lower), width, height,
                               facecolor=color, edgecolor=color, linewidth=0.6))

    if structure:
        x0, x1 = x[0], x[-1]
        sr = structure.get("htf_sr") or structure
        tf_label = f" ({structure['htf_sr']['timeframe']})" if structure.get("htf_sr") else ""
        ax.add_patch(Rectangle((x0, sr["sup_low"]), x1-x0,
                               sr["sup_high"]-sr["sup_low"],
                               facecolor="#00d39a", alpha=0.12, edgecolor="#00d39a", linewidth=0.8))
        ax.add_patch(Rectangle((x0, sr["res_low"]), x1-x0,
                               sr["res_high"]-sr["res_low"],
                               facecolor="#ff5364", alpha=0.12, edgecolor="#ff5364", linewidth=0.8))
        ax.text(x1, sr["sup_high"], f"S1{tf_label}\n{sr['sup_low']:.4f}\n{sr['sup_high']:.4f}",
                color="#00d39a", fontsize=8, va="bottom", ha="left")
        ax.text(x1, sr["res_high"], f"R1{tf_label}\n{sr['res_low']:.4f}\n{sr['res_high']:.4f}",
                color="#ff5364", fontsize=8, va="top", ha="left")
        for pts, col, lbl in [(structure["res_points"], "#ff5364", "DR"),
                              (structure["sup_points"], "#00d39a", "DS")]:
            if len(pts) >= 2:
                p1, p2 = pts[-2], pts[-1]
                t1, t2 = parse_time(p1["time"]), parse_time(p2["time"])
                if t1 is None or t2 is None or t2 == t1:
                    continue
                x1d = mdates.date2num(t1.to_pydatetime())
                x2d = mdates.date2num(t2.to_pydatetime())
                y1, y2 = float(p1["price"]), float(p2["price"])
                slope = (y2 - y1) / (x2d - x1d)
                xa = x1d - extend
                xb = x2d + extend
                ya = y1 + slope * (xa - x1d)
                yb = y1 + slope * (xb - x1d)
                ax.plot([xa, xb], [ya, yb], color=col, linewidth=1.5,
                        linestyle="--", label=lbl)
                for p in pts[-3:]:
                    tx = mdates.date2num(parse_time(p["time"]).to_pydatetime())
                    ax.annotate(p["label"], (tx, p["price"]), xytext=(0, 6),
                                textcoords="offset points", color=col, fontsize=8, ha="center")

    is_buy = direction in ("BUY", "LONG")
    line_color = "#00e676" if is_buy else "#ff5252"

    if len(trend_points) >= 2:
        p1, p2 = trend_points[-2], trend_points[-1]
        t1, t2 = parse_time(p1["time"]), parse_time(p2["time"])
        if t1 is not None and t2 is not None and t2 != t1:
            x1d = mdates.date2num(t1.to_pydatetime())
            x2d = mdates.date2num(t2.to_pydatetime())
            y1, y2 = float(p1["price"]), float(p2["price"])
            slope = (y2 - y1) / (x2d - x1d)
            xa = x1d - extend
            xb = x2d + extend
            ya = y1 + slope * (xa - x1d)
            yb = y1 + slope * (xb - x1d)
            ax.plot([xa, xb], [ya, yb], color=line_color, linewidth=2.0, linestyle="-")

    st = parse_time(signal_time)
    if st is not None:
        idx = data.index.get_indexer([st], method="nearest")[0]
        if 0 <= idx < len(data):
            tx = mdates.date2num(data.index[idx].to_pydatetime())
            ty = float(data["Low"].iloc[idx]) if is_buy else float(data["High"].iloc[idx])
            ax.scatter([tx], [ty], s=50, marker="*", color="#ffd700",
                       edgecolors="#ffffff", linewidths=0.8, zorder=10)
            ax.annotate(f"Breakout {direction}", (tx, ty),
                        xytext=(10, 18 if is_buy else -26),
                        textcoords="offset points", color="#ffd700", fontsize=9, weight="bold")

    ax.axhline(float(data["Close"].iloc[-1]), color="#ffffff", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.text(x[-1], float(data["Close"].iloc[-1]), f" {float(data['Close'].iloc[-1]):.4f}",
            color="white", fontsize=9, va="center", ha="left", bbox=dict(facecolor="#1e2a38", edgecolor="none"))
    ax.set_title(f"SMART RADAR | {symbol} | {structure['kind'] if structure else ''} | {direction}",
                 color="white", fontsize=15, weight="bold", pad=14)
    ax.grid(True, color="#203246", alpha=0.55, linewidth=0.6)
    ax.tick_params(colors="#b8c7d9", labelsize=8)
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))
    for spine in ax.spines.values():
        spine.set_color("#31465d")
    ax.set_ylabel("Price", color="#b8c7d9")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return path

def telegram_config():
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    return token, chat_id

def send_photo(token, chat_id, image_path, caption):
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    with open(image_path, "rb") as photo:
        response = requests.post(url, data={"chat_id": chat_id, "caption": caption},
                                 files={"photo": photo}, timeout=30)
    response.raise_for_status()
    result = response.json()
    if not result.get("ok"):
        raise RuntimeError(f"Telegram sendPhoto failed: {result}")

def send_text(token, chat_id, message):
    response = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                             data={"chat_id": chat_id, "text": message}, timeout=20)
    response.raise_for_status()
    result = response.json()
    if not result.get("ok"):
        raise RuntimeError(f"Telegram sendMessage failed: {result}")

def send_breakout_alert(symbol, direction, df, breakout_time, structure, token, chat_id, state):
    key = f"BREAKOUT_{symbol}_{direction}_{breakout_time}"
    if key in state["sent"]:
        return False
    kind = structure["kind"] if structure else "Unknown"
    price = float(df["Close"].iloc[-1])
    trend_points = []
    image_path = build_chart(symbol, df, direction, breakout_time, trend_points, structure)
    caption = (f"⚡ SMART RADAR | آلارم فوری شکست\n"
               f"نماد: {symbol}\n"
               f"الگو: {kind}\n"
               f"جهت شکست: {direction}\n"
               f"قیمت شکست: {price:.4f}\n"
               f"زمان: {breakout_time}\n"
               f"نواحی S/R از تایم‌فریم: {SR_TIMEFRAME}\n"
               f"منتظر تأیید ساختار بعدی باشید.")
    send_photo(token, chat_id, image_path, caption)
    state["sent"][key] = iso_now()
    return True

def send_signal(symbol, direction, df, signal_time, trend_points, structure, token, chat_id, state):
    key = f"{symbol}_{direction}_{signal_time}"
    if key in state["sent"]:
        logging.info("Duplicate signal skipped: %s", key)
        return False
    image_path = build_chart(symbol, df, direction, signal_time, trend_points, structure)
    kind = structure["kind"] if structure else "Unknown"
    caption = (f"🚨 SMART RADAR | سیگنال تأییدشده\n"
               f"نماد: {symbol}\n"
               f"الگو: {kind}\n"
               f"جهت: {direction}\n"
               f"زمان تأیید: {signal_time}\n"
               f"نواحی S/R از تایم‌فریم: {SR_TIMEFRAME}")
    send_photo(token, chat_id, image_path, caption)
    state["sent"][key] = iso_now()
    return True

def check_dynamic_warning(symbol, df, trend, token, chat_id, state):
    if not trend or trend.get("warning_sent"):
        return
    points = trend.get("line_points", [])
    if len(points) < 2:
        return
    p1, p2 = points[-2], points[-1]
    t1, t2 = parse_time(p1["time"]), parse_time(p2["time"])
    t = df.index[-1]
    if t1 is None or t2 is None or t2 == t1:
        return
    slope = (float(p2["price"]) - float(p1["price"])) / (t2 - t1).total_seconds()
    value = float(p2["price"]) + slope * (t - t2).total_seconds()
    close = float(df["Close"].iloc[-1])
    atr = float(df["ATR"].iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        return
    broken = close < value - BREAKOUT_BUFFER_ATR * atr if trend["direction"] == "LONG" else close > value + BREAKOUT_BUFFER_ATR * atr
    if broken:
        side = "صعودی" if trend["direction"] == "LONG" else "نزولی"
        send_text(token, chat_id,
                  f"⚠️ SMART RADAR | هشدار پایان روند\n{symbol} | روند {side}\n"
                  f"قیمت از خط روند عبور کرد.")
        trend["warning_sent"] = True
        trend["warning_time"] = iso_now()
        trend["status"] = "WARNING"
        state["trends"][symbol] = trend

def expire_old_setup(symbol, setup, state):
    created = parse_time(setup.get("created_at"))
    if created is not None and (utc_now() - created.to_pydatetime()).total_seconds() > MAX_SETUP_AGE_HOURS * 3600:
        logging.info("%s setup expired", symbol)
        state["setups"].pop(symbol, None)

def scan_one(symbol, ticker, state, token, chat_id):
    df = fetch_data(ticker)
    if df is None:
        logging.info("No usable data: %s", symbol)
        return
    df = add_indicators(df)
    highs, lows = confirmed_pivots(df)
    htf_sr = fetch_htf_sr(ticker)

    trend = state["trends"].get(symbol)
    if trend:
        check_dynamic_warning(symbol, df, trend, token, chat_id, state)
        trend = state["trends"].get(symbol)
        created = parse_time(trend.get("created_at"))
        if created and (utc_now() - created.to_pydatetime()).total_seconds() > MAX_TREND_AGE_HOURS * 3600:
            state["trends"].pop(symbol, None)
            trend = None
        elif trend and trend.get("status") == "WARNING":
            structure = detect_structure(df, highs, lows, htf_sr)
            fresh = find_new_breakout(df, structure)
            if fresh and fresh["direction"] != trend["direction"]:
                state["trends"].pop(symbol, None)
                trend = None
            else:
                return

    setup = state["setups"].get(symbol)
    if setup:
        expire_old_setup(symbol, setup, state)
        setup = state["setups"].get(symbol)
    if setup:
        direction = setup["direction"]
        if direction == "LONG":
            new_highs = get_pivots_after(highs, setup["breakout_time"])
            if setup["phase"] == "WAIT_HIGHER_HIGH":
                candidates = [p for p in new_highs if p["price"] > setup["breakout_close"]]
                if candidates:
                    pivot = candidates[-1]
                    setup["phase"] = "WAIT_FIRST_CONFIRMED_LOW"
                    setup["extreme_time"] = pivot["time"]
                    setup["extreme_price"] = pivot["price"]
                    setup["line_points"] = [
                        {"time": setup["breakout_time"], "price": setup["breakout_close"]},
                        pivot
                    ]
            else:
                new_lows = get_pivots_after(lows, setup["extreme_time"])
                if new_lows:
                    pivot = new_lows[0]
                    line_points = setup.get("line_points", []) + [pivot]
                    if send_signal(symbol, "BUY", df, pivot["time"], line_points,
                                   setup.get("structure"), token, chat_id, state):
                        state["trends"][symbol] = {
                            "direction": "LONG", "status": "ACTIVE",
                            "created_at": iso_now(), "line_points": line_points[-3:],
                            "warning_sent": False
                        }
                    state["setups"].pop(symbol, None)
                    return
        else:
            new_lows = get_pivots_after(lows, setup["breakout_time"])
            if setup["phase"] == "WAIT_LOWER_LOW":
                candidates = [p for p in new_lows if p["price"] < setup["breakout_close"]]
                if candidates:
                    pivot = candidates[-1]
                    setup["phase"] = "WAIT_FIRST_CONFIRMED_HIGH"
                    setup["extreme_time"] = pivot["time"]
                    setup["extreme_price"] = pivot["price"]
                    setup["line_points"] = [
                        {"time": setup["breakout_time"], "price": setup["breakout_close"]},
                        pivot
                    ]
            else:
                new_highs = get_pivots_after(highs, setup["extreme_time"])
                if new_highs:
                    pivot = new_highs[0]
                    line_points = setup.get("line_points", []) + [pivot]
                    if send_signal(symbol, "SELL", df, pivot["time"], line_points,
                                   setup.get("structure"), token, chat_id, state):
                        state["trends"][symbol] = {
                            "direction": "SHORT", "status": "ACTIVE",
                            "created_at": iso_now(), "line_points": line_points[-3:],
                            "warning_sent": False
                        }
                    state["setups"].pop(symbol, None)
                    return
        state["setups"][symbol] = setup
        return

    structure = detect_structure(df, highs, lows, htf_sr)
    new_setup = find_new_breakout(df, structure)
    if new_setup:
        send_breakout_alert(symbol, new_setup["direction"], df,
                            new_setup["breakout_time"], structure, token, chat_id, state)
        state["setups"][symbol] = new_setup
        logging.info("%s %s breakout detected (%s); waiting for confirmation",
                     symbol, new_setup["direction"], structure["kind"])

def main():
    token, chat_id = telegram_config()
    if not token or not chat_id:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID GitHub secret.")
    state = load_state()
    for symbol, ticker in SYMBOLS.items():
        try:
            scan_one(symbol, ticker, state, token, chat_id)
        except Exception:
            logging.exception("Scan error for %s", symbol)
        finally:
            save_state(state)
        time.sleep(0.25)
    save_state(state)
    logging.info("Scan completed.")

if __name__ == "__main__":
    main()