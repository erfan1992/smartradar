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

INTERVAL = "5m"
PERIOD = "5d"
MIN_BARS = 100
PIVOT_LEFT = 3
PIVOT_RIGHT = 3
ATR_PERIOD = 14
BREAKOUT_BUFFER_ATR = 0.08
RANGE_SLOPE_ATR_LIMIT = 0.50
MAX_SETUP_AGE_HOURS = 36
MAX_TREND_AGE_HOURS = 72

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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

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
        df = yf.download(
            ticker, period=PERIOD, interval=INTERVAL,
            auto_adjust=False, progress=False, threads=False
        )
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
        # آخرین کندل ممکن است هنوز باز باشد؛ فقط کندل‌های بسته بررسی می‌شوند.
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

def confirmed_pivots(df):
    highs, lows = [], []
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    # Pivot فقط پس از بسته‌شدن سه کندل سمت راست تأیید می‌شود.
    for i in range(PIVOT_LEFT, len(df) - PIVOT_RIGHT):
        if h[i] >= np.max(h[i-PIVOT_LEFT:i+PIVOT_RIGHT+1]) and \
           np.sum(h[i] == h[i-PIVOT_LEFT:i+PIVOT_RIGHT+1]) == 1:
            highs.append({"i": i, "time": df.index[i].isoformat(), "price": float(h[i])})
        if l[i] <= np.min(l[i-PIVOT_LEFT:i+PIVOT_RIGHT+1]) and \
           np.sum(l[i] == l[i-PIVOT_LEFT:i+PIVOT_RIGHT+1]) == 1:
            lows.append({"i": i, "time": df.index[i].isoformat(), "price": float(l[i])})
    return highs, lows

def line_value(points, when):
    if len(points) < 2:
        return None
    p1, p2 = points[-2], points[-1]
    t1, t2 = parse_time(p1["time"]), parse_time(p2["time"])
    t = parse_time(when)
    if t1 is None or t2 is None or t is None or t2 == t1:
        return None
    slope = (float(p2["price"]) - float(p1["price"])) / (t2 - t1).total_seconds()
    return float(p2["price"]) + slope * (t - t2).total_seconds()

def detect_structure(df, highs, lows):
    if len(highs) < 3 or len(lows) < 3:
        return None
    hs, ls = highs[-3:], lows[-3:]
    hvals = np.array([p["price"] for p in hs], dtype=float)
    lvals = np.array([p["price"] for p in ls], dtype=float)
    atr = float(df["ATR"].iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        return None
    # تعریف عملیاتی موقت: سقف‌های پایین‌تر + کف‌های بالاتر = مثلث؛
    # سطوح تقریباً افقی = رنج. این تعریف باید با بک‌تست ارزیابی شود.
    lower_highs = hvals[2] < hvals[1] < hvals[0]
    higher_lows = lvals[2] > lvals[1] > lvals[0]
    h_flat = (np.max(hvals) - np.min(hvals)) <= RANGE_SLOPE_ATR_LIMIT * atr
    l_flat = (np.max(lvals) - np.min(lvals)) <= RANGE_SLOPE_ATR_LIMIT * atr
    if lower_highs and higher_lows:
        kind = "TRIANGLE"
    elif h_flat and l_flat:
        kind = "RANGE"
    else:
        return None
    return {
        "kind": kind,
        "resistance": float(np.mean(hvals)),
        "support": float(np.mean(lvals)),
        "atr": atr,
        "formed_at": df.index[-1].isoformat()
    }

def find_new_breakout(df, structure, highs, lows):
    if not structure:
        return None
    last = df.iloc[-1]
    atr = structure["atr"]
    buffer = BREAKOUT_BUFFER_ATR * atr
    if float(last["Close"]) > structure["resistance"] + buffer:
        return {
            "direction": "LONG", "phase": "WAIT_HIGHER_HIGH",
            "breakout_time": df.index[-1].isoformat(),
            "breakout_close": float(last["Close"]),
            "structure": structure, "created_at": iso_now()
        }
    if float(last["Close"]) < structure["support"] - buffer:
        return {
            "direction": "SHORT", "phase": "WAIT_LOWER_LOW",
            "breakout_time": df.index[-1].isoformat(),
            "breakout_close": float(last["Close"]),
            "structure": structure, "created_at": iso_now()
        }
    return None

def get_pivots_after(pivots, timestamp):
    base = parse_time(timestamp)
    return [p for p in pivots if parse_time(p["time"]) is not None and parse_time(p["time"]) > base]

def build_chart(symbol, df, direction, signal_time, trend_points):
    path = CHART_DIR / f"{symbol}_{direction}_{int(time.time())}.png"
    data = df.tail(100).copy()
    fig, ax = plt.subplots(figsize=(13, 7), dpi=150)
    fig.patch.set_facecolor("#07111d")
    ax.set_facecolor("#07111d")
    x = mdates.date2num(data.index.to_pydatetime())
    width = (x[1] - x[0]) * 0.62 if len(x) > 1 else 0.002
    for xi, (_, row) in zip(x, data.iterrows()):
        up = row["Close"] >= row["Open"]
        color = "#00d39a" if up else "#ff5364"
        ax.vlines(xi, row["Low"], row["High"], color=color, linewidth=1.0)
        lower = min(row["Open"], row["Close"])
        height = max(abs(row["Close"] - row["Open"]), 1e-8)
        ax.add_patch(Rectangle((xi-width/2, lower), width, height,
                               facecolor=color, edgecolor=color, linewidth=0.6))
    # خطوط داینامیک بر اساس پیوت‌های روند ثبت‌شده
    if len(trend_points) >= 2:
        p1, p2 = trend_points[-2], trend_points[-1]
        t1, t2 = parse_time(p1["time"]), parse_time(p2["time"])
        if t1 is not None and t2 is not None and t2 != t1:
            xs = mdates.date2num([t1.to_pydatetime(), t2.to_pydatetime()])
            ys = [float(p1["price"]), float(p2["price"])]
            ax.plot(xs, ys, color="#00e676" if direction == "BUY" else "#ff5252",
                    linewidth=2.2, linestyle="-", label="Dynamic trendline")
            slope = (ys[1]-ys[0])/(xs[1]-xs[0])
            xx = mdates.date2num(data.index.to_pydatetime())
            ax.plot(xx, ys[1] + slope*(xx-xs[1]),
                    color="#00e676" if direction == "BUY" else "#ff5252",
                    linewidth=1.6, alpha=0.85)
    st = parse_time(signal_time)
    if st is not None and st in data.index:
        y = float(data.loc[st, "Low"] if direction == "BUY" else data.loc[st, "High"])
        ax.scatter([mdates.date2num(st.to_pydatetime())], [y],
                   s=140, marker="^" if direction == "BUY" else "v",
                   color="#00e676" if direction == "BUY" else "#ff5252",
                   edgecolors="white", linewidths=0.8, zorder=8)
        ax.annotate(direction, (mdates.date2num(st.to_pydatetime()), y),
                    xytext=(8, 15 if direction == "BUY" else -22),
                    textcoords="offset points", color="white", fontsize=11, weight="bold")
    ax.set_title(f"SMART RADAR | {symbol} | {direction}", color="white", fontsize=16, weight="bold", pad=14)
    ax.grid(True, color="#203246", alpha=0.55, linewidth=0.6)
    ax.tick_params(colors="#b8c7d9", labelsize=8)
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    for spine in ax.spines.values():
        spine.set_color("#31465d")
    ax.set_ylabel("Price (chart only)", color="#b8c7d9")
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
        response = requests.post(
            url, data={"chat_id": chat_id, "caption": caption},
            files={"photo": photo}, timeout=30
        )
    response.raise_for_status()
    result = response.json()
    if not result.get("ok"):
        raise RuntimeError(f"Telegram sendPhoto failed: {result}")

def send_text(token, chat_id, message):
    response = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data={"chat_id": chat_id, "text": message},
        timeout=20
    )
    response.raise_for_status()
    result = response.json()
    if not result.get("ok"):
        raise RuntimeError(f"Telegram sendMessage failed: {result}")

def send_signal(symbol, direction, df, signal_time, trend_points, token, chat_id):
    image_path = build_chart(symbol, df, direction, signal_time, trend_points)
    caption = f"SMART RADAR | {symbol} | {direction}"
    send_photo(token, chat_id, image_path, caption)

def send_early_warning(symbol, direction, token, chat_id):
    side = "صعودی" if direction == "LONG" else "نزولی"
    action = "از ورود LONG جدید خودداری کنید و معاملات LONG باز را مدیریت کنید." if direction == "LONG" else "از ورود SHORT جدید خودداری کنید و معاملات SHORT باز را مدیریت کنید."
    send_text(token, chat_id,
              f"⚠️ SMART RADAR | هشدار زودهنگام پایان روند\n"
              f"{symbol} | روند {side}\n{action}\n"
              f"این هشدار به‌تنهایی سیگنال ورود معکوس نیست.")

def check_dynamic_warning(symbol, df, trend, token, chat_id, state):
    if not trend or trend.get("warning_sent"):
        return
    points = trend.get("line_points", [])
    if len(points) < 2:
        return
    value = line_value(points, df.index[-1].isoformat())
    if value is None:
        return
    close = float(df["Close"].iloc[-1])
    atr = float(df["ATR"].iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        return
    broken = close < value - 0.08 * atr if trend["direction"] == "LONG" else close > value + 0.08 * atr
    if broken:
        send_early_warning(symbol, trend["direction"], token, chat_id)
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

    # اگر روند قبلی هشدار پایان گرفته باشد، پس از آن دیگر سیگنال هم‌جهت صادر نمی‌شود؛
    # با شکست ساختار تازه در جهت مخالف، روند قبلی بازنشانی می‌شود.
    trend = state["trends"].get(symbol)
    if trend:
        check_dynamic_warning(symbol, df, trend, token, chat_id, state)
        trend = state["trends"].get(symbol)
        created = parse_time(trend.get("created_at"))
        if created and (utc_now() - created.to_pydatetime()).total_seconds() > MAX_TREND_AGE_HOURS * 3600:
            state["trends"].pop(symbol, None)
            trend = None
        elif trend and trend.get("status") == "WARNING":
            # برای جلوگیری از سیگنال‌های تکراری، تا تشکیل ساختار تازه نگه داشته می‌شود.
            structure = detect_structure(df, highs, lows)
            fresh = find_new_breakout(df, structure, highs, lows)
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
                    send_signal(symbol, "BUY", df, pivot["time"], line_points, token, chat_id)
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
                    send_signal(symbol, "SELL", df, pivot["time"], line_points, token, chat_id)
                    state["trends"][symbol] = {
                        "direction": "SHORT", "status": "ACTIVE",
                        "created_at": iso_now(), "line_points": line_points[-3:],
                        "warning_sent": False
                    }
                    state["setups"].pop(symbol, None)
                    return
        state["setups"][symbol] = setup
        return

    structure = detect_structure(df, highs, lows)
    new_setup = find_new_breakout(df, structure, highs, lows)
    if new_setup:
        state["setups"][symbol] = new_setup
        logging.info("%s %s breakout detected; waiting for confirmation", symbol, new_setup["direction"])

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
