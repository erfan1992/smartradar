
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


# =========================================================
# PATHS AND CONFIG
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = BASE_DIR / "state.json"
CHART_DIR = BASE_DIR / "charts"
CHART_DIR.mkdir(exist_ok=True)

INTERVAL = "1m"
PERIOD = "7d"

MIN_BARS = 100
CANDLE_COUNT = 250

PIVOT_LEFT = 3
PIVOT_RIGHT = 3

ATR_PERIOD = 14
BREAKOUT_BUFFER_ATR = 0.08

MAX_DATA_AGE_MINUTES = 5
MAX_SETUP_AGE_HOURS = 12
MAX_TREND_AGE_HOURS = 24

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

SYMBOLS = {
    "XAUUSD": "GC=F",
    "XAGUSD": "SI=F",
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "CAD=X",
    "USDCHF": "CHF=X",
    "NZDUSD": "NZDUSD=X",
    "EURJPY": "EURJPY=X",
    "GBPJPY": "GBPJPY=X",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


# =========================================================
# TIME AND STATE
# =========================================================

def utc_now():
    return datetime.now(timezone.utc)


def iso_now():
    return utc_now().isoformat()


def parse_time(value):
    if not value:
        return None

    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def age_hours(value):
    dt = parse_time(value)
    if dt is None:
        return 999999

    return (utc_now() - dt).total_seconds() / 3600


def empty_state():
    return {
        "symbols": {}
    }


def load_state():
    if not STATE_FILE.exists():
        return empty_state()

    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            return empty_state()

        data.setdefault("symbols", {})
        return data

    except Exception as exc:
        logging.error("State load error: %s", exc)
        return empty_state()


def save_state(state):
    temp_file = STATE_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)

    temp_file.replace(STATE_FILE)


def get_symbol_state(state, symbol):
    data = state["symbols"].setdefault(symbol, {})

    data.setdefault("setup", None)
    data.setdefault("trend", None)
    data.setdefault("last_signal_key", None)
    data.setdefault("last_warning_key", None)

    return data


# =========================================================
# MARKET DATA
# =========================================================

def fetch_data(ticker):
    logging.info("Downloading %s | %s", ticker, INTERVAL)

    try:
        df = yf.download(
            ticker,
            period=PERIOD,
            interval=INTERVAL,
            auto_adjust=False,
            progress=False,
            threads=False
        )

        if df is None or df.empty:
            logging.warning("%s: empty data", ticker)
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        required = ["Open", "High", "Low", "Close", "Volume"]

        for col in required:
            if col not in df.columns:
                logging.warning("%s: missing %s", ticker, col)
                return None

        df = df[required].copy()

        df.index = pd.to_datetime(df.index, utc=True)
        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()

        for col in required:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["Open", "High", "Low", "Close"])

        # Keep only fully closed one-minute candles.
        now = pd.Timestamp.now(tz="UTC")
        bar_duration = pd.Timedelta(minutes=1)

        df = df[df.index + bar_duration <= now]

        if len(df) < MIN_BARS:
            logging.warning(
                "%s: insufficient closed candles (%s)",
                ticker,
                len(df)
            )
            return None

        last_candle_time = df.index[-1]
        data_age = (
            now - (last_candle_time + bar_duration)
        ).total_seconds() / 60

        if data_age > MAX_DATA_AGE_MINUTES:
            logging.warning(
                "%s: stale data %.1f minutes",
                ticker,
                data_age
            )
            return None

        df = df.tail(CANDLE_COUNT).copy()

        return df

    except Exception as exc:
        logging.exception("Data error %s: %s", ticker, exc)
        return None


# =========================================================
# INDICATORS
# =========================================================

def add_indicators(df):
    df = df.copy()

    previous_close = df["Close"].shift(1)

    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - previous_close).abs()
    tr3 = (df["Low"] - previous_close).abs()

    true_range = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

    df["ATR"] = true_range.rolling(ATR_PERIOD).mean()

    df["EMA20"] = df["Close"].ewm(
        span=20,
        adjust=False
    ).mean()

    df["EMA50"] = df["Close"].ewm(
        span=50,
        adjust=False
    ).mean()

    return df.dropna().copy()


# =========================================================
# CONFIRMED PIVOTS
# =========================================================

def confirmed_pivots(df):
    highs = []
    lows = []

    left = PIVOT_LEFT
    right = PIVOT_RIGHT

    if len(df) <= left + right:
        return highs, lows

    high_values = df["High"].to_numpy()
    low_values = df["Low"].to_numpy()

    for i in range(left, len(df) - right):
        high_window = high_values[i-left:i+right+1]
        low_window = low_values[i-left:i+right+1]

        if high_values[i] == np.max(high_window):
            if np.sum(high_window == high_values[i]) == 1:
                highs.append({
                    "index": i,
                    "time": df.index[i].isoformat(),
                    "price": float(high_values[i])
                })

        if low_values[i] == np.min(low_window):
            if np.sum(low_window == low_values[i]) == 1:
                lows.append({
                    "index": i,
                    "time": df.index[i].isoformat(),
                    "price": float(low_values[i])
                })

    return highs, lows


def classify_pivots(highs, lows):
    labels = {}

    for i in range(1, len(highs)):
        current = highs[i]
        previous = highs[i - 1]

        label = "HH" if current["price"] > previous["price"] else "LH"

        labels[("high", current["index"])] = label

    for i in range(1, len(lows)):
        current = lows[i]
        previous = lows[i - 1]

        label = "HL" if current["price"] > previous["price"] else "LL"

        labels[("low", current["index"])] = label

    return labels


# =========================================================
# TRENDLINE
# =========================================================

def line_value(point1, point2, timestamp):
    t1 = pd.Timestamp(point1["time"])
    t2 = pd.Timestamp(point2["time"])
    t = pd.Timestamp(timestamp)

    if t1 == t2:
        return float(point2["price"])

    total = (t2 - t1).total_seconds()
    elapsed = (t - t1).total_seconds()

    ratio = elapsed / total

    return (
        float(point1["price"])
        + ratio * (
            float(point2["price"]) - float(point1["price"])
        )
    )


def get_trendline(direction, highs, lows):
    if direction == "LONG":
        points = lows[-2:]
    else:
        points = highs[-2:]

    if len(points) < 2:
        return None

    if points[1]["time"] <= points[0]["time"]:
        return None

    if direction == "LONG":
        if points[1]["price"] <= points[0]["price"]:
            return None
    else:
        if points[1]["price"] >= points[0]["price"]:
            return None

    return points


# =========================================================
# MARKET STRUCTURE
# =========================================================

def detect_structure(highs, lows):
    if len(highs) < 2 or len(lows) < 2:
        return None

    high_up = highs[-1]["price"] > highs[-2]["price"]
    low_up = lows[-1]["price"] > lows[-2]["price"]

    high_down = highs[-1]["price"] < highs[-2]["price"]
    low_down = lows[-1]["price"] < lows[-2]["price"]

    if high_up and low_up:
        return "LONG"

    if high_down and low_down:
        return "SHORT"

    return None


# =========================================================
# TELEGRAM
# =========================================================

def telegram_ready():
    return bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)


def send_text(message):
    if not telegram_ready():
        logging.error("Telegram credentials are missing")
        return False

    url = (
        "https://api.telegram.org/bot"
        + TELEGRAM_BOT_TOKEN
        + "/sendMessage"
    )

    try:
        response = requests.post(
            url,
            data={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": message
            },
            timeout=20
        )

        response.raise_for_status()
        result = response.json()

        if not result.get("ok"):
            logging.error("Telegram error: %s", result)
            return False

        return True

    except Exception as exc:
        logging.error("Telegram send error: %s", exc)
        return False


def send_photo(path, caption):
    if not telegram_ready():
        logging.error("Telegram credentials are missing")
        return False

    url = (
        "https://api.telegram.org/bot"
        + TELEGRAM_BOT_TOKEN
        + "/sendPhoto"
    )

    try:
        with open(path, "rb") as photo:
            response = requests.post(
                url,
                data={
                    "chat_id": TELEGRAM_CHAT_ID,
                    "caption": caption
                },
                files={
                    "photo": photo
                },
                timeout=40
            )

        response.raise_for_status()
        result = response.json()

        if not result.get("ok"):
            logging.error("Telegram photo error: %s", result)
            return False

        return True

    except Exception as exc:
        logging.error("Photo send error: %s", exc)
        return False


# =========================================================
# CHART
# =========================================================

def build_chart(symbol, df, direction, signal_time, trend_points):
    chart_path = CHART_DIR / f"{symbol}_{direction}.png"

    data = df.tail(120).copy()

    fig, ax = plt.subplots(figsize=(16, 9))

    fig.patch.set_facecolor("#101820")
    ax.set_facecolor("#101820")

    x_values = mdates.date2num(data.index.to_pydatetime())

    if len(x_values) > 1:
        candle_width = (
            np.median(np.diff(x_values)) * 0.65
        )
    else:
        candle_width = 0.0005

    for i, (_, candle) in enumerate(data.iterrows()):
        open_price = float(candle["Open"])
        high_price = float(candle["High"])
        low_price = float(candle["Low"])
        close_price = float(candle["Close"])

        color = "#00d084" if close_price >= open_price else "#ff4d6d"

        ax.vlines(
            x_values[i],
            low_price,
            high_price,
            color=color,
            linewidth=1.2
        )

        body_bottom = min(open_price, close_price)
        body_height = abs(close_price - open_price)

        if body_height == 0:
            body_height = max(
                float(data["ATR"].iloc[-1]) * 0.015,
                0.000001
            )

        rect = Rectangle(
            (
                x_values[i] - candle_width / 2,
                body_bottom
            ),
            candle_width,
            body_height,
            facecolor=color,
            edgecolor=color,
            linewidth=0.7
        )

        ax.add_patch(rect)

    ax.plot(
        x_values,
        data["EMA20"],
        color="#f4c542",
        linewidth=1.1,
        label="EMA20"
    )

    ax.plot(
        x_values,
        data["EMA50"],
        color="#4da6ff",
        linewidth=1.1,
        label="EMA50"
    )

    highs, lows = confirmed_pivots(data)
    labels = classify_pivots(highs, lows)

    for point in highs:
        idx = point["index"]
        label = labels.get(("high", idx), "H")

        ax.scatter(
            x_values[idx],
            point["price"],
            color="#ff9f43",
            s=28,
            zorder=5
        )

        ax.annotate(
            label,
            (x_values[idx], point["price"]),
            xytext=(0, 9),
            textcoords="offset points",
            color="white",
            fontsize=8,
            ha="center"
        )

    for point in lows:
        idx = point["index"]
        label = labels.get(("low", idx), "L")

        ax.scatter(
            x_values[idx],
            point["price"],
            color="#00d084",
            s=28,
            zorder=5
        )

        ax.annotate(
            label,
            (x_values[idx], point["price"]),
            xytext=(0, -14),
            textcoords="offset points",
            color="white",
            fontsize=8,
            ha="center"
        )

    # Draw only a valid trendline with two confirmed points.
    if trend_points and len(trend_points) == 2:
        p1, p2 = trend_points

        t1 = mdates.date2num(pd.Timestamp(p1["time"]).to_pydatetime())
        t2 = mdates.date2num(pd.Timestamp(p2["time"]).to_pydatetime())

        ax.plot(
            [t1, t2],
            [p1["price"], p2["price"]],
            color="#00c8ff",
            linewidth=2,
            label="Dynamic Trendline"
        )

        latest_time = data.index[-1]
        trend_price = line_value(p1, p2, latest_time)

        latest_close = float(data["Close"].iloc[-1])

        broken = (
            latest_close < trend_price
            if direction == "LONG"
            else latest_close > trend_price
        )

        if broken:
            ax.scatter(
                x_values[-1],
                latest_close,
                marker="x",
                s=130,
                color="#ff3030",
                linewidths=3,
                zorder=10
            )

            ax.annotate(
                "TRENDLINE BREAK",
                (x_values[-1], latest_close),
                xytext=(10, 15),
                textcoords="offset points",
                color="#ff6060",
                fontsize=9
            )

    if signal_time is not None:
        signal_timestamp = pd.Timestamp(signal_time)

        if signal_timestamp in data.index:
            signal_index = data.index.get_loc(signal_timestamp)
        else:
            signal_index = len(data) - 1

        signal_price = float(
            data["Close"].iloc[signal_index]
        )

        marker = "^" if direction == "LONG" else "v"
        marker_color = "#00ff9d" if direction == "LONG" else "#ff4d6d"

        ax.scatter(
            x_values[signal_index],
            signal_price,
            marker=marker,
            s=180,
            color=marker_color,
            edgecolors="white",
            linewidths=0.8,
            zorder=12
        )

    ax.set_title(
        f"SMART RADAR | {symbol} | {direction} | 1 MIN",
        color="white",
        fontsize=15,
        pad=15
    )

    ax.tick_params(colors="white")
    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%H:%M", tz=timezone.utc)
    )

    ax.grid(
        True,
        color="#34404b",
        alpha=0.45,
        linestyle="--"
    )

    for spine in ax.spines.values():
        spine.set_color("#52616b")

    legend = ax.legend(
        facecolor="#18232d",
        edgecolor="#52616b"
    )

    for text_item in legend.get_texts():
        text_item.set_color("white")

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        chart_path,
        dpi=150,
        facecolor=fig.get_facecolor()
    )

    plt.close(fig)

    return chart_path


# =========================================================
# SIGNAL PROCESSING
# =========================================================

def find_breakout(df):
    highs, lows = confirmed_pivots(df)

    if not highs or not lows:
        return None

    atr = float(df["ATR"].iloc[-1])
    if not np.isfinite(atr) or atr <= 0:
        return None

    last = df.iloc[-1]
    previous = df.iloc[-2]

    resistance = max(
        point["price"] for point in highs[-3:]
    )

    support = min(
        point["price"] for point in lows[-3:]
    )

    buffer = atr * BREAKOUT_BUFFER_ATR

    if (
        float(last["Close"]) > resistance + buffer
        and float(previous["Close"]) <= resistance + buffer
    ):
        return {
            "direction": "LONG",
            "level": float(resistance),
            "time": df.index[-1].isoformat()
        }

    if (
        float(last["Close"]) < support - buffer
        and float(previous["Close"]) >= support - buffer
    ):
        return {
            "direction": "SHORT",
            "level": float(support),
            "time": df.index[-1].isoformat()
        }

    return None


def setup_confirmation(df, setup):
    highs, lows = confirmed_pivots(df)

    direction = setup["direction"]
    level = float(setup["level"])
    start_time = parse_time(setup["time"])

    if start_time is None:
        return None

    recent_highs = [
        p for p in highs
        if parse_time(p["time"]) > start_time
    ]

    recent_lows = [
        p for p in lows
        if parse_time(p["time"]) > start_time
    ]

    if direction == "LONG":
        if not recent_highs:
            return None

        breakout_high = max(p["price"] for p in recent_highs)

        valid_lows = [
            p for p in recent_lows
            if p["price"] > level
        ]

        if not valid_lows:
            return None

        confirmation_low = valid_lows[-1]

        if confirmation_low["price"] >= breakout_high:
            return None

        return {
            "direction": "LONG",
            "time": confirmation_low["time"]
        }

    if direction == "SHORT":
        if not recent_lows:
            return None

        breakout_low = min(p["price"] for p in recent_lows)

        valid_highs = [
            p for p in recent_highs
            if p["price"] < level
        ]

        if not valid_highs:
            return None

        confirmation_high = valid_highs[-1]

        if confirmation_high["price"] <= breakout_low:
            return None

        return {
            "direction": "SHORT",
            "time": confirmation_high["time"]
        }

    return None


def signal_key(symbol, direction, signal_time):
    return f"{symbol}_{direction}_{signal_time}"


def send_signal(symbol, df, direction, signal_time, trend_points, symbol_state):
    key = signal_key(symbol, direction, signal_time)

    if symbol_state.get("last_signal_key") == key:
        logging.info("%s: duplicate signal ignored", symbol)
        return False

    chart_path = build_chart(
        symbol,
        df,
        direction,
        signal_time,
        trend_points
    )

    label = "BUY" if direction == "LONG" else "SELL"

    caption = (
        f"SMART RADAR | {symbol}\n"
        f"SIGNAL: {label}\n"
        f"TIMEFRAME: 1 MIN\n"
        f"CONFIRMATION: CLOSED CANDLES\n"
        f"Signal time: {signal_time}"
    )

    sent = send_photo(chart_path, caption)

    if sent:
        symbol_state["last_signal_key"] = key
        symbol_state["trend"] = {
            "direction": direction,
            "points": trend_points,
            "created_at": iso_now(),
            "warning_sent": False
        }

        logging.info("%s: %s signal sent", symbol, label)
        return True

    return False


# =========================================================
# EARLY WARNING
# =========================================================

def check_dynamic_warning(symbol, df, symbol_state):
    trend = symbol_state.get("trend")

    if not trend:
        return

    if trend.get("warning_sent"):
        return

    if age_hours(trend.get("created_at")) > MAX_TREND_AGE_HOURS:
        symbol_state["trend"] = None
        return

    points = trend.get("points", [])

    if not points or len(points) != 2:
        return

    latest_time = df.index[-1]
    line_price = line_value(
        points[0],
        points[1],
        latest_time
    )

    last_close = float(df["Close"].iloc[-1])
    previous_close = float(df["Close"].iloc[-2])

    direction = trend["direction"]

    if direction == "LONG":
        broken = (
            last_close < line_price
            and previous_close >= line_price
        )
    else:
        broken = (
            last_close > line_price
            and previous_close <= line_price
        )

    if not broken:
        return

    warning_key = (
        f"{symbol}_{direction}_"
        f"{df.index[-1].isoformat()}"
    )

    if symbol_state.get("last_warning_key") == warning_key:
        return

    message = (
        "⚠️ SMART RADAR | EARLY WARNING\n\n"
        f"SYMBOL: {symbol}\n"
        f"TREND: {direction}\n"
        "هشدار: خط داینامیک روند با کندل بسته‌شده شکسته شد.\n"
        "احتمال تضعیف یا پایان روند وجود دارد.\n"
        "از ورود جدید در جهت روند فعلی خودداری شود.\n"
        "این هشدار به‌تنهایی سیگنال معکوس نیست."
    )

    if send_text(message):
        trend["warning_sent"] = True
        symbol_state["last_warning_key"] = warning_key

        logging.info(
            "%s: EARLY WARNING sent",
            symbol
        )


# =========================================================
# MAIN SCANNER
# =========================================================

def scan_one(symbol, ticker, state):
    logging.info("========== SCANNING %s ==========", symbol)

    df = fetch_data(ticker)

    if df is None:
        logging.info("%s: scan skipped", symbol)
        return

    df = add_indicators(df)

    if len(df) < MIN_BARS:
        logging.info("%s: insufficient indicator data", symbol)
        return

    highs, lows = confirmed_pivots(df)
    structure = detect_structure(highs, lows)

    symbol_state = get_symbol_state(state, symbol)

    logging.info(
        "%s | Close=%s | Structure=%s | High pivots=%s | Low pivots=%s",
        symbol,
        df["Close"].iloc[-1],
        structure,
        len(highs),
        len(lows)
    )

    # Check an existing trend before processing a new setup.
    check_dynamic_warning(
        symbol,
        df,
        symbol_state
    )

    setup = symbol_state.get("setup")

    if setup:
        if age_hours(setup.get("time")) > MAX_SETUP_AGE_HOURS:
            logging.info("%s: old setup expired", symbol)
            symbol_state["setup"] = None
        else:
            confirmation = setup_confirmation(df, setup)

            if confirmation:
                direction = confirmation["direction"]

                trend_points = get_trendline(
                    direction,
                    highs,
                    lows
                )

                if trend_points:
                    sent = send_signal(
                        symbol,
                        df,
                        direction,
                        confirmation["time"],
                        trend_points,
                        symbol_state
                    )

                    if sent:
                        symbol_state["setup"] = None
                        return

    # Do not replace an active setup.
    if symbol_state.get("setup") is None:
        breakout = find_breakout(df)

        if breakout:
            symbol_state["setup"] = breakout

            logging.info(
                "%s: breakout detected; waiting for confirmation",
                symbol
            )

    # Log structure only; do not send routine scan messages.
    logging.info(
        "%s: scan completed | structure=%s",
        symbol,
        structure
    )


def main():
    logging.info("SMART RADAR STARTED | TIMEFRAME=%s", INTERVAL)

    if not telegram_ready():
        logging.warning(
            "Telegram secrets missing; signals will not be delivered"
        )

    state = load_state()

    for symbol, ticker in SYMBOLS.items():
        try:
            scan_one(symbol, ticker, state)
        except Exception as exc:
            logging.exception(
                "%s: scanner error: %s",
                symbol,
                exc
            )

        # Avoid hammering the data provider.
        time.sleep(2)

    save_state(state)

    logging.info("SMART RADAR FINISHED")


if __name__ == "__main__":
    main()
