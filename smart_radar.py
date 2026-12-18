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
MAX_DATA_AGE_MINUTES = 30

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


# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


# =========================================================
# TIME
# =========================================================

def utc_now():
    return datetime.now(timezone.utc)


def iso_now():
    return utc_now().isoformat()


def parse_time(value):
    if not value:
        return None

    try:
        result = pd.Timestamp(value)

        if result.tzinfo is None:
            result = result.tz_localize("UTC")
        else:
            result = result.tz_convert("UTC")

        return result
    except Exception:
        return None


def age_hours(value):
    dt = parse_time(value)

    if dt is None:
        return 999999

    return (utc_now() - dt.to_pydatetime()).total_seconds() / 3600


# =========================================================
# STATE
# =========================================================

def empty_state():
    return {
        "setups": {},
        "trends": {},
        "sent": {}
    }


def load_state():
    if not STATE_FILE.exists():
        return empty_state()

    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            return empty_state()

        data.setdefault("setups", {})
        data.setdefault("trends", {})
        data.setdefault("sent", {})

        return data

    except Exception as exc:
        logging.error("State load failed: %s", exc)
        return empty_state()


def save_state(state):
    temp = STATE_FILE.with_suffix(".tmp")

    with open(temp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

    temp.replace(STATE_FILE)


# =========================================================
# MARKET DATA
# =========================================================

def fetch_data(ticker):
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
            logging.warning("No data: %s", ticker)
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        required = ["Open", "High", "Low", "Close"]

        if not all(col in df.columns for col in required):
            logging.warning("Missing OHLC columns: %s", ticker)
            return None

        df = df[required + (["Volume"] if "Volume" in df.columns else [])]
        df = df.copy()

        df.index = pd.to_datetime(df.index, utc=True)
        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()

        for col in required:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=required)

        if len(df) < MIN_BARS:
            logging.warning("Insufficient bars: %s (%s)", ticker, len(df))
            return None

        # فقط کندلی را حذف می‌کنیم که هنوز در حال تشکیل است.
        now = pd.Timestamp.now(tz="UTC")
        last_time = df.index[-1]

        if now - last_time < pd.Timedelta(minutes=5):
            df = df.iloc[:-1]

        if len(df) < MIN_BARS:
            logging.warning("Insufficient closed bars: %s", ticker)
            return None

        last_closed = df.index[-1]
        data_age = (now - last_closed).total_seconds() / 60

        if data_age > MAX_DATA_AGE_MINUTES:
            logging.info(
                "STALE DATA | %s | last candle age %.1f minutes",
                ticker,
                data_age
            )
            return None

        logging.info(
            "DATA OK | %s | bars=%s | last=%s",
            ticker,
            len(df),
            last_closed
        )

        return df

    except Exception as exc:
        logging.exception("Download failed for %s: %s", ticker, exc)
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

    return df


# =========================================================
# CONFIRMED FRACTALS
# =========================================================

def confirmed_pivots(df):
    highs = []
    lows = []

    high_values = df["High"].to_numpy()
    low_values = df["Low"].to_numpy()

    for i in range(PIVOT_LEFT, len(df) - PIVOT_RIGHT):

        left_highs = high_values[i - PIVOT_LEFT:i]
        right_highs = high_values[i + 1:i + PIVOT_RIGHT + 1]

        left_lows = low_values[i - PIVOT_LEFT:i]
        right_lows = low_values[i + 1:i + PIVOT_RIGHT + 1]

        if (
            high_values[i] > np.max(left_highs)
            and high_values[i] >= np.max(right_highs)
        ):
            highs.append({
                "time": df.index[i].isoformat(),
                "price": float(high_values[i])
            })

        if (
            low_values[i] < np.min(left_lows)
            and low_values[i] <= np.min(right_lows)
        ):
            lows.append({
                "time": df.index[i].isoformat(),
                "price": float(low_values[i])
            })

    return highs, lows


# =========================================================
# DYNAMIC TRENDLINE
# =========================================================

def line_value(points, when):
    if not points or len(points) < 2:
        return None

    p1 = points[-2]
    p2 = points[-1]

    t1 = parse_time(p1["time"])
    t2 = parse_time(p2["time"])
    target = parse_time(when)

    if t1 is None or t2 is None or target is None:
        return None

    seconds = (t2 - t1).total_seconds()

    if seconds == 0:
        return None

    slope = (
        float(p2["price"]) - float(p1["price"])
    ) / seconds

    return float(p2["price"]) + slope * (
        target - t2
    ).total_seconds()


def valid_dynamic_points(points, direction):
    if len(points) < 2:
        return False

    p1 = points[-2]
    p2 = points[-1]

    t1 = parse_time(p1["time"])
    t2 = parse_time(p2["time"])

    if t1 is None or t2 is None or t2 <= t1:
        return False

    price1 = float(p1["price"])
    price2 = float(p2["price"])

    if direction in ("LONG", "BUY"):
        return price2 > price1

    if direction == "SHORT":
        return price2 < price1

    return False


def update_dynamic_points(existing, candidates, direction):
    points = list(existing or [])

    known = {
        p.get("time")
        for p in points
    }

    for candidate in candidates:
        if candidate["time"] in known:
            continue

        if points and parse_time(candidate["time"]) <= parse_time(points[-1]["time"]):
            continue

        test_points = (points + [candidate])[-2:]

        if len(test_points) == 2:
            if valid_dynamic_points(test_points, direction):
                points.append(candidate)

        else:
            points.append(candidate)

        known.add(candidate["time"])

    return points[-10:]


# =========================================================
# STRUCTURE DETECTION
# =========================================================

def detect_structure(df, highs, lows):
    if len(highs) < 3 or len(lows) < 3:
        return None

    recent_highs = highs[-3:]
    recent_lows = lows[-3:]

    high_prices = [p["price"] for p in recent_highs]
    low_prices = [p["price"] for p in recent_lows]

    atr = df["ATR"].iloc[-1]

    if not np.isfinite(atr) or atr <= 0:
        return None

    descending_highs = (
        high_prices[0] > high_prices[1] > high_prices[2]
    )

    ascending_lows = (
        low_prices[0] < low_prices[1] < low_prices[2]
    )

    if descending_highs and ascending_lows:
        return {
            "type": "TRIANGLE",
            "resistance": float(np.mean(high_prices)),
            "support": float(np.mean(low_prices))
        }

    total_range = max(high_prices) - min(low_prices)

    if total_range <= atr * RANGE_SLOPE_ATR_LIMIT:
        return {
            "type": "RANGE",
            "resistance": float(max(high_prices)),
            "support": float(min(low_prices))
        }

    return None


# =========================================================
# BREAKOUT
# =========================================================

def find_new_breakout(df, structure):
    if structure is None:
        return None

    last = df.iloc[-1]

    close = float(last["Close"])
    atr = float(last["ATR"])

    if not np.isfinite(atr) or atr <= 0:
        return None

    resistance = structure["resistance"]
    support = structure["support"]

    if close > resistance + atr * BREAKOUT_BUFFER_ATR:
        return {
            "direction": "LONG",
            "time": df.index[-1].isoformat(),
            "close": close,
            "structure": structure["type"]
        }

    if close < support - atr * BREAKOUT_BUFFER_ATR:
        return {
            "direction": "SHORT",
            "time": df.index[-1].isoformat(),
            "close": close,
            "structure": structure["type"]
        }

    return None


# =========================================================
# TELEGRAM
# =========================================================

def telegram_config():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        raise RuntimeError(
            "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID"
        )

    return token, chat_id


def send_photo(path, caption):
    token, chat_id = telegram_config()

    url = f"https://api.telegram.org/bot{token}/sendPhoto"

    with open(path, "rb") as photo:
        response = requests.post(
            url,
            data={
                "chat_id": chat_id,
                "caption": caption
            },
            files={"photo": photo},
            timeout=30
        )

    response.raise_for_status()

    result = response.json()

    if not result.get("ok"):
        raise RuntimeError("Telegram rejected photo")

    return True


def send_text(message):
    token, chat_id = telegram_config()

    response = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data={
            "chat_id": chat_id,
            "text": message
        },
        timeout=30
    )

    response.raise_for_status()

    result = response.json()

    if not result.get("ok"):
        raise RuntimeError("Telegram rejected message")

    return True


# =========================================================
# CHART
# =========================================================

def build_chart(symbol, df, direction, signal_time, trend_points):
    chart_path = CHART_DIR / f"{symbol}_{direction}.png"

    data = df.tail(100).copy()

    fig, ax = plt.subplots(figsize=(14, 8))

    fig.patch.set_facecolor("#101820")
    ax.set_facecolor("#101820")

    x_values = mdates.date2num(data.index.to_pydatetime())

    if len(x_values) > 1:
        candle_width = (
            np.median(np.diff(x_values)) * 0.65
        )
    else:
        candle_width = 0.001

    for x, (_, row) in zip(x_values, data.iterrows()):
        open_price = float(row["Open"])
        high_price = float(row["High"])
        low_price = float(row["Low"])
        close_price = float(row["Close"])

        bullish = close_price >= open_price
        candle_color = "#00c087" if bullish else "#f6465d"

        ax.plot(
            [x, x],
            [low_price, high_price],
            color=candle_color,
            linewidth=1
        )

        body_bottom = min(open_price, close_price)
        body_height = abs(close_price - open_price)

        if body_height == 0:
            body_height = max(
                float(row["ATR"]) * 0.02
                if np.isfinite(row["ATR"]) else 0.00001,
                0.00001
            )

        rect = Rectangle(
            (x - candle_width / 2, body_bottom),
            candle_width,
            body_height,
            facecolor=candle_color,
            edgecolor=candle_color
        )

        ax.add_patch(rect)

    # Dynamic support/resistance line
    if len(trend_points) >= 2:
        p1 = trend_points[-2]
        p2 = trend_points[-1]

        t1 = parse_time(p1["time"])
        t2 = parse_time(p2["time"])

        if t1 is not None and t2 is not None:
            line_times = [
                t1.to_pydatetime(),
                t2.to_pydatetime()
            ]

            line_prices = [
                float(p1["price"]),
                float(p2["price"])
            ]

            ax.plot(
                line_times,
                line_prices,
                color="#f0b90b",
                linewidth=2,
                linestyle="--",
                label="Dynamic Trendline"
            )

    signal_dt = parse_time(signal_time)

    if signal_dt is not None:
        signal_row = data[
            data.index == signal_dt
        ]

        if not signal_row.empty:
            marker_price = (
                float(signal_row.iloc[0]["Low"])
                if direction == "LONG"
                else float(signal_row.iloc[0]["High"])
            )

            ax.scatter(
                [signal_dt.to_pydatetime()],
                [marker_price],
                color="#00c087" if direction == "LONG" else "#f6465d",
                s=130,
                marker="^" if direction == "LONG" else "v",
                zorder=5
            )

    ax.set_title(
        f"SMART RADAR | {symbol} | {direction}",
        color="white",
        fontsize=16
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%m-%d %H:%M")
    )

    ax.tick_params(colors="white")
    ax.grid(
        True,
        color="#34404a",
        alpha=0.35
    )

    for spine in ax.spines.values():
        spine.set_color("#34404a")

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
# SIGNAL DEDUPLICATION
# =========================================================

def signal_key(symbol, direction, breakout_time, confirmation_time):
    return "|".join([
        symbol,
        direction,
        str(breakout_time),
        str(confirmation_time)
    ])


def send_signal(symbol, direction, df, confirmation_time, trend_points, state, setup):
    key = signal_key(
        symbol,
        direction,
        setup["breakout_time"],
        confirmation_time
    )

    if key in state["sent"]:
        logging.info("Duplicate signal blocked: %s", key)
        return False

    chart = build_chart(
        symbol,
        df,
        direction,
        confirmation_time,
        trend_points
    )

    caption = f"SMART RADAR | {symbol} | {direction}"

    try:
        send_photo(chart, caption)

        # فقط بعد از موفقیت ارسال ثبت می‌شود.
        state["sent"][key] = iso_now()

        logging.info(
            "SIGNAL SENT | %s | %s | %s",
            symbol,
            direction,
            confirmation_time
        )

        return True

    except Exception as exc:
        logging.error("Signal send failed: %s", exc)
        return False


# =========================================================
# EARLY TREND WARNING
# =========================================================

def check_dynamic_warning(symbol, df, trend, state):
    if not trend:
        return

    if trend.get("warning_sent"):
        return

    direction = trend.get("direction")
    points = trend.get("line_points", [])

    if len(points) < 2:
        return

    last = df.iloc[-1]
    last_time = df.index[-1]

    dynamic_value = line_value(
        points,
        last_time.isoformat()
    )

    if dynamic_value is None:
        return

    close = float(last["Close"])

    broken = (
        direction == "LONG" and close < dynamic_value
    ) or (
        direction == "SHORT" and close > dynamic_value
    )

    if not broken:
        return

    message = (
        f"⚠️ SMART RADAR | EARLY WARNING\n"
        f"SYMBOL: {symbol}\n"
        f"TREND: {direction}\n"
        f"هشدار: خط داینامیک روند شکسته شده است.\n"
        f"احتمال تضعیف یا پایان روند وجود دارد.\n"
        f"از ورود جدید در جهت روند فعلی خودداری شود.\n"
        f"این پیام دستور بستن خودکار معامله نیست."
    )

    try:
        send_text(message)
        trend["warning_sent"] = True
        trend["warning_time"] = iso_now()

        logging.warning(
            "DYNAMIC TREND WARNING | %s | %s",
            symbol,
            direction
        )

    except Exception as exc:
        logging.error("Warning send failed: %s", exc)


# =========================================================
# SETUP EXPIRATION
# =========================================================

def expire_old_setup(symbol, state):
    setup = state["setups"].get(symbol)

    if not setup:
        return

    if age_hours(setup.get("created_at")) > MAX_SETUP_AGE_HOURS:
        logging.info("Setup expired: %s", symbol)
        state["setups"].pop(symbol, None)


def expire_old_trend(symbol, state):
    trend = state["trends"].get(symbol)

    if not trend:
        return

    if age_hours(trend.get("created_at")) > MAX_TREND_AGE_HOURS:
        logging.info("Trend expired: %s", symbol)
        state["trends"].pop(symbol, None)


# =========================================================
# PIVOT HELPERS
# =========================================================

def pivots_after(pivots, timestamp):
    base = parse_time(timestamp)

    if base is None:
        return []

    result = []

    for pivot in pivots:
        pivot_time = parse_time(pivot["time"])

        if pivot_time is not None and pivot_time > base:
            result.append(pivot)

    return result


# =========================================================
# SETUP ENGINE
# =========================================================

def process_setup(symbol, df, highs, lows, state):
    setup = state["setups"].get(symbol)

    if not setup:
        return

    direction = setup["direction"]
    breakout_time = setup["breakout_time"]

    if direction == "LONG":

        if setup["phase"] == "WAIT_HIGHER_HIGH":
            candidates = pivots_after(highs, breakout_time)

            valid = [
                p for p in candidates
                if p["price"] > setup["breakout_close"]
            ]

            if valid:
                highest = max(
                    valid,
                    key=lambda p: p["price"]
                )

                setup["extreme_time"] = highest["time"]
                setup["extreme_price"] = highest["price"]
                setup["phase"] = "WAIT_CONFIRMED_LOW"

                logging.info(
                    "HIGHER HIGH CONFIRMED | %s",
                    symbol
                )

        if setup["phase"] == "WAIT_CONFIRMED_LOW":
            candidates = pivots_after(
                lows,
                setup["extreme_time"]
            )

            if candidates:
                confirmation = candidates[0]

                # خط حمایت باید از کف‌های فرکتالی معتبر ساخته شود.
                valid_lows = [
                    p for p in lows
                    if parse_time(p["time"]) is not None
                    and parse_time(p["time"]) > parse_time(breakout_time)
                    and parse_time(p["time"]) <= parse_time(confirmation["time"])
                ]

                line_points = update_dynamic_points(
                    [],
                    valid_lows,
                    "LONG"
                )

                sent = send_signal(
                    symbol,
                    "BUY",
                    df,
                    confirmation["time"],
                    line_points,
                    state,
                    setup
                )

                if sent:
                    state["trends"][symbol] = {
                        "direction": "LONG",
                        "created_at": iso_now(),
                        "line_points": line_points,
                        "warning_sent": False
                    }

                    state["setups"].pop(symbol, None)

    elif direction == "SHORT":

        if setup["phase"] == "WAIT_LOWER_LOW":
            candidates = pivots_after(lows, breakout_time)

            valid = [
                p for p in candidates
                if p["price"] < setup["breakout_close"]
            ]

            if valid:
                lowest = min(
                    valid,
                    key=lambda p: p["price"]
                )

                setup["extreme_time"] = lowest["time"]
                setup["extreme_price"] = lowest["price"]
                setup["phase"] = "WAIT_CONFIRMED_HIGH"

                logging.info(
                    "LOWER LOW CONFIRMED | %s",
                    symbol
                )

        if setup["phase"] == "WAIT_CONFIRMED_HIGH":
            candidates = pivots_after(
                highs,
                setup["extreme_time"]
            )

            if candidates:
                confirmation = candidates[0]

                valid_highs = [
                    p for p in highs
                    if parse_time(p["time"]) is not None
                    and parse_time(p["time"]) > parse_time(breakout_time)
                    and parse_time(p["time"]) <= parse_time(confirmation["time"])
                ]

                line_points = update_dynamic_points(
                    [],
                    valid_highs,
                    "SHORT"
                )

                sent = send_signal(
                    symbol,
                    "SELL",
                    df,
                    confirmation["time"],
                    line_points,
                    state,
                    setup
                )

                if sent:
                    state["trends"][symbol] = {
                        "direction": "SHORT",
                        "created_at": iso_now(),
                        "line_points": line_points,
                        "warning_sent": False
                    }

                    state["setups"].pop(symbol, None)


# =========================================================
# TREND UPDATE
# =========================================================

def update_trend(symbol, df, highs, lows, state):
    trend = state["trends"].get(symbol)

    if not trend:
        return

    direction = trend["direction"]

    candidates = lows if direction == "LONG" else highs

    points = update_dynamic_points(
        trend.get("line_points", []),
        candidates,
        direction
    )

    trend["line_points"] = points

    check_dynamic_warning(
        symbol,
        df,
        trend,
        state
    )


# =========================================================
# SCAN ONE SYMBOL
# =========================================================

def scan_one(symbol, ticker, state):
    logging.info("START SCAN | %s | %s", symbol, ticker)

    df = fetch_data(ticker)

    if df is None:
        logging.info("SKIP | %s | NO FRESH DATA", symbol)
        return

    df = add_indicators(df)

    highs, lows = confirmed_pivots(df)

    if not np.isfinite(df["ATR"].iloc[-1]):
        logging.info("SKIP | %s | ATR NOT READY", symbol)
        return

    expire_old_setup(symbol, state)
    expire_old_trend(symbol, state)

    update_trend(
        symbol,
        df,
        highs,
        lows,
        state
    )

    if symbol in state["setups"]:
        setup = state["setups"][symbol]

        logging.info(
            "SETUP ACTIVE | %s | %s | %s",
            symbol,
            setup["direction"],
            setup["phase"]
        )

        process_setup(
            symbol,
            df,
            highs,
            lows,
            state
        )

        return

    structure = detect_structure(
        df,
        highs,
        lows
    )

    if structure is None:
        logging.info("NO STRUCTURE | %s", symbol)
        return

    breakout = find_new_breakout(
        df,
        structure
    )

    if breakout is None:
        logging.info(
            "STRUCTURE FOUND, NO BREAKOUT | %s | %s",
            symbol,
            structure["type"]
        )
        return

    direction = breakout["direction"]

    # پس از هشدار شکست خط، ورود مجدد در همان جهت مسدود می‌شود.
    trend = state["trends"].get(symbol)

    if (
        trend
        and trend.get("direction") == direction
        and trend.get("warning_sent")
    ):
        logging.info(
            "ENTRY BLOCKED AFTER WARNING | %s | %s",
            symbol,
            direction
        )
        return

    phase = (
        "WAIT_HIGHER_HIGH"
        if direction == "LONG"
        else "WAIT_LOWER_LOW"
    )

    state["setups"][symbol] = {
        "direction": direction,
        "phase": phase,
        "breakout_time": breakout["time"],
        "breakout_close": breakout["close"],
        "structure": breakout["structure"],
        "created_at": iso_now()
    }

    logging.info(
        "BREAKOUT DETECTED | %s | %s | %s",
        symbol,
        direction,
        phase
    )


# =========================================================
# MAIN
# =========================================================

def main():
    telegram_config()

    state = load_state()

    for symbol, ticker in SYMBOLS.items():
        try:
            scan_one(
                symbol,
                ticker,
                state
            )

        except Exception as exc:
            logging.exception(
                "SYMBOL ERROR | %s | %s",
                symbol,
                exc
            )

        finally:
            save_state(state)
            time.sleep(0.25)

    logging.info("SCAN COMPLETED")


if __name__ == "__main__":
    main()