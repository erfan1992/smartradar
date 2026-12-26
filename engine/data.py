from __future__ import annotations
import logging
from datetime import datetime, timezone
import pandas as pd
import yfinance as yf

LOG = logging.getLogger(__name__)


def fetch_ohlcv(ticker: str, period: str, interval: str,
                min_bars: int = 100, stale_minutes: int = 20):
    """Download candles, normalize Yahoo's varying column format, drop live bar.

    Returns None (never raises) when data is missing/invalid/stale so one
    symbol — e.g. a closed market such as GC=F on weekends — never stops
    the scan of the remaining open markets. Stale data never produces a
    signal; it is simply skipped for that symbol only.
    """
    try:
        df = yf.download(
            ticker, period=period, interval=interval, auto_adjust=False,
            progress=False, threads=False
        )
        if df is None or df.empty:
            LOG.info("%s: no data returned", ticker)
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        cols = ["Open", "High", "Low", "Close", "Volume"]
        if not all(c in df.columns for c in cols):
            LOG.info("%s: unexpected columns %s", ticker, list(df.columns))
            return None
        df = df[cols].copy().dropna(subset=["Open", "High", "Low", "Close"])
        df.index = pd.to_datetime(df.index, utc=True)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        # Exclude the currently-forming candle to avoid look-ahead/repainting.
        if len(df) > 1:
            df = df.iloc[:-1].copy()
        if len(df) < min_bars:
            LOG.info("%s: insufficient bars (%d < %d)", ticker, len(df), min_bars)
            return None
        age = (datetime.now(timezone.utc) - df.index[-1].to_pydatetime()).total_seconds()
        if age > stale_minutes * 60:
            LOG.info("Stale data rejected: %s age=%.1fm (skipped; scan continues)", ticker, age / 60)
            return None
        return df
    except Exception as exc:
        LOG.warning("Yahoo download failed for %s: %s", ticker, exc)
        return None
