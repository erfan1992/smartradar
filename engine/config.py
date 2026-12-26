"""Central configuration. Extend SYMBOLS to add markets."""
import os

INTERVAL = "5m"
PERIOD = os.getenv("YF_PERIOD", "60d")
MIN_BARS = int(os.getenv("MIN_BARS", "100"))
STALE_MINUTES = int(os.getenv("STALE_MINUTES", "20"))
SCAN_PAUSE = float(os.getenv("SCAN_PAUSE", "0.2"))
ATR_PERIOD = 14
PIVOT_LEFT = 3
PIVOT_RIGHT = 3
MIN_SIGNAL_SCORE = int(os.getenv("MIN_SIGNAL_SCORE", "7"))

# Yahoo Finance symbols are examples/approximations; verify contract mapping,
# session hours, and data quality before enabling live alerts.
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
}
