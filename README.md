# Smart Radar — smartradar

Multi-market, 5-minute, signal-only research scanner.

## Important status
- Uses Yahoo Finance through `yfinance`; no market-data API key is required.
- Telegram uses the existing `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` GitHub secrets.
- `TELEGRAM_ENABLED` defaults to `true` in the workflow and in `smart_radar.py`: sending is ON whenever both secrets are set. To pause sending without removing secrets, set the repository Variable `TELEGRAM_ENABLED` to `false`.
- Signals are sent only after validation (trend/breakout on closed candles, valid entry/stop/TP1–TP3, finite risk:reward). Each confirmed signal is sent once per closed candle; `data/state.json` records successful sends so reruns never resend. A failed send is not marked sent and is retried on the next run.
- A symbol with stale data (e.g. a closed market) is skipped for that run only; the scan of all other markets continues. No signal is ever generated from stale data.
- No exchange connection, broker connection, order execution, or automatic trading exists.
- The current score is a transparent rule score, **not** a neural-network probability.
- Overnight job is a bounded audit scaffold in `SHADOW_ONLY`; it does not train a neural network or promote code.
- `.claude/agents/` contains role instructions, not autonomous running agents. Running actual Claude/Opus agents requires an authorized model runtime and may require paid/API access.

## Files
- `smart_radar.py`: scheduled scanner entrypoint (keep this name).
- `smart-radar.yml`: five-minute GitHub Actions workflow (keep this name).
- `requirements.txt`: Python dependencies.
- `engine/`: data, indicators, strategy, and state.
- `backtest/`, `evaluation/`, `learning/`: research scaffolding.
- `.claude/agents/`: eight role definitions.

## GitHub setup
Settings → Secrets and variables → Actions:

1. **Secrets** (tab “Secrets”):
   - `TELEGRAM_BOT_TOKEN` — token from @BotFather for your signal bot.
   - `TELEGRAM_CHAT_ID` — numeric chat/channel ID where signals go (for a channel: add the bot as admin, then use the channel’s `-100…` ID).
2. **Variables** (tab “Variables”):
   - `TELEGRAM_ENABLED` — leave unset for the default `true` (sending ON), or set to `false` only to temporarily pause sending.
3. Keep the workflow at `.github/workflows/smart-radar.yml` (name “Smart Radar”, every 5 minutes, Python 3.11) and the entrypoint named `smart_radar.py`.
4. Run the workflow manually once (Actions → Smart Radar → Run workflow) and inspect the logs and `data/state.json`. The token is never printed in logs.

> Note: a real Telegram send was **not** test-fired from the development sandbox (no bot token is available there). Delivery code is covered by unit tests with mocked HTTP; the first real confirmation is the first manual workflow run after the secrets above are set.

## Workflow placement
The ZIP includes workflow templates at the root for convenience:
- Move `smart-radar.yml` to `.github/workflows/smart-radar.yml`.
- Move `overnight.yml` to `.github/workflows/overnight.yml`.

GitHub Actions only discovers workflow YAML files inside `.github/workflows/`.

## Data and timeframe
The scanner requests Yahoo Finance `5m` candles and discards the newest candle as potentially incomplete.
Yahoo intraday history/availability and symbol mappings vary by instrument and region. Some indices/FX symbols may not provide reliable volume. A symbol with stale or insufficient data is skipped; no synthetic signals are generated.

## Validation
Install and test:
```bash
pip install -r requirements.txt
pytest -q
python smart_radar.py
```

## Research safety
The provided backtest utilities are preliminary scaffolding, not a completed strategy-validation system. Fees, spread, slippage, contract sizing, market sessions, and robust out-of-sample testing must be added per instrument before judging performance. The overnight job never merges or deploys.
