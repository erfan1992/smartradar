# Smart Radar — smartradar

Multi-market, 5-minute, signal-only research scanner.

## Important status
- Uses Yahoo Finance through `yfinance`; no market-data API key is required.
- Telegram uses the existing `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` GitHub secrets.
- `TELEGRAM_ENABLED` defaults to `false`. Enable it only after checking data quality and paper-testing.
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
1. Upload the ZIP contents into the existing `smartradar` repository, preserving paths.
2. Keep the workflow file at `.github/workflows/smart-radar.yml` (move the provided root-level copy there).
3. Keep the scanner entrypoint named `smart_radar.py`.
4. Add repository Actions secrets `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
5. Initially leave repository variable `TELEGRAM_ENABLED` unset or set it to `false`.
6. Run the workflow manually and inspect logs and `data/state.json`.
7. Only after paper-testing, set repository variable `TELEGRAM_ENABLED` to `true`.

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
