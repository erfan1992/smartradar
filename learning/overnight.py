"""Bounded offline research placeholder: no model API, no auto-promotion, no deploy."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT_SECONDS = 30 * 60


def main():
    started = time.monotonic()
    report_dir = ROOT / "data" / "research"
    report_dir.mkdir(parents=True, exist_ok=True)
    state_path = ROOT / "data" / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"signals": []}
    # This first safe iteration audits stored candidates; it does not mutate strategy.
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": "SHADOW_ONLY",
        "duration_limit_seconds": LIMIT_SECONDS,
        "stored_signal_records": len(state.get("signals", [])),
        "changes_proposed": 0,
        "auto_merge": False,
        "auto_deploy": False,
        "note": "No candidate is promoted. Add a validated walk-forward evaluator before strategy tuning.",
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    out = report_dir / f"overnight-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
