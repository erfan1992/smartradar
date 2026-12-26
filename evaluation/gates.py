"""Conservative promotion gates. These are configurable research thresholds."""
def passes_candidate(metrics, min_trades=100, min_pf=1.30, max_dd_r=10.0):
    return (
        metrics.get("trades", 0) >= min_trades
        and metrics.get("profit_factor", 0) >= min_pf
        and metrics.get("max_drawdown_r", float("inf")) >= -max_dd_r
    )
