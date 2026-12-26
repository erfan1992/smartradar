import pandas as pd
from evaluation.split import chronological_split
from backtest.engine import summarize


def test_chronological_split_keeps_order():
    frame = pd.DataFrame({"x": range(100)})
    dev, holdout = chronological_split(frame, 0.7, 5)
    assert dev.x.max() < holdout.x.min()


def test_empty_backtest_summary():
    result = summarize([])
    assert result["trades"] == 0
    assert result["net_r"] == 0.0
