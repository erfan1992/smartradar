"""Chronological, non-random Dev/Holdout split to reduce leakage."""


def chronological_split(frame, dev_fraction=0.70, embargo_bars=20):
    if not 0.5 <= dev_fraction <= 0.9:
        raise ValueError("dev_fraction must be between 0.5 and 0.9")
    cut = int(len(frame) * dev_fraction)
    dev = frame.iloc[:cut].copy()
    holdout = frame.iloc[min(len(frame), cut + embargo_bars):].copy()
    return dev, holdout
