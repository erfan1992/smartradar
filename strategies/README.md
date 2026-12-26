# Strategy registry

Place versioned strategy specifications here. The current scanner uses
`confirmed_structure_breakout_v1` from `engine/strategy.py`.

Do not treat the current rule score as a calibrated probability. Any new strategy
must pass chronological Dev and untouched Holdout evaluation before promotion.
