from typing import Optional
import numpy as np

FEATURE_COLUMNS = [
    "return1",
    "return3",
    "logReturn1",
    "ema9DistPct",
    "ema20DistPct",
    "ema50DistPct",
    "rsi14",
    "macdHistogram",
    "adx14",
    "atr14",
    "bbWidthPct",
    "bodyRatio",
    "upperWickRatio",
    "lowerWickRatio",
    "structureCode",
    "volatilityPct",
    "hourUtcSin",
    "hourUtcCos",
    "trendStrength",
    "momentumScore",
]


def feature_dict_to_vector(features: dict) -> np.ndarray:
    """Convert a leakage-free feature dict from the Node backend to a numeric vector."""
    vals = []
    for col in FEATURE_COLUMNS:
        raw = features.get(col)
        if raw is None or not isinstance(raw, (int, float)) or not np.isfinite(raw):
            vals.append(0.0)
        else:
            vals.append(float(raw))
    return np.asarray([vals], dtype=np.float32)


def build_label(current_close: float, future_close: float, threshold_pct: float = 0.01) -> Optional[int]:
    """
    Create 3-class target for 2-minute horizon:
      2 = UP, 0 = DOWN, 1 = NEUTRAL
    Strictly uses future_close from bar[t+1] during offline training only.
    """
    if current_close <= 0 or future_close <= 0:
        return None
    ret_pct = ((future_close - current_close) / current_close) * 100.0
    if ret_pct >= threshold_pct:
        return 2
    if ret_pct <= -threshold_pct:
        return 0
    return 1
