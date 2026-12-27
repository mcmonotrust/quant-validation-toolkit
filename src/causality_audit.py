"""
================================================================================
CAUSALITY & LOOKAHEAD BIAS AUDIT UTILITIES (SYNTHETIC ENGINEERING DEMO)
================================================================================
Software engineering demonstration only — NOT financial or investment advice.
Provided "AS IS". Users must independently verify and validate all code and
outputs on their own side before any use.
================================================================================
"""
from typing import Callable
import numpy as np


def rolling_slope_buggy(prices: np.ndarray, window: int = 20) -> np.ndarray:
    """
    INTENTIONALLY BUGGY EXAMPLE: Demonstrates a real-world NumPy convolution slice
    bug (`[window-1 : T+window-1]`) that accidentally computes a forward-looking
    weighted numerator while keeping trailing denominators — creating severe
    lookahead bias in backtests.
    """
    y = np.asarray(prices, dtype=float)
    n = len(y)
    t = np.arange(window, dtype=float)
    kernel_ty = t[::-1]
    st = t.sum()
    stt = (t * t).sum()
    denom = window * stt - st * st

    # Trailing plain sum
    csum = np.concatenate([[0.0], np.cumsum(y)])
    sy = np.full(n, np.nan)
    sy[window - 1:] = csum[window:] - csum[:-window]

    # BUGGY SLICE: shifts weighted sum forward by (window - 1) bars!
    conv_full = np.convolve(y, kernel_ty, mode="full")
    sty_buggy = conv_full[window - 1: n + window - 1]

    slope = (window * sty_buggy - st * sy) / denom
    slope[:window - 1] = np.nan
    return slope


def rolling_slope_honest(prices: np.ndarray, window: int = 20) -> np.ndarray:
    """
    CAUSAL TRAILING ROLLING LINEAR REGRESSION SLOPE:
    Uses the strictly causal slice `[:n]` on `np.convolve(..., mode='full')`,
    ensuring output[i] depends ONLY on prices[i - window + 1 : i + 1].
    """
    y = np.asarray(prices, dtype=float)
    n = len(y)
    t = np.arange(window, dtype=float)
    # Note: np.convolve(y, k, 'full')[i] = sum_{m=0}^{W-1} k[m] * y[i - m].
    # We want sum_{j=0}^{W-1} j * y[i - W + 1 + j] = sum_{m=0}^{W-1} (W - 1 - m) * y[i - m].
    kernel_ty = (window - 1) - t
    st = t.sum()
    stt = (t * t).sum()
    denom = window * stt - st * st

    csum = np.concatenate([[0.0], np.cumsum(y)])
    sy = np.full(n, np.nan)
    sy[window - 1:] = csum[window:] - csum[:-window]

    sty_causal = np.convolve(y, kernel_ty, mode="full")[:n]
    slope = (window * sty_causal - st * sy) / denom
    slope[:window - 1] = np.nan
    return slope


def assert_causal_signal(
    signal_fn: Callable[[np.ndarray], np.ndarray],
    series: np.ndarray,
    cutoff_idx: int,
    perturbation: float = 1000.0,
    atol: float = 1e-10,
) -> bool:
    """
    Future-Perturbation Causality Test:
    Modifies all input observations strictly AFTER `cutoff_idx` and checks whether
    any signal value at index <= `cutoff_idx` changes. Returns True iff strictly causal.
    """
    base = np.asarray(series, dtype=float)
    perturbed = base.copy()
    perturbed[cutoff_idx + 1:] = perturbed[cutoff_idx + 1:] + perturbation

    sig_base = signal_fn(base)[: cutoff_idx + 1]
    sig_pert = signal_fn(perturbed)[: cutoff_idx + 1]

    mask = ~np.isnan(sig_base) & ~np.isnan(sig_pert)
    if np.any(np.isnan(sig_base) != np.isnan(sig_pert)):
        return False
    return bool(np.allclose(sig_base[mask], sig_pert[mask], atol=atol, rtol=1e-9))
