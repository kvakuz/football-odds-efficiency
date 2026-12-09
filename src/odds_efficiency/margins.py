"""Turn bookmaker odds into probabilities by removing the margin (overround).

Raw implied probabilities ``1 / odds`` sum to more than 1; the excess is the
bookmaker's margin. *How* the margin is spread over outcomes matters for
calibration studies: if the bookmaker loads more margin on longshots, the
proportional method will overstate longshot probabilities and *create* an
apparent favourite-longshot bias.

All functions take an ``(n, k)`` array of decimal odds (rows = matches,
columns = outcomes, e.g. home/draw/away) and return an ``(n, k)`` array of
probabilities whose rows sum to 1. Rows containing NaN return NaN.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

METHODS = ("proportional", "shin", "power")


def implied(odds: np.ndarray) -> np.ndarray:
    """Raw implied probabilities ``1 / odds`` (still containing the margin)."""
    return 1.0 / np.asarray(odds, dtype=float)


def overround(odds: np.ndarray) -> np.ndarray:
    """Sum of implied probabilities per row; 1.05 means a 5% margin."""
    return implied(odds).sum(axis=1)


def proportional(odds: np.ndarray) -> np.ndarray:
    """Scale implied probabilities so they sum to 1 (assumes margin ∝ probability)."""
    pi = implied(odds)
    return pi / pi.sum(axis=1, keepdims=True)


def _bisect(
    f: Callable[[np.ndarray], np.ndarray],
    lo: float,
    hi: float,
    n: int,
    iters: int = 60,
) -> np.ndarray:
    """Vectorised bisection: find x per row with f(x) = 0, for f decreasing in x."""
    lo_arr = np.full(n, lo)
    hi_arr = np.full(n, hi)
    for _ in range(iters):
        mid = (lo_arr + hi_arr) / 2
        positive = f(mid) > 0
        lo_arr = np.where(positive, mid, lo_arr)
        hi_arr = np.where(positive, hi_arr, mid)
    return (lo_arr + hi_arr) / 2


def _shin_probs(pi: np.ndarray, z: np.ndarray) -> np.ndarray:
    total = pi.sum(axis=1, keepdims=True)
    z = z[:, None]
    return (np.sqrt(z**2 + 4 * (1 - z) * pi**2 / total) - z) / (2 * (1 - z))


def shin(odds: np.ndarray) -> np.ndarray:
    """Shin (1993) method: margin as protection against insider traders.

    Solves for the share of insider money ``z`` per match. Puts relatively more
    of the margin on longshots than the proportional method. Rows with no
    margin (overround <= 1) fall back to proportional normalisation.
    """
    pi = implied(odds)
    valid = np.isfinite(pi).all(axis=1) & (pi.sum(axis=1) > 1)
    out = proportional(odds)
    if valid.any():
        pv = pi[valid]
        z = _bisect(lambda z: _shin_probs(pv, z).sum(axis=1) - 1, 0.0, 0.99, len(pv))
        out[valid] = _shin_probs(pv, z)
    return out


def power(odds: np.ndarray) -> np.ndarray:
    """Power method: ``p_i = (1/odds_i) ** k`` with k chosen so probabilities sum to 1.

    Because raising to a power k > 1 shrinks small numbers relatively more,
    this also moves margin towards longshots.
    """
    pi = implied(odds)
    valid = np.isfinite(pi).all(axis=1)
    out = np.full_like(pi, np.nan)
    if valid.any():
        pv = pi[valid]
        k = _bisect(lambda k: (pv ** k[:, None]).sum(axis=1) - 1, 0.1, 10.0, len(pv))
        out[valid] = pv ** k[:, None]
    return out


def remove_margin(odds: np.ndarray, method: str = "shin") -> np.ndarray:
    """Dispatch to one of :data:`METHODS`."""
    funcs = {"proportional": proportional, "shin": shin, "power": power}
    if method not in funcs:
        raise ValueError(f"Unknown method {method!r}, choose from {METHODS}")
    return funcs[method](np.asarray(odds, dtype=float))
