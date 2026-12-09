"""Can a simple betting rule beat the market out-of-sample?

Every strategy is a rule that selects (match, outcome) bets from a table built
by :func:`build_bets`. Parameters are chosen with a **walk-forward** scheme:
for each test season, pick the parameter that did best on all *earlier*
seasons, then bet the test season with it. Only test-season bets are reported.

Bets are flat 1-unit stakes. Uncertainty comes from a bootstrap over *match
days*, which keeps bets on the same day (correlated through shared news,
weather, etc.) together.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from odds_efficiency.calibration import RESULT_TO_OUTCOME, odds_matrix
from odds_efficiency.clean import OUTCOMES
from odds_efficiency.margins import overround, remove_margin

# Best-price lines with an overround this low are almost surely data errors
# (one bookmaker's mistyped price), not bettable arbitrage.
MIN_MAX_OVERROUND = 0.97


def build_bets(
    matches: pd.DataFrame,
    price_book: str,
    fair_book: str = "pin",
    close_book: str = "pin_close",
    method: str = "shin",
) -> pd.DataFrame:
    """One row per (match, outcome) with the price we could bet at and fair probabilities.

    - ``odds``: price available at ``price_book`` (e.g. 'max' = best in market, 'b365')
    - ``p_fair``: margin-free probability from the sharp ``fair_book`` at the same time
    - ``p_close``: margin-free probability from the sharp closing line (for CLV)
    """
    m = matches.copy()
    if price_book.startswith("max"):
        bad = overround(odds_matrix(m, price_book)) < MIN_MAX_OVERROUND
        m.loc[bad, [f"{price_book}_{o}" for o in OUTCOMES]] = np.nan

    books = [price_book, fair_book, close_book]
    cols = [f"{b}_{o}" for b in books for o in OUTCOMES]
    m = m.dropna(subset=cols).reset_index(names="match_id")

    price = odds_matrix(m, price_book)
    p_fair = remove_margin(odds_matrix(m, fair_book), method)
    p_close = remove_margin(odds_matrix(m, close_book), method)
    fav = np.argmin(odds_matrix(m, fair_book), axis=1)

    frames = []
    for j, o in enumerate(OUTCOMES):
        frames.append(
            pd.DataFrame(
                {
                    "match_id": m["match_id"],
                    "league": m["league"],
                    "season": m["season"],
                    "date": m["date"],
                    "outcome": o,
                    "odds": price[:, j],
                    "p_fair": p_fair[:, j],
                    "p_close": p_close[:, j],
                    "is_favourite": fav == j,
                    "won": (m["result"].map(RESULT_TO_OUTCOME) == o).to_numpy(),
                }
            )
        )
    bets = pd.concat(frames, ignore_index=True)
    bets["edge"] = (
        bets["p_fair"] * bets["odds"] - 1
    )  # expected return per unit if p_fair is true
    bets["profit"] = np.where(bets["won"], bets["odds"] - 1, -1.0)
    # Closing line value: how much better our price is than the fair closing price.
    bets["clv"] = bets["odds"] * bets["p_close"] - 1
    return bets.sort_values(["date", "match_id", "outcome"]).reset_index(drop=True)


# --- strategies: (bets, param) -> boolean mask -------------------------------------------

Strategy = Callable[[pd.DataFrame, object], pd.Series]


def back_favourites(bets: pd.DataFrame, _param: object = None) -> pd.Series:
    """Bet on the sharp bookmaker's favourite in every match."""
    return bets["is_favourite"]


def odds_range(bets: pd.DataFrame, bounds: tuple[float, float]) -> pd.Series:
    """Bet every outcome priced in ``[low, high)`` — exploits FLB if it exists."""
    low, high = bounds
    return (bets["odds"] >= low) & (bets["odds"] < high)


def value_bets(bets: pd.DataFrame, threshold: float) -> pd.Series:
    """Bet when the price beats the sharp fair price by more than ``threshold``."""
    return bets["edge"] > threshold


ODDS_RANGE_GRID = [
    (lo, hi)
    for lo in (1.0, 1.25, 1.5, 2.0, 3.0, 5.0)
    for hi in (1.5, 2.0, 3.0, 5.0, 10.0, 1e9)
    if hi > lo
]
VALUE_GRID = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1]


# --- evaluation ----------------------------------------------------------------------------


@dataclass
class Result:
    n_bets: int
    roi: float
    roi_low: float  # 95% bootstrap CI
    roi_high: float
    mean_clv: float
    clv_low: float  # 95% normal CI; CLV is far less noisy than realised profit
    clv_high: float
    hit_rate: float

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def bootstrap_roi(
    selected: pd.DataFrame, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% CI for ROI, resampling whole match days."""
    if selected.empty:
        return np.nan, np.nan
    by_day = selected.groupby("date")["profit"].agg(["sum", "size"])
    s, n = by_day["sum"].to_numpy(), by_day["size"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    rois = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    return tuple(np.percentile(rois, [2.5, 97.5]))


def evaluate(selected: pd.DataFrame) -> Result:
    lo, hi = bootstrap_roi(selected)
    clv = selected["clv"]
    clv_se = clv.std() / np.sqrt(len(clv)) if len(clv) > 1 else np.nan
    return Result(
        n_bets=len(selected),
        roi=selected["profit"].mean() if len(selected) else np.nan,
        roi_low=lo,
        roi_high=hi,
        mean_clv=clv.mean() if len(selected) else np.nan,
        clv_low=clv.mean() - 1.96 * clv_se,
        clv_high=clv.mean() + 1.96 * clv_se,
        hit_rate=selected["won"].mean() if len(selected) else np.nan,
    )


def walk_forward(
    bets: pd.DataFrame,
    strategy: Strategy,
    grid: Iterable[object],
    min_train_seasons: int = 3,
    min_train_bets: int = 300,
) -> pd.DataFrame:
    """Out-of-sample bets: for each season, use the parameter that was best before it.

    Returns the selected test-season bets with a ``param`` column.
    """
    grid = list(grid)
    seasons = sorted(bets["season"].unique())
    out = []
    for i in range(min_train_seasons, len(seasons)):
        train = bets[bets["season"].isin(seasons[:i])]
        test = bets[bets["season"] == seasons[i]]
        best, best_roi = None, -np.inf
        for param in grid:
            sel = train[strategy(train, param)]
            if len(sel) >= min_train_bets and sel["profit"].mean() > best_roi:
                best, best_roi = param, sel["profit"].mean()
        if best is None:
            continue
        chosen = test[strategy(test, best)].copy()
        chosen["param"] = [best] * len(chosen)
        out.append(chosen)
    return (
        pd.concat(out, ignore_index=True) if out else bets.iloc[:0].assign(param=None)
    )


def in_sample_best(
    bets: pd.DataFrame, strategy: Strategy, grid: Iterable[object]
) -> tuple:
    """The best parameter on the *whole* sample — what a naive backtest would report."""
    best = max(
        (p for p in grid if strategy(bets, p).sum() >= 300),
        key=lambda p: bets.loc[strategy(bets, p), "profit"].mean(),
    )
    return best, evaluate(bets[strategy(bets, best)])
