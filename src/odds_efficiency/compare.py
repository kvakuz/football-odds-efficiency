"""Sharp vs soft: compare bookmakers' probability forecasts on the same matches.

Comparisons are only fair on a *common sample* — matches where every compared
bookmaker offers a complete 1X2 line — otherwise differences in forecast scores
could come from different matches rather than different forecasters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from odds_efficiency.calibration import RESULT_TO_OUTCOME, odds_matrix
from odds_efficiency.clean import OUTCOMES
from odds_efficiency.margins import overround, remove_margin


def common_sample(matches: pd.DataFrame, books: list[str]) -> pd.DataFrame:
    """Matches where every bookmaker in ``books`` has a complete 1X2 line."""
    cols = [f"{b}_{o}" for b in books for o in OUTCOMES]
    return matches.dropna(subset=cols)


def winner_prob(matches: pd.DataFrame, book: str, method: str = "shin") -> np.ndarray:
    """Margin-free probability the bookmaker gave to the outcome that happened."""
    probs = remove_margin(odds_matrix(matches, book), method)
    idx = (
        matches["result"]
        .map({v: i for i, v in enumerate(RESULT_TO_OUTCOME)})
        .to_numpy()
    )
    return probs[np.arange(len(matches)), idx]


@dataclass
class PairedLossTest:
    """Diebold-Mariano-style paired test on per-match log loss (A minus B).

    A negative ``mean_diff`` means bookmaker A forecasts better than B.
    """

    book_a: str
    book_b: str
    loss_a: float
    loss_b: float
    mean_diff: float
    se: float
    t_stat: float
    p_value: float
    n: int


def paired_log_loss_test(
    matches: pd.DataFrame, book_a: str, book_b: str, method: str = "shin"
) -> PairedLossTest:
    """Compare two bookmakers' log loss on their common sample.

    Matches are treated as independent (no time overlap between forecasts),
    so the DM statistic reduces to a paired t-test on loss differences.
    """
    m = common_sample(matches, [book_a, book_b])
    la = -np.log(winner_prob(m, book_a, method))
    lb = -np.log(winner_prob(m, book_b, method))
    d = la - lb
    se = d.std(ddof=1) / np.sqrt(len(d))
    t = d.mean() / se
    return PairedLossTest(
        book_a=book_a,
        book_b=book_b,
        loss_a=la.mean(),
        loss_b=lb.mean(),
        mean_diff=d.mean(),
        se=se,
        t_stat=t,
        p_value=2 * stats.norm.sf(abs(t)),
        n=len(d),
    )


def encompassing_regression(
    matches: pd.DataFrame, book_a: str, book_b: str, method: str = "shin"
) -> pd.DataFrame:
    """Forecast-encompassing test: does B add information beyond A?

    Fits ``logit P(won) = c + a·logit(p_A) + b·logit(p_B)`` on (match, outcome)
    pairs with match-clustered SEs. If A encompasses B, then ``b ≈ 0`` and ``a ≈ 1``.
    """
    m = common_sample(matches, [book_a, book_b])
    pa = remove_margin(odds_matrix(m, book_a), method).ravel()
    pb = remove_margin(odds_matrix(m, book_b), method).ravel()
    outcome_idx = (
        m["result"].map({v: i for i, v in enumerate(RESULT_TO_OUTCOME)}).to_numpy()
    )
    won = (np.arange(3)[None, :] == outcome_idx[:, None]).astype(int).ravel()
    groups = np.repeat(np.arange(len(m)), 3)

    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    x = sm.add_constant(pd.DataFrame({book_a: logit(pa), book_b: logit(pb)}))
    res = sm.Logit(won, x).fit(disp=0, cov_type="cluster", cov_kwds={"groups": groups})
    out = pd.DataFrame({"coef": res.params, "se": res.bse, "p_value": res.pvalues})
    out.attrs["n_matches"] = len(m)
    return out


def margin_by_season(matches: pd.DataFrame, books: list[str]) -> pd.DataFrame:
    """Median bookmaker margin (overround − 1) per season, one column per book."""
    out = {}
    for b in books:
        ov = pd.Series(overround(odds_matrix(matches, b)), index=matches.index)
        out[b] = (ov - 1).groupby(matches["season"]).median()
    return pd.DataFrame(out)
