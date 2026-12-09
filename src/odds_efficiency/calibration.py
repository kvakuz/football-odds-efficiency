"""Are bookmaker probabilities calibrated? Binned reliability, regression tests, scores.

The unit of analysis is a *(match, outcome)* pair: every match contributes three
"bets" (home, draw, away), exactly one of which wins. Outcomes from the same
match are not independent, so regression standard errors are clustered by match.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from odds_efficiency.clean import OUTCOMES
from odds_efficiency.margins import remove_margin

RESULT_TO_OUTCOME = {"H": "h", "D": "d", "A": "a"}


def odds_matrix(matches: pd.DataFrame, book: str) -> np.ndarray:
    """``(n, 3)`` array of home/draw/away odds for ``book`` (e.g. 'pin_close')."""
    return matches[[f"{book}_{o}" for o in OUTCOMES]].to_numpy(dtype=float)


def to_long(matches: pd.DataFrame, book: str, method: str = "shin") -> pd.DataFrame:
    """One row per (match, outcome) with odds, margin-free probability and result.

    Matches without a complete 1X2 line for ``book`` are dropped.
    """
    odds = odds_matrix(matches, book)
    probs = remove_margin(odds, method)
    keep = np.isfinite(odds).all(axis=1)
    m = matches.loc[keep, ["league", "season", "date", "result"]].reset_index(
        names="match_id"
    )
    odds, probs = odds[keep], probs[keep]

    frames = []
    for j, o in enumerate(OUTCOMES):
        frames.append(
            m.assign(
                outcome=o,
                odds=odds[:, j],
                p=probs[:, j],
                won=(m["result"].map(RESULT_TO_OUTCOME) == o).astype(int),
            )
        )
    long = pd.concat(frames, ignore_index=True).drop(columns="result")
    long["profit"] = np.where(long["won"] == 1, long["odds"] - 1, -1.0)  # 1-unit stake
    return long


def wilson_interval(wins: np.ndarray, n: np.ndarray, conf: float = 0.95) -> tuple:
    """Wilson score interval for a binomial proportion (better than ±1.96·SE near 0/1)."""
    z = stats.norm.ppf(0.5 + conf / 2)
    phat = wins / n
    centre = (phat + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


DEFAULT_ODDS_BINS = (
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
    5.0,
    6.5,
    8.0,
    11.0,
    16.0,
    1e9,
)


def calibration_table(
    long: pd.DataFrame, bins: tuple = DEFAULT_ODDS_BINS, min_n: int = 100
) -> pd.DataFrame:
    """Implied vs realised win rate and flat-stake return, by odds bucket.

    Bucketing by *odds* (not probability) makes the table read like a bettor's view:
    "what happened to everyone who backed prices between 5.0 and 6.5?"
    """
    df = long.assign(bucket=pd.cut(long["odds"], bins=list(bins), right=False))
    g = df.groupby("bucket", observed=True)
    table = pd.DataFrame(
        {
            "n": g.size(),
            "mean_odds": g["odds"].mean(),
            "implied_p": g["p"].mean(),
            "win_rate": g["won"].mean(),
            "roi": g["profit"].mean(),
            "roi_se": g["profit"].std() / np.sqrt(g.size()),
        }
    )
    table["ci_low"], table["ci_high"] = wilson_interval(
        table["win_rate"].to_numpy() * table["n"].to_numpy(), table["n"].to_numpy()
    )
    table["excess"] = table["win_rate"] - table["implied_p"]
    return table[table["n"] >= min_n]


@dataclass
class CalibrationFit:
    """Result of regressing outcomes on log-odds of the implied probability.

    ``logit P(won) = alpha + beta * logit(p)``. A perfectly calibrated market has
    alpha = 0, beta = 1. beta > 1 means true probabilities are *more extreme* than
    the odds say: favourites win more and longshots less than implied — the
    favourite-longshot bias.
    """

    alpha: float
    beta: float
    alpha_se: float
    beta_se: float
    wald_stat: float  # joint H0: alpha = 0, beta = 1
    wald_pvalue: float
    n_obs: int

    @property
    def beta_ci(self) -> tuple[float, float]:
        return self.beta - 1.96 * self.beta_se, self.beta + 1.96 * self.beta_se


def calibration_regression(long: pd.DataFrame) -> CalibrationFit:
    """Logistic calibration regression with match-clustered standard errors."""
    p = long["p"].clip(1e-6, 1 - 1e-6)
    x = sm.add_constant(np.log(p / (1 - p)).rename("logit_p"))
    res = sm.Logit(long["won"], x).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": long["match_id"]}
    )
    wald = res.wald_test("const = 0, logit_p = 1", scalar=True)
    return CalibrationFit(
        alpha=res.params["const"],
        beta=res.params["logit_p"],
        alpha_se=res.bse["const"],
        beta_se=res.bse["logit_p"],
        wald_stat=float(wald.statistic),
        wald_pvalue=float(wald.pvalue),
        n_obs=int(res.nobs),
    )


def forecast_scores(long: pd.DataFrame) -> pd.Series:
    """Multi-class Brier score and log loss per match, averaged (lower = better)."""
    brier = ((long["p"] - long["won"]) ** 2).groupby(long["match_id"]).sum().mean()
    logloss = -np.log(long.loc[long["won"] == 1, "p"].clip(1e-12)).mean()
    return pd.Series(
        {"brier": brier, "log_loss": logloss, "matches": long["match_id"].nunique()}
    )
