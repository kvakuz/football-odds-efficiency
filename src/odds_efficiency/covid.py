"""Natural experiment: home advantage and betting odds in empty stadiums.

Each match gets a crowd status:

- ``normal``: before the first COVID suspension (8 Mar 2020) or from 2022/23 on
- ``empty``: inside a league-specific behind-closed-doors period from
  ``reference/crowd_periods.csv`` (each period has a source and a confidence)
- ``restricted``: everything else from Mar 2020 to the end of 2021/22 — partial
  crowds, local closures, capacity caps. Excluded from comparisons because
  attendance is unclear.

The market question: when stadiums emptied, home advantage fell. Did the odds
adjust immediately, or did bettors backing away teams profit for a while?
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from odds_efficiency.calibration import odds_matrix
from odds_efficiency.margins import remove_margin

PERIODS_PATH = Path(__file__).resolve().parents[2] / "reference" / "crowd_periods.csv"
COVID_START = pd.Timestamp("2020-03-08")
NORMAL_AGAIN = pd.Timestamp("2022-07-01")  # start of 2022/23


def load_periods(path: Path = PERIODS_PATH) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["start", "end"])


def label_crowd(
    matches: pd.DataFrame, periods: pd.DataFrame | None = None
) -> pd.Series:
    """Crowd status per match: 'normal', 'empty' or 'restricted'."""
    periods = load_periods() if periods is None else periods
    status = pd.Series("restricted", index=matches.index)
    status[(matches["date"] < COVID_START) | (matches["date"] >= NORMAL_AGAIN)] = (
        "normal"
    )
    for p in periods[periods["status"] == "empty"].itertuples():
        inside = (
            (matches["league"] == p.league)
            & (matches["date"] >= p.start)
            & (matches["date"] <= p.end)
        )
        status[inside] = "empty"
    return status


def add_covid_columns(
    matches: pd.DataFrame, book: str = "pin_close", method: str = "shin"
) -> pd.DataFrame:
    """Add crowd status, home-win indicator, market home probability and empty-spell week."""
    m = matches.dropna(subset=[f"{book}_{o}" for o in "hda"]).copy()
    probs = remove_margin(odds_matrix(m, book), method)
    m["p_home"], m["p_draw"], m["p_away"] = probs.T
    m["home_win"] = (m["result"] == "H").astype(int)
    m["away_win"] = (m["result"] == "A").astype(int)
    m["goal_diff"] = (m["home_goals"] - m["away_goals"]).astype(float)
    m["crowd"] = label_crowd(m)
    # Weeks since the league's *first* empty match (restart in spring 2020).
    first_empty = m[m["crowd"] == "empty"].groupby("league")["date"].min()
    m["empty_week"] = ((m["date"] - m["league"].map(first_empty)).dt.days // 7).where(
        m["crowd"] == "empty"
    )
    m["home_return"] = np.where(m["home_win"] == 1, m[f"{book}_h"] - 1, -1.0)
    m["away_return"] = np.where(m["away_win"] == 1, m[f"{book}_a"] - 1, -1.0)
    return m


def _mean_ci(x: pd.Series) -> tuple[float, float, float]:
    se = x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - 1.96 * se, x.mean() + 1.96 * se


def home_advantage_table(m: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Realised vs market-implied home win rate, goal difference, by crowd status."""
    by = ["crowd"] + (by or [])
    rows = []
    for key, g in m[m["crowd"] != "restricted"].groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        hw, hw_lo, hw_hi = _mean_ci(g["home_win"])
        ex, ex_lo, ex_hi = _mean_ci(g["home_win"] - g["p_home"])
        gd, gd_lo, gd_hi = _mean_ci(g["goal_diff"])
        rows.append(
            dict(
                zip(by, key, strict=True),
                n=len(g),
                home_win=hw,
                home_win_low=hw_lo,
                home_win_high=hw_hi,
                implied_home=g["p_home"].mean(),
                excess=ex,
                excess_low=ex_lo,
                excess_high=ex_hi,
                goal_diff=gd,
                goal_diff_low=gd_lo,
                goal_diff_high=gd_hi,
                away_roi=g["away_return"].mean(),
            )
        )
    return pd.DataFrame(rows).set_index(by)


def adjustment_speed(
    m: pd.DataFrame, cut_weeks: tuple[int, ...] = (4, 8)
) -> pd.DataFrame:
    """Did the market lag? Realised minus implied home win rate by phase of empty stadiums.

    Phases: normal (pre-COVID baseline), empty weeks [0, cut1), [cut1, cut2), [cut2, ∞).
    Weeks are counted from each league's first behind-closed-doors match.
    """
    e = m[m["crowd"] == "empty"].copy()
    edges = [0, *cut_weeks, np.inf]
    labels = [f"empty, weeks {a}–{b - 1}" for a, b in pairwise(edges[:-1])]
    labels.append(f"empty, week {cut_weeks[-1]}+")
    e["phase"] = pd.cut(e["empty_week"], edges, right=False, labels=labels)
    base = m[(m["crowd"] == "normal") & (m["date"] < COVID_START)].assign(
        phase="normal (pre-COVID)"
    )
    both = pd.concat([base, e])
    both["phase"] = pd.Categorical(
        both["phase"], ["normal (pre-COVID)", *labels], ordered=True
    )
    return home_advantage_table(both.assign(crowd="x"), by=["phase"]).droplevel("crowd")
