"""Map the two football-data.co.uk CSV formats onto one schema.

Output schema (one row per match):

- ``league``, ``season`` ('2012/13'), ``date``, ``home``, ``away``
- ``home_goals``, ``away_goals``, ``result`` ('H' / 'D' / 'A')
- decimal odds ``<book>_<h|d|a>`` for each book in :data:`BOOKS`
  (missing where a bookmaker / season does not provide them)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

OUTCOMES = ("h", "d", "a")

# Our name -> column prefixes in the main format, in order of preference.
# The market max/average columns were renamed in 2019/20 (BbMx/BbAv -> Max/Avg).
MAIN_ODDS = {
    "pin": [
        "PS"
    ],  # Pinnacle, collected ~ when the file is published (before the match)
    "pin_close": ["PSC"],  # Pinnacle closing odds
    "b365": ["B365"],
    "b365_close": ["B365C"],  # from 2019/20
    "avg": ["Avg", "BbAv"],  # market average
    "max": ["Max", "BbMx"],  # best available price in the market
    "avg_close": ["AvgC"],  # from 2019/20
    "max_close": ["MaxC"],  # from 2019/20
}
# The "extra" format (e.g. Ekstraklasa) only has closing odds.
EXTRA_ODDS = {
    "pin_close": ["PSC"],
    "b365_close": ["B365C"],
    "avg_close": ["AvgC"],
    "max_close": ["MaxC"],
}
BOOKS = list(MAIN_ODDS)

ODDS_COLUMNS = [f"{book}_{o}" for book in BOOKS for o in OUTCOMES]
COLUMNS = [
    "league",
    "season",
    "date",
    "home",
    "away",
    "home_goals",
    "away_goals",
    "result",
    *ODDS_COLUMNS,
]


def _pick_odds(raw: pd.DataFrame, prefixes: list[str], outcome: str) -> pd.Series:
    """Return the first available odds column for ``outcome`` among ``prefixes``."""
    for prefix in prefixes:
        col = f"{prefix}{outcome.upper()}"
        if col in raw.columns:
            return pd.to_numeric(raw[col], errors="coerce")
    return pd.Series(np.nan, index=raw.index)


def _finish(
    df: pd.DataFrame, raw: pd.DataFrame, odds_map: dict[str, list[str]]
) -> pd.DataFrame:
    """Add odds columns, drop unplayed/garbage rows and enforce the schema."""
    for book in BOOKS:
        for o in OUTCOMES:
            prefixes = odds_map.get(book)
            df[f"{book}_{o}"] = _pick_odds(raw, prefixes, o) if prefixes else np.nan

    # Decimal odds must be > 1; anything else is a data error.
    odds = df[ODDS_COLUMNS]
    df[ODDS_COLUMNS] = odds.where(odds > 1.0)
    # A bookmaker's 1X2 line is only usable if all three prices are present.
    for book in BOOKS:
        cols = [f"{book}_{o}" for o in OUTCOMES]
        incomplete = df[cols].isna().any(axis=1)
        df.loc[incomplete, cols] = np.nan

    df = df[df["result"].isin(["H", "D", "A"])]
    df = df.dropna(subset=["date", "home", "away"])
    df["home_goals"] = df["home_goals"].astype("Int64")
    df["away_goals"] = df["away_goals"].astype("Int64")
    return df[COLUMNS].reset_index(drop=True)


def _parse_dates(s: pd.Series) -> pd.Series:
    # Older files use dd/mm/yy, newer dd/mm/yyyy.
    return pd.to_datetime(s, dayfirst=True, format="mixed", errors="coerce")


def clean_main(raw: pd.DataFrame, league: str, season: str) -> pd.DataFrame:
    """Clean one league-season file in the main format (``mmz4281/<season>/<div>.csv``)."""
    df = pd.DataFrame(
        {
            "league": league,
            "season": season,
            "date": _parse_dates(raw["Date"]),
            "home": raw["HomeTeam"],
            "away": raw["AwayTeam"],
            "home_goals": pd.to_numeric(raw["FTHG"], errors="coerce"),
            "away_goals": pd.to_numeric(raw["FTAG"], errors="coerce"),
            "result": raw["FTR"],
        }
    )
    return _finish(df, raw, MAIN_ODDS)


def clean_extra(raw: pd.DataFrame, league: str) -> pd.DataFrame:
    """Clean a multi-season file in the extra format (``new/<country>.csv``)."""
    # '2012/2013' -> '2012/13'
    season = (
        raw["Season"]
        .astype(str)
        .str.replace(r"^(\d{4})/\d{2}(\d{2})$", r"\1/\2", regex=True)
    )
    df = pd.DataFrame(
        {
            "league": league,
            "season": season,
            "date": _parse_dates(raw["Date"]),
            "home": raw["Home"],
            "away": raw["Away"],
            "home_goals": pd.to_numeric(raw["HG"], errors="coerce"),
            "away_goals": pd.to_numeric(raw["AG"], errors="coerce"),
            "result": raw["Res"],
        }
    )
    return _finish(df, raw, EXTRA_ODDS)
