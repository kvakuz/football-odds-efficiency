"""Download raw CSVs from football-data.co.uk and build one tidy match table.

Run as a script to (re)build ``data/processed/matches.parquet``::

    uv run python -m odds_efficiency.data
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

from odds_efficiency.clean import clean_extra, clean_main

BASE_URL = "https://www.football-data.co.uk"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_PATH = DATA_DIR / "processed" / "matches.parquet"

# Division code on football-data.co.uk -> league name.
MAIN_LEAGUES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "F1": "Ligue 1",
}
# Leagues from the "extra" format (one file for all seasons, closing odds only).
EXTRA_LEAGUES = {"POL": "Ekstraklasa"}

# Pinnacle closing odds are available from 2012/13; 2025/26 is the last complete season.
FIRST_SEASON = 2012
LAST_SEASON = 2025


def season_code(start_year: int) -> str:
    """2012 -> '1213' (the folder name used on football-data.co.uk)."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year: int) -> str:
    """2012 -> '2012/13'."""
    return f"{start_year}/{(start_year + 1) % 100:02d}"


def _download(url: str, path: Path, force: bool = False) -> Path:
    """Download ``url`` to ``path`` unless it is already cached."""
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(
        url, timeout=30, headers={"User-Agent": "odds-efficiency research script"}
    )
    resp.raise_for_status()
    path.write_bytes(resp.content)
    time.sleep(0.5)  # be polite to a free, volunteer-run site
    return path


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a football-data CSV; older files are not valid UTF-8."""
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding, on_bad_lines="skip")
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path}")


def download_all(force: bool = False) -> list[Path]:
    """Download every raw file needed for the study into ``data/raw``."""
    paths = []
    for start in range(FIRST_SEASON, LAST_SEASON + 1):
        code = season_code(start)
        for div in MAIN_LEAGUES:
            url = f"{BASE_URL}/mmz4281/{code}/{div}.csv"
            paths.append(_download(url, RAW_DIR / f"{div}_{code}.csv", force))
    for div in EXTRA_LEAGUES:
        paths.append(
            _download(f"{BASE_URL}/new/{div}.csv", RAW_DIR / f"{div}.csv", force)
        )
    return paths


def build_matches() -> pd.DataFrame:
    """Combine all raw files into one tidy table (one row per match)."""
    frames = []
    for start in range(FIRST_SEASON, LAST_SEASON + 1):
        for div, league in MAIN_LEAGUES.items():
            raw = _read_csv(RAW_DIR / f"{div}_{season_code(start)}.csv")
            frames.append(clean_main(raw, league=league, season=season_label(start)))
    for div, league in EXTRA_LEAGUES.items():
        df = clean_extra(_read_csv(RAW_DIR / f"{div}.csv"), league=league)
        seasons = {season_label(s) for s in range(FIRST_SEASON, LAST_SEASON + 1)}
        frames.append(df[df["season"].isin(seasons)])

    matches = pd.concat(frames, ignore_index=True)
    return matches.sort_values(["date", "league", "home"]).reset_index(drop=True)


def load_matches() -> pd.DataFrame:
    """Load the processed match table (build it first with ``python -m odds_efficiency.data``)."""
    return pd.read_parquet(PROCESSED_PATH)


def main() -> None:
    download_all()
    matches = build_matches()
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(PROCESSED_PATH, index=False)

    print(
        f"Saved {len(matches):,} matches to {PROCESSED_PATH.relative_to(DATA_DIR.parent)}\n"
    )
    summary = matches.groupby("league").agg(
        matches=("result", "size"),
        seasons=("season", "nunique"),
        pinnacle_close=("pin_close_h", lambda s: s.notna().mean()),
        bet365_open=("b365_h", lambda s: s.notna().mean()),
        bet365_close=("b365_close_h", lambda s: s.notna().mean()),
    )
    print("Share of matches with odds available:")
    print(summary.to_string(float_format="{:.0%}".format))


if __name__ == "__main__":
    main()
