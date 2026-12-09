import numpy as np
import pandas as pd

from odds_efficiency.clean import clean_extra, clean_main
from odds_efficiency.data import season_code, season_label


def test_season_helpers():
    assert season_code(2012) == "1213"
    assert season_code(2099) == "9900"
    assert season_label(2025) == "2025/26"


def _main_raw(**extra):
    base = {
        "Date": ["10/08/12", "11/08/2012", "12/08/2012"],
        "HomeTeam": ["A", "B", "C"],
        "AwayTeam": ["X", "Y", "Z"],
        "FTHG": [1, 0, np.nan],
        "FTAG": [0, 0, np.nan],
        "FTR": ["H", "D", np.nan],  # third match not played yet
        "PSH": [1.5, 2.5, 2.0],
        "PSD": [4.0, 3.2, 3.0],
        "PSA": [6.0, 0.9, 3.5],  # 0.9 is invalid decimal odds
    }
    base.update(extra)
    return pd.DataFrame(base)


def test_clean_main_basic():
    df = clean_main(_main_raw(), league="L", season="2012/13")
    assert len(df) == 2  # unplayed match dropped
    assert df["date"].dt.year.tolist() == [2012, 2012]  # both date formats parsed
    assert df.loc[0, "pin_h"] == 1.5
    # One invalid price invalidates the whole 1X2 line of that bookmaker.
    assert df.loc[1, ["pin_h", "pin_d", "pin_a"]].isna().all()
    # Books not present in the file are all-missing.
    assert df["b365_close_h"].isna().all()


def test_clean_main_renamed_market_columns():
    old = clean_main(
        _main_raw(BbAvH=[1.4] * 3, BbAvD=[4.0] * 3, BbAvA=[7.0] * 3), "L", "s"
    )
    new = clean_main(
        _main_raw(AvgH=[1.4] * 3, AvgD=[4.0] * 3, AvgA=[7.0] * 3), "L", "s"
    )
    assert old["avg_h"].tolist() == new["avg_h"].tolist() == [1.4, 1.4]


def test_clean_extra_season_format():
    raw = pd.DataFrame(
        {
            "Season": ["2012/2013"],
            "Date": ["17/08/2012"],
            "Home": ["Pogon"],
            "Away": ["Zaglebie"],
            "HG": [4],
            "AG": [0],
            "Res": ["H"],
            "PSCH": [3.23],
            "PSCD": [3.21],
            "PSCA": [2.47],
        }
    )
    df = clean_extra(raw, league="Ekstraklasa")
    assert df.loc[0, "season"] == "2012/13"
    assert df.loc[0, "pin_close_a"] == 2.47
    assert df["pin_h"].isna().all()  # extra format has closing odds only
