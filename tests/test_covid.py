import pandas as pd

from odds_efficiency.covid import (
    add_covid_columns,
    adjustment_speed,
    home_advantage_table,
    label_crowd,
    load_periods,
)

PERIODS = pd.DataFrame(
    {
        "league": ["A", "A"],
        "start": pd.to_datetime(["2020-06-01", "2020-09-01"]),
        "end": pd.to_datetime(["2020-06-30", "2020-09-30"]),
        "status": ["empty", "limited"],
    }
)


def _matches(dates, league="A"):
    n = len(dates)
    return pd.DataFrame(
        {
            "league": league,
            "season": "s",
            "date": pd.to_datetime(dates),
            "home": "H",
            "away": "A",
            "home_goals": [1] * n,
            "away_goals": [0] * n,
            "result": ["H", "D", "A"] * (n // 3) + ["H"] * (n % 3),
            "pin_close_h": 2.0,
            "pin_close_d": 3.5,
            "pin_close_a": 4.0,
        }
    )


def test_label_crowd():
    m = _matches(["2019-01-01", "2020-06-15", "2020-09-15", "2021-03-01", "2023-01-01"])
    status = label_crowd(m, PERIODS).tolist()
    # limited periods and unlisted COVID-era dates are both "restricted"
    assert status == ["normal", "empty", "restricted", "restricted", "normal"]


def test_empty_period_is_league_specific():
    m = _matches(["2020-06-15"], league="B")
    assert label_crowd(m, PERIODS).tolist() == ["restricted"]


def test_reference_file_is_valid():
    p = load_periods()
    assert set(p["status"]) <= {"empty", "limited"}
    assert (p["end"] >= p["start"]).all()
    assert set(p["confidence"]) <= {"high", "medium", "low"}
    # periods of one league must not overlap
    for _, g in p.sort_values("start").groupby("league"):
        assert (g["start"].iloc[1:].to_numpy() > g["end"].iloc[:-1].to_numpy()).all()


def test_tables_run_on_real_periods():
    dates = list(pd.date_range("2019-01-01", periods=30, freq="W")) + list(
        pd.date_range("2020-11-02", periods=25, freq="W")
    )
    m = add_covid_columns(_matches(dates, league="Bundesliga"))
    assert set(m["crowd"]) == {"normal", "empty"}
    assert m.loc[m["crowd"] == "empty", "empty_week"].min() == 0
    table = home_advantage_table(m)
    assert table.loc["normal", "n"] == 30
    assert len(adjustment_speed(m)) >= 2
