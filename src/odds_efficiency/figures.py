"""Regenerate every figure used in the README (``report/figures/*.png``).

uv run python -m odds_efficiency.figures
"""

from __future__ import annotations

from odds_efficiency import plots
from odds_efficiency.calibration import calibration_table, to_long
from odds_efficiency.compare import margin_by_season
from odds_efficiency.covid import add_covid_columns, adjustment_speed
from odds_efficiency.data import load_matches
from odds_efficiency.strategies import VALUE_GRID, build_bets, value_bets, walk_forward


def main() -> None:
    matches = load_matches()
    top5 = matches[matches["league"] != "Ekstraklasa"]

    tables = {
        "Proportional": calibration_table(
            to_long(matches, "pin_close", "proportional")
        ),
        "Shin": calibration_table(to_long(matches, "pin_close", "shin")),
    }
    saved = [
        plots.save(plots.excess_win_rate(tables), "excess_win_rate"),
        plots.save(plots.roi_by_odds(tables["Proportional"]), "roi_by_odds"),
        plots.save(
            plots.margin_over_time(
                margin_by_season(top5, ["pin", "b365"]),
                {"b365": "Bet365", "pin": "Pinnacle"},
            ),
            "margin_over_time",
        ),
    ]

    wf = walk_forward(build_bets(top5, "max"), value_bets, VALUE_GRID)
    subtitle = (
        f"Value bets at the best market price, walk-forward out-of-sample, "
        f"{len(wf):,} bets ({wf['season'].min()}–{wf['season'].max()})."
    )
    saved.append(plots.save(plots.profit_vs_clv(wf, subtitle), "profit_vs_clv"))

    covid = add_covid_columns(matches)
    saved.append(
        plots.save(
            plots.home_win_by_phase(adjustment_speed(covid)), "home_win_by_phase"
        )
    )

    for path in saved:
        print(f"saved {path.name}")


if __name__ == "__main__":
    main()
