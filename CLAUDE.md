# football-odds-efficiency

Portfolio quant project: are football betting markets efficient?

Research questions:
1. Favourite-longshot bias — are implied probabilities miscalibrated by odds level?
2. Sharp (Pinnacle) vs soft (Bet365) bookmaker — who is better calibrated?
3. Can a simple strategy beat the market after the margin (walk-forward, bootstrap CIs)?
4. Bonus: COVID empty stadiums (2020/21) as a natural experiment for home advantage.

Data: football-data.co.uk CSVs — Premier League, La Liga, Bundesliga, Serie A, Ligue 1
(main format, `mmz4281/<season>/<div>.csv`) and Ekstraklasa (extra format, `new/POL.csv`,
closing odds only). Seasons 2012/13–2025/26 (Pinnacle closing odds start in 2012/13).

## Layout
- `src/odds_efficiency/` — all logic (data download, cleaning, margin removal, calibration, strategies, plots)
- `tests/` — pytest
- `report/` — Quarto report (`index.qmd`), imports functions from `src/`, contains no logic
- `data/` — raw + processed data, gitignored, recreated by the download script
- `reference/crowd_periods.csv` — hand-curated behind-closed-doors / limited-crowd periods per league,
  each with a source URL and confidence (football-data.co.uk has no attendance data)

## Commands
```bash
uv sync                                  # install dependencies
uv run python -m odds_efficiency.data    # download raw CSVs + build data/processed/matches.parquet
uv run python -m odds_efficiency.figures # regenerate README figures (report/figures/*.png)
uv run pytest                            # tests
uv run ruff check . && uv run ruff format .
quarto render report                     # build the HTML report
```

## Conventions
- Code, comments, README and report in English.
- Work on a feature branch and open a PR; don't push to main without asking.
- No Claude attribution: no `Co-Authored-By` trailers in commits, no "Generated with Claude Code" in PRs.
