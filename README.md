# Are Football Betting Markets Efficient?

> 🚧 Work in progress.

An empirical study of ~29,000 matches from six European football leagues (2012/13–2025/26),
testing whether bookmaker odds are well-calibrated probability forecasts — and whether
any mispricing survives the bookmaker's margin.

## Research questions

1. **Favourite-longshot bias:** do longshots win less often than their odds imply?
2. **Sharp vs soft:** is Pinnacle better calibrated than Bet365?
3. **Exploitability:** can a simple strategy beat the market out-of-sample, after the margin?
4. **Bonus — natural experiment:** did home advantage vanish when stadiums were empty (2020/21),
   and did the odds adjust?

## Data

[football-data.co.uk](https://www.football-data.co.uk/) — Premier League, La Liga, Bundesliga,
Serie A, Ligue 1 and Ekstraklasa.

## Reproduce

```bash
uv sync
uv run python -m odds_efficiency.data   # download & clean data
uv run pytest
```
