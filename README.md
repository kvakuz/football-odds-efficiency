# Are Football Betting Markets Efficient?

An empirical study of **29,323 matches** from six European leagues (Premier League, La Liga,
Bundesliga, Serie A, Ligue 1, Ekstraklasa; 2012/13–2025/26). It tests whether bookmaker odds are
well-calibrated probability forecasts, and whether any mispricing survives the bookmaker's margin.

**📊 [Read the full report →](https://kvakuz.github.io/football-odds-efficiency/)**

## Key findings

**1. The favourite-longshot bias is mostly a margin artefact.**
With naive (proportional) margin removal, Pinnacle's closing odds look biased: the calibration slope is
β = 1.048, p < 0.001. With Shin's or the power method the bias is no longer significant (p = 0.10 / 0.57).
The bookmaker loads more margin onto longshots, so the bias is real for bettors, who lose about 1.6% per
bet on heavy favourites and about 24% on 16+ longshots. But it is not mispricing.

<img src="report/figures/excess_win_rate.png" width="720" alt="Actual minus implied win rate by odds, proportional vs Shin">

**2. The soft bookmaker isn't a worse forecaster, just a more expensive one.**
On a common sample of 24k matches, Pinnacle beats Bet365 in log loss by only 0.06%. A forecast-encompassing
regression shows that Bet365 adds no information beyond Pinnacle (p = 0.62). The real difference is the
margin: about 5.4% vs 2.4%.

**3. No simple strategy reliably beats the market.**
Walk-forward validation (parameters chosen only on past seasons) gives these results:

| Strategy | Bets | ROI (95% CI) | Mean CLV |
|---|---|---|---|
| Favourites @ Bet365 | 24,357 | −3.3% (−4.5, −2.1) | −4.0% |
| Odds range @ best price, *in-sample best of 21* | 3,157 | **+2.3% (+0.1, +4.5)** | +0.4% |
| ↳ same strategy, walk-forward | 4,088 | +1.6% (−3.3, +6.5) | −0.4% |
| Value bets @ best price, walk-forward | 2,705 | −4.9% (−13.4, +3.8) | **+4.9%** |

The "significant" in-sample rule is a selection effect. Value bets beat the closing line in every season,
yet realised profit is far too noisy to confirm an edge (about 23k bets would be needed to detect a 3% edge).

<img src="report/figures/profit_vs_clv.png" width="720" alt="Cumulative realised profit vs CLV-expected profit">

**4. Bonus: empty stadiums cut home advantage, and the odds mostly kept up.**
Without fans, the home win rate fell from 45.0% to 40.0% and home goal difference more than halved.
Bookmakers priced most of the drop in immediately. A residual under-adjustment of −1.7 pp is only borderline
significant. Behind-closed-doors periods were compiled by hand, with sources, in
[`reference/crowd_periods.csv`](reference/crowd_periods.csv).

<img src="report/figures/home_win_by_phase.png" width="720" alt="Actual vs implied home win rate with and without crowds">

## Methods at a glance

- **Margin removal:** proportional, Shin (1993) and power methods, solved by vectorised bisection
- **Calibration:** binned reliability with Wilson intervals; logistic calibration regression with
  match-clustered standard errors and a joint Wald test (α = 0, β = 1)
- **Forecast comparison:** Diebold–Mariano-style paired log-loss tests; forecast-encompassing regression
- **Backtests:** walk-forward parameter selection, match-day block bootstrap, closing line value (CLV)
- **Natural experiment:** crowd status from sourced periods; uncertain dates excluded rather than guessed

## Project structure

```
src/odds_efficiency/
├── data.py          # download & cache football-data.co.uk CSVs
├── clean.py         # unify two CSV formats and renamed columns
├── margins.py       # proportional / Shin / power margin removal
├── calibration.py   # calibration tables, regression, scores
├── compare.py       # sharp vs soft: paired tests, encompassing
├── strategies.py    # bets, strategies, walk-forward, bootstrap
├── covid.py         # crowd status, home advantage, adjustment speed
├── plots.py         # figures
└── figures.py       # regenerate README figures
reference/crowd_periods.csv   # sourced behind-closed-doors periods
report/index.qmd              # Quarto report (calls src/, no logic)
tests/                        # pytest, incl. synthetic markets with planted effects
```

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and, for the report, [Quarto](https://quarto.org/).

```bash
uv sync
uv run python -m odds_efficiency.data      # download & clean data (≈ 1 min)
uv run python -m odds_efficiency.figures   # regenerate README figures
uv run pytest                              # 33 tests
uv run quarto render report                # build the HTML report
```

## Limitations

The odds are snapshots, so intraday moves and bet limits are not observed. The "best market price" is the
maximum across bookmakers, contains some erroneous quotes, and is not attainable at scale. Betting returns
are very noisy. Several methods and strategies were tested, which raises multiple-testing risk. Some
crowd-period boundaries are approximate. Details are in the [report](https://kvakuz.github.io/football-odds-efficiency/#limitations).

## Data

Match results and odds: [football-data.co.uk](https://www.football-data.co.uk/). The data is downloaded by
the script and not redistributed in this repository.
