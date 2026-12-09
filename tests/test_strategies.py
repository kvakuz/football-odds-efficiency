import numpy as np
import pandas as pd

from odds_efficiency.strategies import (
    back_favourites,
    bootstrap_roi,
    build_bets,
    evaluate,
    odds_range,
    value_bets,
    walk_forward,
)


def _matches(n_per_season: int = 400, seasons: int = 5, seed: int = 0) -> pd.DataFrame:
    """Fair 'pin' lines with 2% margin; 'max' sometimes offers a better price."""
    rng = np.random.default_rng(seed)
    n = n_per_season * seasons
    p = rng.dirichlet([3, 2, 2.5], size=n)
    result = np.array(["H", "D", "A"])[[rng.choice(3, p=row) for row in p]]
    df = pd.DataFrame(
        {
            "league": "L",
            "season": np.repeat(
                [f"20{10 + i}/{11 + i}" for i in range(seasons)], n_per_season
            ),
            "date": pd.Timestamp("2010-08-01")
            + pd.to_timedelta(np.arange(n) // 5, unit="D"),
            "result": result,
        }
    )
    boost = np.where(
        rng.random(p.shape) < 0.1, 1.025, 0.99
    )  # 10% of prices are generous
    for book, factor in (("pin", 1.02), ("pin_close", 1.02), ("max", 1.0 / boost)):
        for j, o in enumerate("hda"):
            f = factor[:, j] if isinstance(factor, np.ndarray) else factor
            df[f"{book}_{o}"] = 1 / (p[:, j] * f)
    return df


def test_build_bets_columns_and_favourite():
    bets = build_bets(_matches(50, 1), "max")
    assert len(bets) == 150
    assert (bets.groupby("match_id")["is_favourite"].sum() == 1).all()
    assert (bets.groupby("match_id")["won"].sum() == 1).all()
    np.testing.assert_allclose(bets.groupby("match_id")["p_fair"].sum(), 1.0)


def test_value_bets_find_planted_edge():
    bets = build_bets(_matches(), "max")
    res = evaluate(bets[value_bets(bets, 0.02)])
    assert res.mean_clv > 0.02  # generous prices beat the (fair) closing line
    assert res.clv_low > 0


def test_strategy_masks():
    bets = build_bets(_matches(50, 1), "max")
    assert back_favourites(bets).sum() == 50
    mask = odds_range(bets, (2.0, 3.0))
    assert ((bets.loc[mask, "odds"] >= 2.0) & (bets.loc[mask, "odds"] < 3.0)).all()


def test_walk_forward_only_bets_on_test_seasons():
    bets = build_bets(_matches(), "max")
    wf = walk_forward(
        bets, value_bets, [0.0, 0.05], min_train_seasons=3, min_train_bets=10
    )
    seasons = sorted(bets["season"].unique())
    assert set(wf["season"]) <= set(seasons[3:])
    assert wf["param"].isin([0.0, 0.05]).all()


def test_bootstrap_ci_brackets_mean():
    bets = build_bets(_matches(), "max")
    lo, hi = bootstrap_roi(bets)
    assert lo < bets["profit"].mean() < hi
