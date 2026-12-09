import numpy as np
import pandas as pd

from odds_efficiency.calibration import (
    calibration_regression,
    calibration_table,
    forecast_scores,
    to_long,
    wilson_interval,
)


def _synthetic_matches(n: int, seed: int = 0, bias: float = 1.0) -> pd.DataFrame:
    """Matches whose results are drawn from the (fair) odds themselves.

    With ``bias != 1`` true probabilities are ``softmax(bias * log p_odds)``, i.e.
    more extreme than the odds (bias > 1) — a planted favourite-longshot bias.
    """
    rng = np.random.default_rng(seed)
    p = rng.dirichlet([3, 2, 2.5], size=n)
    true = p**bias / (p**bias).sum(axis=1, keepdims=True)
    result = np.array(["H", "D", "A"])[[rng.choice(3, p=row) for row in true]]
    odds = 1 / p  # fair odds, no margin
    return pd.DataFrame(
        {
            "league": "L",
            "season": "s",
            "date": pd.Timestamp("2020-01-01"),
            "result": result,
            "pin_close_h": odds[:, 0],
            "pin_close_d": odds[:, 1],
            "pin_close_a": odds[:, 2],
        }
    )


def test_to_long_shape_and_one_winner_per_match():
    m = _synthetic_matches(50)
    long = to_long(m, "pin_close")
    assert len(long) == 150
    assert (long.groupby("match_id")["won"].sum() == 1).all()
    np.testing.assert_allclose(long.groupby("match_id")["p"].sum(), 1.0)


def test_calibrated_market_passes_regression_test():
    fit = calibration_regression(to_long(_synthetic_matches(6000, seed=1), "pin_close"))
    assert fit.beta_ci[0] < 1 < fit.beta_ci[1]
    assert fit.wald_pvalue > 0.01


def test_planted_bias_is_detected():
    m = _synthetic_matches(6000, seed=2, bias=1.3)
    fit = calibration_regression(to_long(m, "pin_close"))
    assert fit.beta_ci[0] > 1
    assert fit.wald_pvalue < 0.01


def test_wilson_interval_contains_estimate():
    lo, hi = wilson_interval(np.array([30.0]), np.array([100.0]))
    assert lo[0] < 0.3 < hi[0]
    assert 0 < lo[0] and hi[0] < 1


def test_table_and_scores_run():
    long = to_long(_synthetic_matches(2000), "pin_close")
    table = calibration_table(long, min_n=1)
    assert table["n"].sum() == len(long)
    scores = forecast_scores(long)
    assert 0 < scores["brier"] < 2 and scores["log_loss"] > 0
