import numpy as np
import pytest

from odds_efficiency.margins import METHODS, overround, remove_margin

ODDS = np.array(
    [
        [1.50, 4.20, 7.00],  # strong favourite
        [2.60, 3.30, 2.90],  # balanced
        [12.0, 6.50, 1.25],  # big away favourite
        [np.nan, 3.0, 3.0],  # missing price
    ]
)


@pytest.mark.parametrize("method", METHODS)
def test_probabilities_sum_to_one(method):
    p = remove_margin(ODDS, method)
    np.testing.assert_allclose(p[:3].sum(axis=1), 1.0, atol=1e-9)
    assert (p[:3] > 0).all()
    assert np.isnan(p[3]).all()


@pytest.mark.parametrize("method", METHODS)
def test_fair_odds_are_unchanged(method):
    fair = np.array([[2.0, 4.0, 4.0], [1.25, 10.0, 10.0]])
    np.testing.assert_allclose(remove_margin(fair, method), 1 / fair, atol=1e-9)


@pytest.mark.parametrize("method", ["shin", "power"])
def test_more_margin_removed_from_longshot(method):
    """Shin and power assign the longshot a lower probability than proportional."""
    prop = remove_margin(ODDS[:1], "proportional")[0]
    other = remove_margin(ODDS[:1], method)[0]
    assert other[2] < prop[2]  # longshot (away @ 7.0)
    assert other[0] > prop[0]  # favourite (home @ 1.5)


def test_overround():
    np.testing.assert_allclose(overround(np.array([[2.0, 2.0]])), [1.0])


def test_unknown_method():
    with pytest.raises(ValueError):
        remove_margin(ODDS, "magic")
