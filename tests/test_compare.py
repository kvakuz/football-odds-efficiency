import numpy as np
import pandas as pd

from odds_efficiency.compare import (
    common_sample,
    encompassing_regression,
    margin_by_season,
    paired_log_loss_test,
    winner_prob,
)


def _matches(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    """Book 'good' quotes the true probabilities; book 'noisy' adds noise to them."""
    rng = np.random.default_rng(seed)
    p = rng.dirichlet([3, 2, 2.5], size=n)
    result = np.array(["H", "D", "A"])[[rng.choice(3, p=row) for row in p]]
    noisy = p * np.exp(rng.normal(0, 0.25, size=p.shape))
    noisy /= noisy.sum(axis=1, keepdims=True)
    df = pd.DataFrame({"season": "s", "result": result})
    for book, probs, margin in (("good", p, 1.02), ("noisy", noisy, 1.05)):
        for j, o in enumerate("hda"):
            df[f"{book}_{o}"] = 1 / (probs[:, j] * margin)
    return df


def test_common_sample_drops_incomplete_lines():
    m = _matches(10)
    m.loc[0, "noisy_h"] = np.nan
    assert len(common_sample(m, ["good"])) == 10
    assert len(common_sample(m, ["good", "noisy"])) == 9


def test_winner_prob_picks_realised_outcome():
    m = _matches(5)
    p = winner_prob(m, "good", "proportional")
    assert p.shape == (5,) and ((p > 0) & (p < 1)).all()


def test_better_forecaster_wins_paired_test():
    t = paired_log_loss_test(_matches(), "good", "noisy")
    assert t.mean_diff < 0 and t.p_value < 0.05


def test_true_probabilities_encompass_noisy_ones():
    r = encompassing_regression(_matches(6000, seed=1), "good", "noisy")
    assert r.loc["good", "coef"] > 0.7
    assert r.loc["noisy", "p_value"] > 0.01 or abs(r.loc["noisy", "coef"]) < 0.2


def test_margin_by_season():
    out = margin_by_season(_matches(50), ["good", "noisy"])
    np.testing.assert_allclose(out.loc["s"], [0.02, 0.05], atol=1e-9)
