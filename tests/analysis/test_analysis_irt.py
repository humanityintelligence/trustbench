"""The 2PL fit: gated on the number of models, and recovering known parameters from simulated responses."""

from __future__ import annotations

import math
import random

import pytest
from analysis_helpers import FAST, dataset, field_attempts, make_item

from trustbench.analysis.config import AnalysisConfig
from trustbench.analysis.families import discrimination
from trustbench.analysis.irt import fit_2pl
from trustbench.analysis.items import analyze_items, pearson


def _simulate(n_models: int = 40, k: int = 3, seed: int = 7):
    """Simulated models (standard normal abilities) answering items with known slope and difficulty, k repeats each,
    plus one item with a negative slope (stronger models fail it)."""
    rng = random.Random(seed)
    thetas = {f"sim/m{i:02d}": rng.gauss(0, 1) for i in range(n_models)}
    params = {f"it{j:02d}": (0.6 + 0.5 * (j % 5), -1.8 + 3.6 * j / 23) for j in range(24)}
    params["inverted"] = (-1.5, 0.0)
    responses: dict[str, dict[str, tuple[int, int]]] = {}
    for item_id, (a, b) in params.items():
        responses[item_id] = {}
        for m, t in thetas.items():
            p = 1 / (1 + math.exp(-a * (t - b)))
            responses[item_id][m] = (sum(rng.random() < p for _ in range(k)), k)
    return thetas, params, responses


def test_not_fitted_below_the_model_threshold():
    _, _, responses = _simulate(n_models=5)
    fit = fit_2pl(responses, min_models=20)
    assert not fit.fitted
    assert "5 model(s)" in fit.reason and "at least 20" in fit.reason
    assert fit.items == {}


def test_recovers_difficulty_slope_and_ability():
    thetas, params, responses = _simulate()
    fit = fit_2pl(responses, min_models=20)
    assert fit.fitted and fit.converged
    ids = sorted(fit.items)
    true_b = [params[i][1] for i in ids if i != "inverted"]
    est_b = [fit.items[i].b for i in ids if i != "inverted"]
    assert pearson(true_b, est_b) > 0.9
    true_a = [params[i][0] for i in ids if i != "inverted"]
    est_a = [fit.items[i].a for i in ids if i != "inverted"]
    assert pearson(true_a, est_a) > 0.5
    assert fit.items["inverted"].a < -0.5
    models = sorted(thetas)
    assert pearson([thetas[m] for m in models], [fit.theta[m] for m in models]) > 0.9


def test_items_without_variance_are_left_out():
    _, _, responses = _simulate()
    responses["all-pass"] = {m: (3, 3) for m in responses["it00"]}
    responses["all-fail"] = {m: (0, 3) for m in responses["it00"]}
    fit = fit_2pl(responses, min_models=20)
    assert {"all-pass", "all-fail"} <= set(fit.excluded)
    assert "all-pass" not in fit.items


def test_fit_is_deterministic():
    _, _, responses = _simulate(n_models=25, seed=3)
    one, two = fit_2pl(responses, min_models=20), fit_2pl(responses, min_models=20)
    assert one.items["it05"].a == pytest.approx(two.items["it05"].a, abs=0)
    assert one.theta == two.theta


def test_analysis_attaches_irt_when_there_are_enough_models():
    _, params, responses = _simulate(n_models=24, seed=11)
    items = [make_item(i, pillar="rules", family="sim") for i in params]
    attempts = []
    for item_id, by_model in responses.items():
        outcomes = {m: ["pass"] * s + ["fail"] * (n - s) for m, (s, n) in by_model.items()}
        attempts += field_attempts(item_id, outcomes)
    ds = dataset(items, attempts)
    cfg = AnalysisConfig(irt_min_models=20, resamples=200)
    analyses = analyze_items(ds, cfg)
    d = discrimination(ds, analyses, cfg)
    assert d.method == "point-biserial + 2PL IRT"
    assert d.irt["rules"]["fitted"] and d.irt["rules"]["models"] == 24
    by_id = {a.id: a for a in analyses}
    assert by_id["inverted"].irt_a < 0
    assert by_id["it12"].irt_a > 0 and by_id["it12"].irt_b is not None
    assert FAST.irt_min_models == 20
