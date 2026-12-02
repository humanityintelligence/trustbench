"""A two-parameter logistic (2PL) item response model, fitted when there are enough models to support it.

The model: model m passes one repeat of item i with probability

    P(pass) = 1 / (1 + exp(-(a_i * theta_m + c_i)))

where theta_m is the model's ability on the pillar (a standard normal across models), a_i the item's discrimination
(how sharply its pass rate rises with ability; negative when stronger models fail it more) and b_i = -c_i / a_i its
difficulty (the ability at which a model passes half the time). Each model contributes its k repeats of an item as
binomial trials: repeats share the model's ability, so they are not extra respondents.

Fitting is marginal maximum likelihood by EM over a fixed quadrature (Bock and Aitkin), the standard method of IRT
software, with weak normal priors on a (mean 1, sd 1) and c (mean 0, sd 2) so that items with near-perfect
separation keep finite estimates (Bayes modal estimation, as in Mislevy's BILOG). Theta is reported as the expected
a posteriori value. Items every model passed on every repeat, or failed on every repeat, carry no information about
discrimination and are left out (they are flagged by the item analysis instead).

Why it is gated on the number of models: an item's discrimination is a slope across models. With N models it is
estimated from N binomial outcomes; with five, most informative items are perfectly separated (the stronger models
pass, the weaker fail), the likelihood has no maximum, and the estimate is whatever the prior says. Below the
threshold (default 20 models) the analysis reports the point-biserial correlation only. Existing Python IRT
packages were considered: girth (MIT, needs SciPy) fits a binary item-by-respondent matrix, which cannot express k
repeats of one respondent, and py-irt (MIT per its package metadata) needs PyTorch and Pyro. The fit here is short,
dependency-free, and tested by parameter recovery on simulated data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

DEFAULT_MIN_MODELS = 20
DEFAULT_NODES = 21
PRIOR_A = (1.0, 1.0)  # mean, sd of the discrimination prior
PRIOR_C = (0.0, 2.0)  # mean, sd of the intercept prior
# A slope smaller than this has no meaningful location: b is not reported.
MIN_SLOPE_FOR_B = 0.05


@dataclass
class IRTItem:
    item_id: str
    a: float
    c: float

    @property
    def b(self) -> float | None:
        return -self.c / self.a if abs(self.a) >= MIN_SLOPE_FOR_B else None


@dataclass
class IRTFit:
    fitted: bool
    reason: str
    models: int = 0
    items: dict[str, IRTItem] = field(default_factory=dict)
    # Expected a posteriori ability per model.
    theta: dict[str, float] = field(default_factory=dict)
    iterations: int = 0
    converged: bool = False
    log_likelihood: float | None = None
    # Items left out because every repeat of every model passed (or failed).
    excluded: list[str] = field(default_factory=list)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _quadrature(n: int) -> tuple[list[float], list[float]]:
    """Equally spaced nodes on [-4, 4] with standard normal weights (rectangular quadrature, as BILOG uses)."""
    nodes = [-4.0 + 8.0 * q / (n - 1) for q in range(n)]
    dens = [math.exp(-x * x / 2) for x in nodes]
    total = sum(dens)
    return nodes, [d / total for d in dens]


def _log_sum_exp(values: list[float]) -> float:
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def _m_step(a: float, c: float, nodes: list[float], n_q: list[float], r_q: list[float]) -> tuple[float, float]:
    """Newton-Raphson on one item's (a, c) given expected trials and successes at each node, with the priors."""
    mu_a, sd_a = PRIOR_A
    mu_c, sd_c = PRIOR_C
    for _ in range(25):
        g_a = -(a - mu_a) / sd_a**2
        g_c = -(c - mu_c) / sd_c**2
        h_aa = -1 / sd_a**2
        h_cc = -1 / sd_c**2
        h_ac = 0.0
        for x, n, r in zip(nodes, n_q, r_q, strict=True):
            if n <= 0:
                continue
            p = _sigmoid(a * x + c)
            resid = r - n * p
            w = n * p * (1 - p)
            g_a += resid * x
            g_c += resid
            h_aa -= w * x * x
            h_ac -= w * x
            h_cc -= w
        det = h_aa * h_cc - h_ac * h_ac
        if det == 0:
            break
        # Newton step: delta = -H^-1 g (H is negative definite thanks to the priors).
        d_a = -(h_cc * g_a - h_ac * g_c) / det
        d_c = -(-h_ac * g_a + h_aa * g_c) / det
        scale = max(1.0, abs(d_a), abs(d_c))  # damp large steps
        a += d_a / scale
        c += d_c / scale
        if abs(d_a) < 1e-8 and abs(d_c) < 1e-8:
            break
    return a, c


def fit_2pl(
    responses: dict[str, dict[str, tuple[int, int]]],
    *,
    min_models: int = DEFAULT_MIN_MODELS,
    nodes: int = DEFAULT_NODES,
    max_iter: int = 200,
    tol: float = 1e-4,
) -> IRTFit:
    """Fit a 2PL model. `responses[item_id][model] = (passes, scored repeats)`."""
    models = sorted({m for by_model in responses.values() for m, (_, n) in by_model.items() if n > 0})
    if len(models) < min_models:
        return IRTFit(
            fitted=False,
            reason=(
                f"{len(models)} model(s); a 2PL fit needs at least {min_models}: each item's slope is estimated across "
                "models, and with fewer it is set by the prior, not the data"
            ),
            models=len(models),
        )
    usable: dict[str, dict[str, tuple[int, int]]] = {}
    excluded: list[str] = []
    for item_id, by_model in sorted(responses.items()):
        cells = {m: (s, n) for m, (s, n) in by_model.items() if n > 0}
        passes = sum(s for s, _ in cells.values())
        trials = sum(n for _, n in cells.values())
        if not cells or passes == 0 or passes == trials:
            excluded.append(item_id)
            continue
        usable[item_id] = cells
    if not usable:
        return IRTFit(
            fitted=False,
            reason="no item has both passes and failures, so there is nothing to fit",
            models=len(models),
            excluded=excluded,
        )
    xs, ws = _quadrature(nodes)
    log_w = [math.log(w) for w in ws]
    params: dict[str, list[float]] = {}
    for item_id, cells in usable.items():
        s = sum(v[0] for v in cells.values())
        n = sum(v[1] for v in cells.values())
        p = min(0.95, max(0.05, s / n))
        params[item_id] = [1.0, math.log(p / (1 - p))]
    by_model: dict[str, list[tuple[str, int, int]]] = {m: [] for m in models}
    for item_id, cells in usable.items():
        for m, (s, n) in cells.items():
            by_model[m].append((item_id, s, n))

    posterior: dict[str, list[float]] = {}
    log_lik = -math.inf
    converged = False
    iteration = 0
    for iteration in range(1, max_iter + 1):
        # E-step: each model's posterior over the nodes.
        log_p: dict[str, list[tuple[float, float]]] = {}
        for item_id, (a, c) in params.items():
            row = []
            for x in xs:
                p = min(1 - 1e-12, max(1e-12, _sigmoid(a * x + c)))
                row.append((math.log(p), math.log1p(-p)))
            log_p[item_id] = row
        total = 0.0
        for m in models:
            lp = list(log_w)
            for item_id, s, n in by_model[m]:
                row = log_p[item_id]
                for q in range(nodes):
                    lp[q] += s * row[q][0] + (n - s) * row[q][1]
            norm = _log_sum_exp(lp)
            total += norm
            posterior[m] = [math.exp(v - norm) for v in lp]
        # M-step: expected trials and successes per node, then each item's (a, c).
        change = 0.0
        for item_id, cells in usable.items():
            n_q = [0.0] * nodes
            r_q = [0.0] * nodes
            for m, (s, n) in cells.items():
                post = posterior[m]
                for q in range(nodes):
                    n_q[q] += post[q] * n
                    r_q[q] += post[q] * s
            a, c = params[item_id]
            new_a, new_c = _m_step(a, c, xs, n_q, r_q)
            change = max(change, abs(new_a - a), abs(new_c - c))
            params[item_id] = [new_a, new_c]
        log_lik = total
        if change < tol:
            converged = True
            break
    theta = {m: sum(p * x for p, x in zip(posterior[m], xs, strict=True)) for m in models}
    return IRTFit(
        fitted=True,
        reason=f"{len(models)} models (at least {min_models}): 2PL by marginal maximum likelihood (EM)",
        models=len(models),
        items={i: IRTItem(i, a, c) for i, (a, c) in params.items()},
        theta=theta,
        iterations=iteration,
        converged=converged,
        log_likelihood=log_lik,
        excluded=excluded,
    )
