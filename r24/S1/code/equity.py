"""Maximise the minimum district coverage rate, then total priority coverage.
The denominators include every priority origin, even if no candidate reaches it.
"""

import argparse
import itertools
import time
import warnings
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix, hstack, vstack
import numpy as np
import pandas as pd
from choice import Cover
from design import BUDGET, RESULT, TOL, context, data, options, save, splits


def maximin(model, wgt, denominator, allowed, k, incumbent=None):
    totals = lambda reach: wgt @ reach.astype(float)
    rates = lambda reach: 100 * totals(reach) / denominator
    assert np.all(denominator > 0)
    g = len(wgt)
    cap = rates(model.reach(np.flatnonzero(allowed)))
    upper = cap.min()
    if incumbent is not None and abs(rates(incumbent).min() - upper) < 1e-10:
        return upper, upper, model.w[incumbent].sum()
    if upper == 0:
        return 0.0, 0.0, model.solve(k, allowed)[2]
    # t is in percentage points. Only the site choices are integral.
    n, p = model.n, model.p
    group = np.stack([model.group(b) for b in wgt])
    blocks = [
        hstack([vstack([model.count, model.coverage]), csr_matrix((1 + p, 1))]),
        hstack([csr_matrix((g, n)), csr_matrix(-group), csr_matrix(denominator[:, None] / 100)]),
    ]
    hi = np.r_[k, np.zeros(p + g)]
    mat = LinearConstraint(vstack(blocks, format="csr"), np.full(len(hi), -np.inf), hi)
    opt = dict(
        mip_rel_gap=0.0,
        mip_abs_gap=1.0e-9,
        primal_feasibility_tolerance=1e-9,
        mip_feasibility_tolerance=1e-9,
        time_limit=90,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*", category=RuntimeWarning
        )
        res = milp(
            c=np.r_[np.zeros(n + p), -1.0],
            integrality=np.r_[model.integrality, 0],
            bounds=Bounds(np.zeros(n + p + 1), np.r_[allowed.astype(float), np.ones(p), 100.0]),
            constraints=mat,
            options=opt,
        )
    if not res.success:
        raise RuntimeError(res.message)
    x = np.flatnonzero(res.x[:n] > 0.5)
    assert len(x) <= k and allowed[x].all()
    level = rates(model.reach(x)).min()
    assert abs(level + res.fun) < 1e-7 and level <= upper + 1e-8
    floors = [(a, b * level / 100) for a, b in zip(wgt, denominator)]
    _, reach, maximum = model.solve(k, allowed, floor=floors)
    assert abs(rates(reach).min() - level) < 1e-6
    return upper, level, maximum


def test_equity():
    rng = np.random.default_rng(958)
    for r in range(24):
        a = rng.random((19, 8)) < 0.32
        w = rng.uniform(0.5, 5, size=19)
        m = Cover(a, w)
        weights = np.stack([w * (np.arange(len(w)) % 3 == j) for j in range(3)])
        denominator = weights.sum(axis=1)
        allowed = rng.random(8) < 0.85
        upper, level, best = maximin(m, weights, denominator, allowed, 3)
        opt = []
        for i in range(4):
            for choices in itertools.combinations(np.flatnonzero(allowed), i):
                covered = a[:, list(choices)].any(axis=1)
                opt.append(((100 * (weights @ covered) / denominator).min(), w[covered].sum()))
        top = max(t for t, v in opt)
        value = max(v for t, v in opt if t >= top - 1e-9)
        assert abs(level - top) < 1e-7 and abs(best - value) < TOL
    return 24


def run(tag):
    d = data("stations" if tag == "stations" else "registry")
    source = pd.read_csv(RESULT / ("districts_" + tag + ".csv")).set_index(["rep", "rule"])
    splits_to_run = (
        [(0, None)] if tag == "stations" else splits("pooled" if tag == "pooled" else "stratified")
    )
    rows = []
    start = time.monotonic()
    for rep, held in splits_to_run:
        c = context(d, held)
        wgt = np.stack([c.w * (c.home == j) for j in range(len(d.names))])
        denominator = np.bincount(d.home, weights=c.z, minlength=len(d.names))
        for key, a in options(c)[0].items():
            h = source.loc[(rep, key), :].set_index("region").loc[d.names]
            assert np.allclose(h.priority, denominator, rtol=0, atol=TOL)
            at_total = (100 * h.after / h.priority).min()
            upper, level, value = maximin(c.model, wgt, denominator, a, BUDGET)
            assert level + 1.0e-7 >= at_total
            assert abs(upper - (100 * h.ceiling / h.priority).min()) < 1e-7
            assert value <= h.after.sum() + TOL
            rows.append(
                dict(
                    design=tag,
                    rep=rep,
                    rule=key,
                    reviewed=a.sum(),
                    ceiling_pct=upper,
                    at_total_pct=at_total,
                    maximin_pct=level,
                    Z_at_maximin=value,
                    maximum_Z=h.after.sum(),
                    cost_in_Z=max(0.0, h.after.sum() - value),
                )
            )
        if rep % 20 == 0:
            print(tag, rep, round(time.monotonic() - start, 1), flush=True)
    save(pd.DataFrame(rows), "equity_" + tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["720", "pooled", "stations", "test"])
    tag = p.parse_args().tag
    if tag == "test":
        print(test_equity())
    else:
        run(tag)
