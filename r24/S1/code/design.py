"""Construct the blind analytical design from aggregated opportunity profiles.
Each input row is a group sharing a home circle and identical access sets.
No personal or venue address is required.
"""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from choice import Cover

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / "data"
RESULT = HERE / "results"
TOL = 2e-5
BUDGET = 46


def table(name):
    return pd.read_csv(
        DATA / (name + ".csv"),
        keep_default_na=False,
        dtype={"foot": str, "air": str, "candidates": str},
    )


def save(df, name):
    RESULT.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULT / (name + ".csv"), index=False, float_format="%.13g")


def matrix(series, cols):
    js = [
        np.fromstring(row, dtype=int, sep=" ") if row else np.empty(0, dtype=int) for row in series
    ]
    ind = np.r_[0, np.cumsum([len(i) for i in js])]
    return csr_matrix((np.ones(ind[-1], bool), np.concatenate(js), ind), shape=(len(series), cols))


def data(source="registry", radius=720):
    profiles = table("registry_" + str(radius) if source == "registry" else source)
    zones = table("buffers_" + str(radius) if source == "registry" else source + "_buffers")
    areas = table("areas").set_index("circle").loc[zones.circle]
    targets = table("targets").set_index("district").meal_site_target
    n = {"registry": 566, "stations": 291}[source]
    g = areas.index.get_indexer(profiles.circle)
    district = targets.index.get_indexer(areas.district)
    assert min(g) >= 0 and min(district) >= 0
    a = matrix(profiles.foot, n)
    l = matrix(profiles.air, n)
    assert a.multiply(l).nnz == a.nnz
    return SimpleNamespace(
        source=source,
        radius=radius,
        n=n,
        nc=len(zones),
        g=g,
        areas=areas.index.to_numpy(),
        district=district,
        home=district[g],
        names=targets.index.to_numpy(),
        targets=targets.to_numpy(),
        pop=profiles.weight.to_numpy(),
        types=profiles[["care", "day", "park"]].to_numpy(bool),
        existing=profiles.meal.to_numpy(bool),
        foot=a,
        air=l,
        near=matrix(zones.candidates, n).toarray(),
    )


def splits(method="stratified", n=200):
    info = table("strata")
    ordered = info.field_group.to_numpy(bool)
    if method == "stratified":
        yield 0, ordered
    strata = [
        (a.index.to_numpy(), int(a.field_group.sum()))
        for _, a in info.groupby(info.stratum.replace("Outside", "outside"))
    ]
    rng = np.random.default_rng(20261213 if method == "stratified" else 20261214)
    for b in range(1, n + 1):
        held = np.zeros(len(info), bool)
        if method == "stratified":
            for pool, k in strata:
                held[rng.choice(pool, k, replace=False)] = True
        elif method == "pooled":
            held[rng.choice(len(info), 284, replace=False)] = True
        else:
            raise ValueError(method)
        assert held.sum() == 284
        yield b, held


def context(d, held=None, limit=0, cut=0):
    if held is None:
        held = np.ones(d.n, bool)
    avail = ~(d.existing | (d.foot @ ~held))
    priority = avail & (d.types.sum(axis=1) <= limit)

    def count(q):
        return np.bincount(d.g, weights=q, minlength=d.nc)

    coverage = np.stack([count(d.pop * t) for t in [*d.types.T, ~avail]], axis=1)
    total = count(d.pop)
    passing = (coverage > 0).all(axis=1) if not cut else (coverage.min(axis=1) >= cut * total / 100)
    passing |= total <= 0
    near = d.near[:, held]
    ref = near[~passing].any(axis=0)
    z = d.pop * priority
    m = d.pop * avail
    possible = avail & (d.foot.getnnz(axis=1) > 0)
    subset = d.foot[possible][:, held]
    zloc = z[possible]
    mloc = m[possible]
    used = zloc > 0
    model = Cover(subset[used], zloc[used])
    # Until review, only the baseline opportunity map, zone buffers and
    # circular (straight-line) candidate catchments enter the scores.
    scores = np.stack([(d.air.T @ (z * (d.home == j)))[held] for j in range(len(d.names))])
    return SimpleNamespace(
        d=d,
        held=held,
        all=np.ones(held.sum(), bool),
        has=coverage,
        z=z,
        m=m,
        unserved=count(z),
        mealgap=count(m),
        passage=passing,
        near=near,
        ref=ref,
        cap=int(ref.sum()),
        pop=total,
        model=model,
        incidence=subset,
        reachable=d.g[possible],
        w=zloc[used],
        home=d.home[possible][used],
        zloc=zloc,
        mloc=mloc,
        scores=scores,
        score=(d.air.T @ z)[held],
        elder=(d.air.T @ m)[held],
    )


def top(score, n):
    mask = np.zeros(score.size, bool)
    mask[np.argsort(-score, kind="stable")[:n]] = True
    return mask


def circle(order, near, n, last=None):
    """Longest feasible whole prefix; optionally fill part of the last group by address score."""
    added = np.logical_or.accumulate(near[np.argsort(-order, kind="stable")], axis=0)
    k = int(np.sum(added.sum(axis=1) <= n))
    allowed = added[k - 1].copy() if k else np.zeros(near.shape[1], bool)
    if last is not None and allowed.sum() < n:
        inside = np.flatnonzero(added[k] & ~allowed)
        allowed[inside[top(last[inside], n - int(allowed.sum()))]] = True
        assert allowed.sum() == n
    return allowed, k


def reserve(c, n, shares):
    """District nominations use only priority weights within straight-line reach.
    Largest remainders, alphabetical district tie-break. Count nominations once.
    Any spare review places are filled by the citywide address ranking.
    """
    raw = n * shares
    slots = raw // shares.sum()
    slots += top(raw % shares.sum(), n - int(slots.sum()))
    assert slots.sum() == n
    a = np.zeros_like(c.ref)
    for v, q in zip(c.scores, slots):
        a |= top(v, int(q)) & (v > 0)
    free = np.flatnonzero(~a)
    initial = a.sum()
    a[free[top(c.score[free], n - int(initial))]] = True
    assert a.sum() == n
    return a, int(initial)


def options(c):
    group, k = circle(c.unserved, c.near, c.cap)
    n = int(group.sum())
    areaquota, nominated = reserve(c, n, c.d.targets)
    return (
        dict(
            inventory=c.ref,
            circles=group,
            addresses=top(c.score, n),
            nominated=areaquota,
            open=c.all,
        ),
        k,
        nominated,
    )


def test_protection(c, allowed, baseline, level=1.0, opt=None, retain=False):
    """Check a territorial commitment. Distinguish a reach ceiling from a binding site limit."""
    model = c.model
    group = lambda mask: np.bincount(c.home, weights=c.w * mask, minlength=len(c.d.names))
    required = level * group(baseline)
    ceiling = group(model.reach(np.flatnonzero(allowed)))
    below = required > ceiling + TOL
    info = dict(
        unreachable=int(below.sum()),
        shortfall_people=np.maximum(required - ceiling, 0).sum(),
        status="ceiling",
        protected_Z=np.nan,
        protected_loss=np.nan,
    )
    if below.any():
        return info
    floors = [(c.w * (c.home == j), v) for j, v in enumerate(required) if v > 0]
    if opt is not None and np.all(group(opt) + TOL >= required):
        value = c.w[opt].sum()
    else:
        try:
            _, plan, value = model.solve(BUDGET, allowed, floor=floors)
            assert np.all(group(plan) + TOL >= required)
        except RuntimeError as e:
            if "infeasible" not in str(e).lower():
                raise
            info["status"] = "sites"
            return info
    info.update(status="feasible", protected_Z=value)
    if retain:
        _, plan, kept = model.solve(
            BUDGET, allowed, score=c.w * baseline, floor=floors + [(c.w, value)]
        )
        assert np.all(group(plan) + TOL >= required)
        info["protected_loss"] = max(0.0, c.w[baseline].sum() - kept)
    return info
