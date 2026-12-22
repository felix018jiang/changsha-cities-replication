"""An independent, non-MIP check on the main conclusions.
Reads CSV only, with no imports from the optimiser or simulation modules.
Enumerate small connected components of overlapping catchments. Keep the
cross-district components explicit and use discrete convolution elsewhere.
"""

from pathlib import Path
from collections import defaultdict
from functools import lru_cache
from itertools import product
import argparse
import time
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
K = 46


def read(path):
    return pd.read_csv(
        BASE / (path + ".csv"),
        keep_default_na=False,
        dtype={"foot": str, "air": str, "candidates": str},
    )


def array(s):
    return tuple(map(int, s.split()))


def close(x, y):
    assert np.allclose(x, y, atol=2.0e-5, rtol=0), (x, y)


def inputs():
    district = read("data/targets")
    tags = {v: i for i, v in enumerate(district.district)}
    circles = read("data/areas").set_index("circle").district.map(tags)
    z = read("data/registry_720")
    # All baseline meal links become active when their column is outside the draw.
    other = (z.care + z.day + z.park) > 0
    three = z.groupby("circle")[["care", "day", "park"]].max().min(axis=1)
    cc = {v: i for i, v in enumerate(circles.index)}
    no_other = [
        (cc[p.circle], circles[p.circle], p.weight, array(p.foot), array(p.air))
        for p in z[~other].itertuples()
    ]
    meal_at = [set() for _ in range(len(cc))]
    for p in z.itertuples():
        meal_at[cc[p.circle]].update(array(p.foot))
    near = [
        set(array(v))
        for v in read("data/buffers_720").set_index("circle").loc[circles.index].candidates
    ]
    return (
        tags,
        district.meal_site_target.to_numpy(),
        three.loc[circles.index].values,
        meal_at,
        no_other,
        near,
    )


def draws(n):
    rng = np.random.default_rng(20261213)
    table = read("data/strata")
    pool = table.groupby(table.stratum.replace("Outside", "outside"))
    for rep in range(n + 1):
        if not rep:
            chosen = set(table.column[table.field_group == 1])
        else:
            chosen = set()
            for _, b in pool:
                chosen.update(
                    rng.choice(b.column.to_numpy(), b.field_group.sum(), replace=False).tolist()
                )
        assert len(chosen) == 284
        yield rep, chosen


def shortlist(frozen, candidates):
    tags, quota, three, links, no_other, near = frozen
    circ = np.zeros(len(near))
    total = np.zeros(len(tags))
    air = np.zeros(566)
    districts = np.zeros((len(tags), 566))
    homes = defaultdict(float)
    for i, h, w, foot, pretty in no_other:
        if candidates.issuperset(foot):
            circ[i] += w
            total[h] += w
            for v in pretty:
                air[v] += w
                districts[h, v] += w
            if foot:
                homes[(h, foot)] += w
    reference = set()
    for i in range(len(near)):
        if not three[i] or candidates.issuperset(links[i]):
            reference.update(near[i] & candidates)
    ranked = set()
    for i in sorted(range(len(near)), key=lambda i: (-circ[i], i)):
        proposed = ranked | (candidates & near[i])
        if len(proposed) > len(reference):
            break
        ranked = proposed
    n = len(ranked)
    ordered = sorted(candidates, key=lambda i: (-air[i], i))
    raw = n * quota
    seats = raw // quota.sum()
    for j in sorted(range(len(tags)), key=lambda j: (-(raw[j] % sum(quota)), j))[: n - sum(seats)]:
        seats[j] += 1
    nominated = set()
    for j, s in enumerate(seats):
        valid = sorted(
            [i for i in candidates if districts[j, i] > 0], key=lambda i: (-districts[j, i], i)
        )
        nominated.update(valid[:s])
    for i in ordered:
        if len(nominated) == n:
            break
        nominated.add(i)
    return (
        dict(
            inventory=reference,
            circles=ranked,
            addresses=set(ordered[:n]),
            nominated=nominated,
            open=candidates,
        ),
        total,
        homes,
    )


def components(homes):
    # Records share a component exactly when proposals can overlap through a chain of homes.
    parent = {}

    def root(i):
        if i not in parent:
            parent[i] = i
        if parent[i] != i:
            parent[i] = root(parent[i])
        return parent[i]

    for _, s in homes:
        for j in s:
            parent[root(j)] = root(s[0])
    parts = defaultdict(list)
    for (h, s), w in homes.items():
        parts[root(s[0])].append((h, s, w))
    isolated = defaultdict(list)
    shared = []
    largest = 0
    for rows in parts.values():
        ids = sorted({x for _, s, _ in rows for x in s})
        largest = max(largest, len(ids))
        assert largest <= 16
        hset = set(i for i, s, w in rows)
        bits = {j: 1 << i for i, j in enumerate(ids)}
        vals = []
        links = [(h, sum(bits[j] for j in s), w) for h, s, w in rows]
        for mask in range(1 << len(ids)):
            chosen = frozenset(x for x in ids if mask & bits[x])
            weight = np.zeros(7)
            for h, inc, w in links:
                if inc & mask:
                    weight[h] += w
            vals.append((chosen, weight))
        if len(hset) > 1:
            shared.append(vals)
        else:
            isolated[next(iter(hset))].append(vals)
    # Every configuration of sites whose catchments span home districts.
    multi = []
    for combination in product(*shared):
        selected = frozenset().union(*(k for k, w in combination))
        wt = sum((w for k, w in combination), start=np.zeros(7))
        multi.append((selected, wt))
    return isolated, multi, largest


def profile(local, cross, available):
    curves = np.zeros((7, K + 1))
    for h, parts in local.items():
        for opts in parts:
            top = defaultdict(float)
            for s, w in opts:
                if s and s <= available:
                    top[len(s)] = max(w[h], top[len(s)])
            prev = curves[h].copy()
            for k, v in top.items():
                curves[h, k:] = np.maximum(curves[h, k:], prev[:-k] + v)
    plans = [(len(s), v) for s, v in cross if s <= available]
    return curves, np.array([n for n, _ in plans], int), np.stack([w for _, w in plans])


def costs(curves, extra, weights, threshold):
    req = np.stack(
        [np.searchsorted(f, threshold[j] - weights[:, j] - 1.0e-7) for j, f in enumerate(curves)],
        axis=1,
    )
    return req, req.sum(axis=1) + extra


def value_at(curves, extra, weights, cut):
    # For each vector of required local counts, combine the seven local curves.
    req, cost = costs(curves, extra, weights, cut)
    ok = cost <= K
    if not ok.any():
        return np.nan

    @lru_cache(maxsize=8192)
    def combine(lower):
        j = len(lower) - 1
        v = curves[j].copy()
        v[: lower[-1]] = -np.inf
        if j == 0:
            return v
        current = combine(lower[:-1])
        # max-plus convolution, truncated at the common site budget
        z = np.full(K + 1, -np.inf)
        for b in range(lower[-1], K + 1):
            z[b:] = np.maximum(z[b:], current[: K + 1 - b] + v[b])
        return z

    options = (
        combine(tuple(lo))[K - b] + val
        for lo, b, val in zip(req[ok], extra[ok], weights[ok].sum(axis=1))
    )
    return max(options)


def certify_reopen(local, cross, available, threshold, bound):
    # At most q sites outside the screened list. For every district, budget and q,
    # tabulate its greatest coverage before adding any cross-district components.
    data = [(len(s), len(s - available), w) for s, w in cross if len(s - available) <= bound]
    km = np.array([k for k, q, w in data])
    outside = np.array([q for k, q, w in data])
    wt = np.stack([w for k, q, w in data])
    qcap = bound + 1
    best = np.zeros((qcap, len(km)), int)
    for h in range(7):
        F = np.zeros((K + 1, qcap))
        for opts in local[h]:
            prev = F.copy()
            for s, w in opts:
                k = len(s)
                q = len(s - available)
                if k and q < qcap:
                    F[k:, q:] = np.maximum(F[k:, q:], prev[: K + 1 - k, : qcap - q] + w[h])
        cost = np.stack(
            [np.searchsorted(F[:, q], threshold[h] - wt[:, h] - 1.0e-7) for q in range(qcap)]
        )
        acc = best.copy()
        best += cost[0]
        for q in range(1, qcap):
            best[q:] = np.minimum(best[q:], acc[: qcap - q] + cost[q])
    price = outside[None, :] + np.arange(qcap)[:, None]
    ok = best + km[None, :] <= K
    return int(np.min(price[ok], initial=K + 1))


def certify(n):
    H = inputs()
    regions = list(H[0])
    data = read("results/720").set_index(["rep", "rule"]).sort_index()
    eq = read("results/equity_720").set_index(["rep", "rule"]).sort_index()
    floors = read("results/districts_720").set_index(["rep", "rule", "region"]).sort_index()
    reopen = read("results/reopen_720").set_index(["rep", "rule"]).sort_index()
    start = time.monotonic()
    rows = []
    for rep, chosen in draws(n):
        screens, denominator, homes = shortlist(H, chosen)
        local, cross, largest = components(homes)
        for key, L in screens.items():
            p = data.loc[(rep, key)]
            h = floors.loc[(rep, key)].loc[regions]
            R = h.reference.to_numpy()
            assert p.reviewed == len(L)
            close(denominator, h.priority)
            agg = profile(local, cross, L)
            ceiling = np.zeros(7)
            for (j, s), w in homes.items():
                if not L.isdisjoint(s):
                    ceiling[j] += w
            close(ceiling, h.ceiling)
            total = value_at(*agg, np.zeros(7))
            close(total, p.maximum_Z)
            if np.any(ceiling < R - 2.0e-5):
                status = "ceiling"
                protected = np.nan
            else:
                protected = value_at(*agg, R)
                status = "feasible" if np.isfinite(protected) else "sites"
            assert status == p.status, (rep, key, status, p.status)
            if status == "feasible":
                close(protected, float(p.protected_Z))
            if status == "sites":
                # At this stage only need to establish whether 47 sites suffice.
                # The per-district curves through 46 already provide such a witness.
                assert costs(*agg, R)[1].min() == 47
            best = eq.loc[(rep, key), "maximin_pct"]
            assert costs(*agg, denominator * best / 100)[1].min() <= K, (rep, key, best)
            assert costs(*agg, denominator * (best + 1.0e-7) / 100)[1].min() > K, (rep, key, best)
            maxZ = value_at(*agg, denominator * best / 100)
            close(maxZ, eq.loc[(rep, key), "Z_at_maximin"])
            exceptions = 0
            if key not in ("open", "inventory"):
                exceptions = int(reopen.loc[(rep, key), "extra_min"])
                assert (exceptions == 0) == (status == "feasible")
                if exceptions:
                    minimum = certify_reopen(local, cross, L, R, exceptions)
                    assert minimum == exceptions, (rep, key, minimum, exceptions)
            rows.append(
                dict(
                    rep=rep,
                    rule=key,
                    largest_component=largest,
                    cross_choices=len(cross),
                    maximum_Z=total,
                    status=status,
                    protected_Z=protected,
                    rate_verified_pct=best,
                    Z_at_rate=maxZ,
                    extra_min=exceptions,
                )
            )
        if rep % 10 == 0:
            print(
                rep,
                "largest component",
                largest,
                "cross subsets",
                len(cross),
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    print(len(rows), "independent checks passed", flush=True)
    if n == 200:
        pd.DataFrame(rows).to_csv(
            BASE / "results" / "certificates.csv", index=False, float_format="%.13g"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=200)
    certify(p.parse_args().reps)
