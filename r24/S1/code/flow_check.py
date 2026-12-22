"""Check single-sitting totals and common rates without an optimisation library.

Use augmenting paths on home-to-venue networks. For any fixed choice of shared
venues, a vector of district demands is feasible exactly when every subset's
demand is at most its maximum flow through those venues. This follows from
max-flow/min-cut by prepending a source arc of the required size to each
district. Only seven home districts need to be considered.
"""

import argparse
from collections import defaultdict, deque
from functools import lru_cache
from itertools import combinations
from time import monotonic
import numpy as np
import pandas as pd

from independent import BASE, K, shortlist, inputs, draws, read

H = 7
EPS = 2.0e-7
SUBSETS = np.arange(1, 1 << H)
MASKS = (SUBSETS[:, None] >> np.arange(H)) & 1
SINGLE = (1 << np.arange(H)) - 1


def components(homes):
    by_site = defaultdict(set)
    for key in homes:
        for j in key[1]:
            by_site[j].add(key)
    todo = set(by_site)
    while todo:
        sites = {min(todo)}
        border = list(sites)
        members = set()
        while border:
            j = border.pop()
            for key in by_site[j] - members:
                members.add(key)
                fresh = set(key[1]) - sites
                sites.update(fresh)
                border.extend(sorted(fresh))
        todo.difference_update(sites)
        assert len(sites) <= 16
        yield sorted(sites), [(int(h), S, homes[h, S]) for h, S in sorted(members)]


def max_flow(selected, origins, seats):
    if not selected or not origins:
        return 0.0
    if len(selected) == 1:
        j = next(iter(selected))
        return min(seats[j], sum(weight for _, sites, weight in origins if j in sites))
    # Home nodes are negative, venue nodes nonnegative.
    start = -1 - len(origins)
    sink = 566
    residual = defaultdict(dict)

    def connect(i, j, t):
        residual[i][j] = float(t)
        residual[j][i] = 0.0

    for j in selected:
        connect(j, sink, seats[j])
    for i, (_, sites, weight) in enumerate(origins, 1):
        connect(start, -i, weight)
        for j in sites:
            if j in selected:
                connect(-i, j, weight)
    value = 0.0
    while True:
        prior = {start: None}
        queue = deque([start])
        while queue and sink not in prior:
            i = queue.popleft()
            for j, f in residual[i].items():
                if f > 1e-10 and j not in prior:
                    prior[j] = i
                    queue.append(j)
        if sink not in prior:
            return value
        step = float("inf")
        j = sink
        while j != start:
            i = prior[j]
            step = min(step, residual[i][j])
            j = i
        value += step
        j = sink
        while j != start:
            i = prior[j]
            residual[i][j] -= step
            residual[j][i] += step
            j = i


def evaluate_groups(groups, seats):
    # A component can be confined to one district or draw on several.
    local = defaultdict(list)
    shared = []
    for sites, origins in groups:
        participating = sorted({h for h, s, w in origins})
        active_mask = sum(1 << h for h in participating)
        opts = []
        for n in range(len(sites) + 1):
            for sub in combinations(sites, n):
                picks = frozenset(sub)
                if len(participating) == 1:
                    values = max_flow(picks, origins, seats)
                else:
                    values = np.zeros(1 << H)
                    for mask in np.unique(SUBSETS & active_mask):
                        if mask:
                            eligible = [v for v in origins if (1 << v[0]) & int(mask)]
                            values[mask] = max_flow(picks, eligible, seats)
                    values = values[SUBSETS & active_mask]
                opts.append((picks, values))
        if len(participating) == 1:
            local[participating[0]].append(opts)
        else:
            shared.append(opts)
    return local, shared


def assemble(local, shared, allowed):
    # Explicitly convolve each district's local flows by the number of sites.
    local_best = np.zeros((H, K + 1))
    for h, blocks in local.items():
        for choices in blocks:
            curve = local_best[h]
            old = curve.copy()
            for ids, v in choices:
                if ids and ids <= allowed:
                    n = len(ids)
                    np.maximum(curve[n:], old[:-n] + v, out=curve[n:])
    joint = np.zeros((1, len(SUBSETS)))
    num = np.zeros(1, dtype=int)
    for options in shared:
        active = [(len(s), v) for s, v in options if s <= allowed]
        joint = np.concatenate([joint + v for n, v in active], axis=0)
        num = np.concatenate([num + n for n, v in active])
    return local_best, joint, num


def total(curves, ranks, counts):
    # Spending a budget on an additional district.
    values = np.zeros(K + 1)
    for curve in curves:
        out = values.copy()
        for number in range(1, K + 1):
            out[number:] = np.maximum(out[number:], values[:-number] + curve[number])
        values = out
    return (values[K - counts] + ranks[:, -1]).max()


def feasible(curves, ranks, counts, weights):
    # First assume every district can use its maximum possible shared flow
    # independently. Reject if even these local site counts exceed K.
    need = np.column_stack(
        [
            np.searchsorted(curve, weights[h] - EPS - ranks[:, SINGLE[h]])
            for h, curve in enumerate(curves)
        ]
    )
    used = need.sum(axis=1) + counts
    candidates = np.flatnonzero(used <= K)
    if not len(candidates):
        return False
    for j in candidates[np.argsort(used[candidates])]:
        # If a set of districts lacks shared flow, any feasible allocation
        # must increase the local count of at least one member of that set.
        @lru_cache(None)
        def search(b):
            unmet = np.maximum(weights - curves[np.arange(H), list(b)], 0)
            deficits = MASKS @ unmet - ranks[j]
            worst = int(deficits.argmax())
            if deficits[worst] <= EPS:
                return True
            if sum(b) + counts[j] >= K:
                return False
            for h in np.flatnonzero((unmet > 1.0e-10) & (MASKS[worst] > 0)):
                if curves[h, b[h]] == curves[h, -1]:
                    continue
                q = list(b)
                q[h] += 1
                if search(tuple(q)):
                    return True
            return False

        success = search(tuple(need[j]))
        search.cache_clear()
        if success:
            return True
    return False


def partitions(n):
    for r, ix in draws(n):
        yield "720", r, ix
    rng = np.random.default_rng(20261214)
    for r in range(1, n + 1):
        yield "pooled", r, set(rng.choice(566, 284, replace=False).tolist())


def check(n=200):
    start = monotonic()
    frozen = inputs()
    observed = read("data/seating").sort_values("column").seats.to_numpy()
    published = pd.read_csv(BASE / "results/sitting.csv", dtype={"design": str})
    ix = published.set_index(["design", "rep", "sitting", "rule"]).sort_index()
    maximum_error = 0.0
    runs = 0
    for tag, rep, pool in partitions(n):
        lists, denom, homes = shortlist(frozen, pool)
        groups = list(components(homes))
        for version, seats in [("reported", observed), ("equal", np.full(566, 20))]:
            local, cross = evaluate_groups(groups, seats)
            for key, allow in lists.items():
                item = ix.loc[tag, rep, version, key]
                assert item.reviewed == len(allow)
                data = assemble(local, cross, allow)
                new = total(*data)
                error = abs(new - item.assigned)
                maximum_error = max(error, maximum_error)
                assert error < 2.0e-5, (tag, rep, version, key, error)
                t = item.assignment_floor_pct
                assert feasible(*data, t * denom / 100), (tag, rep, version, key, t, "infeasible")
                assert not feasible(*data, (t + 1.0e-7) * denom / 100), (
                    tag,
                    rep,
                    version,
                    key,
                    t,
                    "higher",
                )
                runs += 1
        if rep % 25 == 0:
            print(
                tag,
                rep,
                runs,
                "checked after",
                round(monotonic() - start, 2),
                "seconds",
                flush=True,
            )
    assert runs == 10 * (2 * n + 1)
    print(runs, "single-sitting totals and rates certified. Maximum weight error", maximum_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=200)
    check(parser.parse_args().reps)
