"""Maximum walking coverage for every site limit on the original lists.
Selection is re-optimised at each count. The solutions need not be nested.
"""

from collections import defaultdict
import time
import numpy as np
import pandas as pd
from design import BUDGET, RESULT, TOL, context, data, options, save, splits


def curves(A, w, lists):
    parent = {}

    def root(j):
        parent.setdefault(j, j)
        if parent[j] != j:
            parent[j] = root(parent[j])
        return parent[j]

    groups = defaultdict(float)
    for i, weight in enumerate(w):
        group = tuple(A.indices[A.indptr[i] : A.indptr[i + 1]])
        assert group
        groups[group] += weight
        for j in group:
            parent[root(j)] = root(group[0])
    connected = defaultdict(list)
    for group, weight in groups.items():
        connected[root(group[0])].append((group, weight))
    best = {k: np.zeros(A.shape[1] + 1) for k in lists}
    for sub in connected.values():
        cols = sorted({j for group, _ in sub for j in group})
        assert len(cols) <= 16
        flag = {j: 1 << h for h, j in enumerate(cols)}
        rows = np.arange(1 << len(cols))
        values = np.zeros_like(rows, dtype=float)
        for group, weight in sub:
            values[(rows & sum(flag[j] for j in group)) > 0] += weight
        cost = np.array([int(r).bit_count() for r in rows])
        for key, L in lists.items():
            blocked = sum(flag[j] for j in cols if not L[j])
            valid = (rows & blocked) == 0
            top = np.zeros(len(cols) + 1)
            np.maximum.at(top, cost[valid], values[valid])
            prev = best[key].copy()
            for count, value in enumerate(top):
                if count and value > 0:
                    best[key][count:] = np.maximum(best[key][count:], prev[:-count] + value)
    return best


def run(tag):
    d = data("stations" if tag == "stations" else "registry")
    trials = (
        [(0, None)] if tag == "stations" else splits("pooled" if tag == "pooled" else "stratified")
    )
    prev = (
        pd.read_csv(RESULT / ("districts_" + tag + ".csv"))
        .groupby(["rep", "rule"])[["after", "ceiling"]]
        .sum()
    )
    out = []
    start = time.monotonic()
    for rep, held in trials:
        c = context(d, held)
        lists = options(c)[0]
        series = curves(c.model.a, c.w, lists)
        for key, v in series.items():
            assert np.all(np.diff(v) >= -TOL)
            ref = prev.loc[(rep, key)]
            assert abs(v[BUDGET] - ref.after) < TOL and abs(v[-1] - ref.ceiling) < TOL
            assert abs(v[lists[key].sum()] - v[-1]) < TOL
            assert (v <= series["open"] + TOL).all()
        out.append(
            pd.DataFrame(
                dict(
                    design=tag,
                    rep=rep,
                    site_limit=np.arange(len(c.all) + 1),
                    **{key + "_Z": v for key, v in series.items()}
                )
            )
        )
        if rep % 50 == 0:
            print(tag, rep, round(time.monotonic() - start, 2), flush=True)
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    save(
        pd.concat([run(tag) for tag in ["720", "pooled", "stations"]], ignore_index=True),
        "commissioning",
    )
