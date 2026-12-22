"""Reconstruct the single-refusal tests with integer programming.

Start from any optimal selection in the original menu. Try to find another
joint solution after removing each venue. If a venue does not occur in a
solution already found, that solution verifies feasibility without it.
"""

from collections import defaultdict
from time import monotonic
import numpy as np
import pandas as pd
from design import splits, context, data, TOL, BUDGET, RESULT
from extensions import menus, groups
from joint_inputs import ids


def run():
    start = monotonic()
    d = data()
    reps = solves = 0
    results = (
        pd.read_csv(RESULT / "refusals.csv", keep_default_na=False)
        .set_index(["rep", "menu"])
        .sort_index()
    )
    tests = (
        pd.read_csv(RESULT / "extensions.csv")
        .query("series=='matched' and rep>0 and state=='joint'")
        .set_index(["rep", "menu"])
        .sort_index()
    )
    assert results.index.equals(tests.index) and len(results) == 585
    for i, held in splits():
        if i == 0:
            continue
        c = context(d, held)
        M = menus(c, c.cap)
        weights, den = groups(c)
        full = np.flatnonzero(held)
        for key, row in tests.loc[i].iterrows():
            mask = M[key]
            obs = results.loc[(i, key)]
            assert row.higher_B_total_lower_floor == obs.trade and mask.sum() == obs.reviewed
            ready = ids(row.site_columns)
            assert ready <= set(full[mask]) and len(ready) <= BUDGET
            possible = set(np.flatnonzero(np.isin(full, list(ready))))
            required = den * row.required_rate / 100
            t = row.required_total
            floors = list(zip(weights, required))

            def check_sites(ws):
                assert len(ws) <= BUDGET and mask[list(ws)].all()
                x = c.model.reach(list(ws))
                assert (
                    c.w[x].sum() + TOL >= t and (weights @ x.astype(float) + TOL >= required).all()
                )

            check_sites(possible)
            kept = defaultdict(set)
            while possible:
                j = min(possible)
                possible.remove(j)
                allowed = mask.copy()
                allowed[j] = False
                cap = weights @ c.model.reach(np.flatnonzero(allowed)).astype(float)
                if (cap + TOL < required).any():
                    kept["reach"].add(full[j])
                    continue
                try:
                    solves += 1
                    js, _, total = c.model.solve(BUDGET, allowed, floor=floors)
                except RuntimeError as exc:
                    if "infeasible" not in str(exc).lower():
                        raise
                    kept["limit"].add(full[j])
                    continue
                if total + TOL < t:
                    kept["total"].add(full[j])
                else:
                    assert allowed[js].all()
                    check_sites(set(js))
                    possible.intersection_update(js)
            assert all(kept[k] == ids(obs[k + "_columns"]) for k in ["reach", "limit", "total"])
            critical = sum(map(len, kept.values()))
            assert obs.critical == critical and obs.robust == (critical == 0)
            reps += 1
        if i % 25 == 0:
            print(i, reps, solves, round(monotonic() - start, 1), flush=True)
    assert reps == 585
    print(
        "All refusal results confirmed.",
        int(results.reviewed.sum()),
        "single withdrawals.",
        solves,
        "constrained optimisations.",
    )


if __name__ == "__main__":
    run()
