"""Separate the effects of the benchmark proposal and the length of the list.
Rows of a 5 by 5 comparison change the district target. Columns change the review limit.
"""

import time
import pandas as pd
from choice import Cover
from design import BUDGET, TOL, circle, context, data, save, splits, test_protection


def run():
    d = data()
    levels = [0, 1, 5, 10, 20]
    rows = []
    start = time.monotonic()
    for rep, held in splits():
        c = context(d, held)
        m = c.model
        references = {}
        ranks = {}
        for cut in levels:
            passed = (c.has > 0).all(axis=1) if cut == 0 else c.has.min(axis=1) >= c.pop * cut / 100
            a = c.near[~passed].any(axis=0)
            _, y, value = m.solve(BUDGET, a)
            _, _, ambiguity = m.solve(BUDGET, a, score=c.w * ~y, floor=(c.w, value))
            if ambiguity > TOL:
                all_meals = Cover(c.incidence, c.zloc)
                _, y0, mt = all_meals.solve(BUDGET, a, score=c.mloc, floor=(c.zloc, value))
                y = y0[c.zloc > 0]
                _, _, ambiguity = all_meals.solve(
                    BUDGET, a, score=c.zloc * ~y0, floor=[(c.zloc, value), (c.mloc, mt)]
                )
                assert ambiguity < TOL
            references[cut] = y
            ranked, _ = circle(c.unserved, c.near, a.sum())
            _, solution, best = m.solve(BUDGET, ranked)
            ranks[cut] = (ranked, solution, best, a.sum())
        cache = {}
        for target_cut, ref in references.items():
            for budget_cut, (a, y, best, cap) in ranks.items():
                key = (a.tobytes(), ref.tobytes())
                if key not in cache:
                    cache[key] = test_protection(c, a, ref, opt=y)
                f = cache[key]
                rows.append(
                    dict(
                        rep=rep,
                        target_cut_pct=target_cut,
                        budget_cut_pct=budget_cut,
                        cap=cap,
                        reviewed=a.sum(),
                        reference=c.w[ref].sum(),
                        maximum_Z=best,
                        status=f["status"],
                        protected_Z=f["protected_Z"],
                        shortfall_people=f["shortfall_people"],
                    )
                )
        if rep % 10 == 0:
            print("standards", rep, round(time.monotonic() - start, 1), flush=True)
    save(pd.DataFrame(rows), "standards")


if __name__ == "__main__":
    run()
