"""Fill the last circle to the exact reference review count and recompute both criteria."""

import numpy as np
import pandas as pd
from choice import Cover
from design import BUDGET, TOL, circle, context, data, reserve, save, splits, test_protection, top
from equity import maximin
import time


def run():
    d = data()
    rows = []
    start = time.monotonic()
    for rep, held in splits():
        c = context(d, held)
        m = c.model
        _, base, r = m.solve(BUDGET, c.ref)
        _, _, other = m.solve(BUDGET, c.ref, score=c.w * ~base, floor=(c.w, r))
        if other > TOL:
            both = Cover(c.incidence, c.zloc)
            _, rb, mt = both.solve(BUDGET, c.ref, score=c.mloc, floor=(c.zloc, r))
            base = rb[c.zloc > 0]
            _, _, other = both.solve(
                BUDGET, c.ref, score=c.zloc * ~rb, floor=[(c.zloc, r), (c.mloc, mt)]
            )
        assert other < TOL
        _, _, best = m.solve(BUDGET)
        wgt = np.stack([c.w * (c.home == j) for j in range(len(d.names))])
        denom = np.bincount(d.home, weights=c.z, minlength=len(d.names))
        same = {
            "circles": circle(c.unserved, c.near, c.cap, last=c.score)[0],
            "index_fill": circle(c.unserved, c.near, c.cap, last=np.zeros_like(c.score))[0],
            "addresses": top(c.score, c.cap),
            "nominated": reserve(c, c.cap, d.targets)[0],
        }
        for key, list_ in same.items():
            assert int(list_.sum()) == c.cap
            _, y, v = m.solve(BUDGET, list_)
            p = test_protection(c, list_, base, opt=y)
            upper, minimum, value = maximin(m, wgt, denom, list_, BUDGET, incumbent=y)
            rows.append(
                dict(
                    rep=rep,
                    rule=key,
                    reviewed=c.cap,
                    maximum_Z=v,
                    reference=r,
                    gap_pct=100 * (best - v) / best,
                    status=p["status"],
                    ceiling_pct=upper,
                    maximin_pct=minimum,
                    Z_at_maximin=value,
                )
            )
        if rep % 20 == 0:
            print("cap", rep, round(time.monotonic() - start, 1), flush=True)
    save(pd.DataFrame(rows), "equal_cap")


if __name__ == "__main__":
    run()
