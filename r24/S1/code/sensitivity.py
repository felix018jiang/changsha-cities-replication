"""Vary eligibility, the circle screen or the population layer one at a time."""

import numpy as np
import pandas as pd
from choice import Cover
from design import BUDGET, TOL, context, data, options, save, splits, table, test_protection
from copy import copy
import time


def run():
    d = data()
    weights = table("weights")
    assert np.array_equal(weights.row, np.arange(len(d.pop)))
    rows = []
    start = time.monotonic()
    for rep, held in splits():
        for label in [
            "cut1",
            "cut5",
            "cut10",
            "cut20",
            "short",
            "age65",
            "density",
            "upto_one",
            "all_meal",
        ]:
            model = copy(d)
            if label in weights:
                model.pop = weights[label].to_numpy()
            c = context(
                model,
                held,
                limit={"upto_one": 1, "all_meal": 3}.get(label, 0),
                cut=int(label[3:]) if label.startswith("cut") else 0,
            )
            opts, count, _ = options(c)
            m = c.model
            _, _, best = m.solve(BUDGET)
            _, ref, r = m.solve(BUDGET, c.ref)
            _, _, alt = m.solve(BUDGET, c.ref, score=c.w * ~ref, floor=(c.w, r))
            if alt > TOL:
                entire = Cover(c.incidence, c.zloc)
                _, y, mt = entire.solve(BUDGET, c.ref, score=c.mloc, floor=(c.zloc, r))
                ref = y[c.zloc > 0]
                _, _, alt = entire.solve(
                    BUDGET, c.ref, score=c.zloc * ~y, floor=[(c.zloc, r), (c.mloc, mt)]
                )
            for key in ["inventory", "circles", "addresses"]:
                a = opts[key]
                _, covered, v = m.solve(BUDGET, a)
                by_region = np.bincount(
                    c.home, weights=c.w * m.reach(np.flatnonzero(a)), minlength=len(d.names)
                )
                if alt < TOL:
                    status = (
                        test_protection(c, a, ref, opt=covered)["status"]
                        if key != "inventory"
                        else "feasible"
                    )
                else:
                    status = "reference_tie"
                rows.append(
                    dict(
                        rep=rep,
                        setting=label,
                        rule=key,
                        priority=c.z.sum(),
                        cap=c.cap,
                        reviewed=a.sum(),
                        flagged=(~c.passage).sum(),
                        reference=r,
                        open_max=best,
                        maximum=v,
                        gap_pct=100 * (best - v) / best,
                        status=status,
                        zero_districts=sum(by_region < 1e-8),
                        alternative_weight=alt,
                    )
                )
        if rep % 10 == 0:
            print("sensitivity", rep, round(time.monotonic() - start, 1), flush=True)
    save(pd.DataFrame(rows), "sensitivity")


if __name__ == "__main__":
    run()
