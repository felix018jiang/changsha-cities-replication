"""Diagnose exactly matching district omissions in two plans.
Maximise total coverage subject only to some positive access in EVERY district.
This weak test is separate from maximising the least district rate.
"""

import time
import numpy as np
import pandas as pd
from design import BUDGET, RESULT, TOL, circle, context, data, options, save, splits


def run():
    d = data()
    n = len(d.names)
    furong = list(d.names).index("Furong")
    records = []
    start = time.monotonic()
    for tag in ("720", "pooled"):
        zones = pd.read_csv(RESULT / ("districts_" + tag + ".csv"))
        geo = zones.set_index(["rep", "rule", "region"]).sort_index()
        for rep, held in splits("stratified" if tag == "720" else "pooled"):
            c = context(d, held)
            screens = options(c)[0]
            linked = c.model.a[c.home == furong].getnnz(axis=0) > 0
            m = c.model
            plans = dict(inventory=screens["inventory"], circles=screens["circles"])
            if tag == "720":
                plans["filled"] = circle(c.unserved, c.near, c.cap, last=c.score)[0]
            # One covered positive-weight profile in each district suffices.
            assert c.w.min() > 0 and BUDGET >= n
            positive = [((c.home == j).astype(float), 1.0) for j in range(n)]

            def totals(mask):
                return np.bincount(c.home, weights=c.w * mask, minlength=n)

            def excluded(values):
                return "|".join(d.names[values == 0]) or "none"

            for key, L in plans.items():
                full = totals(m.reach(np.flatnonzero(L)))
                if key != "filled":
                    g = geo.loc[(rep, key)].loc[d.names]
                    after = g.after.to_numpy()
                    value = after.sum()
                    np.testing.assert_allclose(full, g.ceiling, atol=TOL, rtol=0)
                    assert g.alternative_weight.max() < TOL
                else:
                    _, covered, value = m.solve(BUDGET, L)
                    _, _, alt = m.solve(BUDGET, L, score=c.w * ~covered, floor=(c.w, value))
                    # The main references have fixed beneficiaries. Check the
                    # new partial-circle variant before using any district totals.
                    assert alt < TOL, (rep, key, alt)
                    after = totals(covered)
                attainable = bool((full > 0).all())
                if not attainable:
                    adjusted = np.nan
                elif (after > 0).all():
                    adjusted = value
                else:
                    _, served, adjusted = m.solve(BUDGET, L, floor=positive)
                    assert (totals(served) > 0).all()
                    assert adjusted <= value + TOL
                records.append(
                    dict(
                        design=tag,
                        rep=rep,
                        rule=key,
                        reviewed=int(L.sum()),
                        missed_in_plan=excluded(after),
                        missed_on_list=excluded(full),
                        furong_options=int((linked & L).sum()),
                        furong_bound=full[furong],
                        maximum_Z=value,
                        Z_with_all=adjusted,
                        cost_positive=max(0.0, value - adjusted) if attainable else np.nan,
                    )
                )
            if rep % 25 == 0:
                print(tag, rep, round(time.monotonic() - start, 1), flush=True)
    save(pd.DataFrame(records), "repair")


if __name__ == "__main__":
    run()
