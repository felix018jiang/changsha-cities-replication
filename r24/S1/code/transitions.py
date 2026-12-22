"""Who is reachable only under one admission procedure?

Compare grouped vs individual rankings at identical review counts. Recheck
the consequence of adding district counts to both targets under two
ways of drawing candidates. District counts belong to the same partition.
"""

import numpy as np
import pandas as pd
from design import BUDGET, RESULT, TOL, save
from extensions import groups_of_draws, menus, groups


def run():
    tests = pd.read_csv(RESULT / "extensions.csv").set_index(["series", "rep", "menu"]).sort_index()
    samples = []
    requirements = []
    for series, code in [("matched", "720"), ("pooled_matched", "pooled")]:
        districts = (
            pd.read_csv(RESULT / ("districts_" + code + ".csv"))
            .query("rule=='inventory'")
            .set_index(["rep", "region"])
            .sort_index()
        )
        for rep, c in groups_of_draws(series, 200):
            if rep == 0:
                continue
            M = menus(c, c.cap)
            u, v = M["grouped"], M["addresses"]
            h, den = groups(c)
            g = c.model.reach(np.flatnonzero(u))
            a = c.model.reach(np.flatnonzero(v))
            unique = c.model.a.getnnz(axis=1) == 1
            live = c.model.a.getnnz(axis=0) > 0
            samples.append(
                dict(
                    series=series,
                    rep=rep,
                    reviewed=c.cap,
                    swaps=np.sum(u & ~v),
                    grouped_only_active=np.sum(u & ~v & live),
                    individual_only_active=np.sum(v & ~u & live),
                    grouped_only_Z=c.w[g & ~a].sum(),
                    individual_only_Z=c.w[a & ~g].sum(),
                    grouped_only_sole_Z=c.w[g & ~a & unique].sum(),
                    individual_only_sole_Z=c.w[a & ~g & unique].sum(),
                    shared_Z=c.w[a & g].sum(),
                    neither_Z=c.w[~a & ~g].sum(),
                )
            )
            counts = districts.loc[rep].loc[c.d.names].reference.to_numpy()
            for key in ("grouped", "addresses", "nominated", "open"):
                task = tests.loc[(series, rep, key)]
                assert abs(task.A_total - counts.sum()) < TOL
                req = np.maximum(task.required_rate * den / 100, counts)
                mask = M[key]
                allreach = h @ c.model.reach(np.flatnonzero(mask)).astype(float)
                short = allreach + TOL < req
                v = np.nan
                sites = ""
                state = "out_of_reach"
                if not short.any():
                    try:
                        js, y, v = c.model.solve(BUDGET, mask, floor=list(zip(h, req)))
                        assert (h @ y.astype(float) + TOL >= req).all() and mask[js].all()
                        state = "joint" if v + TOL >= task.required_total else "insufficient_total"
                        sites = " ".join(map(str, np.flatnonzero(c.held)[js]))
                    except RuntimeError as exc:
                        if "infeasible" not in str(exc).lower():
                            raise
                        state = "too_few_sites"
                requirements.append(
                    dict(
                        series=series,
                        rep=rep,
                        menu=key,
                        reviewed=int(mask.sum()),
                        benchmark_state=task.state,
                        state=state,
                        short_districts="|".join(np.asarray(c.d.names)[short]),
                        maximum_at_floor=v,
                        site_columns=sites,
                    )
                )
        print(series, len(samples), len(requirements), flush=True)
    df = pd.DataFrame(requirements)
    comparison = (
        pd.read_csv(RESULT / "continuity.csv")
        .query("condition=='plus_counts'")
        .set_index(["rep", "menu"])
        .sort_index()
    )
    matched = df.query("series=='matched'").set_index(["rep", "menu"]).sort_index()
    assert (matched.state == comparison.state).all()
    np.testing.assert_allclose(
        matched.maximum_at_floor, comparison.maximum_at_floor, atol=TOL, rtol=0, equal_nan=True
    )
    assert not ((df.state == "joint") & (df.benchmark_state != "joint")).any()
    save(pd.DataFrame(samples), "address_changes")
    save(df, "district_promises")
    print(df.groupby(["series", "menu", "state"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    run()
