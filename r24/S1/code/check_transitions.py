"""Independent union and component checks for both candidate designs."""

from collections import defaultdict
import numpy as np
import pandas as pd
from joint_inputs import access, draws, ids, OUT, EPS, source
from independent import components, profile, value_at, K, close
from check_joint import permit


def run():
    people, three, meals, near = access("720", 0)
    diffs = pd.read_csv(OUT / "address_changes.csv").set_index(["series", "rep"]).sort_index()
    obligations = (
        pd.read_csv(OUT / "district_promises.csv", keep_default_na=False)
        .set_index(["series", "rep", "menu"])
        .sort_index()
    )
    tests = pd.read_csv(OUT / "extensions.csv").set_index(["series", "rep", "menu"]).sort_index()
    assert len(diffs) == 400 and len(obligations) == 1600
    names = sorted(source("targets").district)
    verified = 0
    for series, code in [("matched", "720"), ("pooled_matched", "pooled")]:
        records = (
            pd.read_csv(OUT / ("districts_" + code + ".csv"))
            .query("rule=='inventory'")
            .set_index(["rep", "region"])
            .sort_index()
        )
        for rep, pool in enumerate(draws(code), 1):
            changes = diffs.loc[(series, rep)]
            A = set().union(
                *(s & pool for j, s in enumerate(near) if not three[j] or meals[j] <= pool)
            )
            assert len(A) == changes.reviewed
            air = np.zeros(566)
            geo = np.zeros((7, 566))
            den = np.zeros(7)
            links = defaultdict(float)
            for _, d, w, foot, straight in people:
                if foot <= pool:
                    den[d] += w
                    for col in straight:
                        geo[d, col] += w
                        air[col] += w
                    if foot:
                        links[d, tuple(sorted(foot))] += w
            prior = records.loc[rep].loc[names].reference.to_numpy()
            local, shared, _ = components(links)
            opts = permit(pool, air, geo, near, len(A))
            g, a = opts["grouped"], opts["addresses"]
            active = set().union(*(set(s) for d, s in links))
            assert len(g - a) == len(a - g) == changes.swaps
            assert len((g - a) & active) == changes.grouped_only_active
            assert len((a - g) & active) == changes.individual_only_active
            x = defaultdict(float)

            def reach(L):
                totals = np.zeros(7)
                for (d, sites), w in links.items():
                    if not L.isdisjoint(sites):
                        totals[d] += w
                return totals

            for (d, s), w in links.items():
                i, j = not g.isdisjoint(s), not a.isdisjoint(s)
                x[i, j] += w
                if len(s) == 1:
                    x[i, j, "sole"] += w
            close(
                [
                    x[True, False],
                    x[False, True],
                    x[True, True],
                    x[False, False],
                    x[True, False, "sole"],
                    x[False, True, "sole"],
                ],
                [
                    changes.grouped_only_Z,
                    changes.individual_only_Z,
                    changes.shared_Z,
                    changes.neither_Z,
                    changes.grouped_only_sole_Z,
                    changes.individual_only_sole_Z,
                ],
            )
            for key, L in opts.items():
                row = obligations.loc[(series, rep, key)]
                task = tests.loc[(series, rep, key)]
                assert row.reviewed == len(L) and row.benchmark_state == task.state
                req = np.maximum(prior, task.required_rate * den / 100)
                shortage = reach(L) + EPS < req
                best = value_at(*profile(local, shared, L), req)
                assert row.short_districts == "|".join(np.array(names)[shortage])
                if not np.isfinite(best):
                    assert not row.site_columns and not row.maximum_at_floor
                    assert row.state == ("out_of_reach" if shortage.any() else "too_few_sites")
                else:
                    choice = ids(row.site_columns)
                    assert choice <= L and len(choice) <= K and (reach(choice) + EPS >= req).all()
                    close(best, reach(choice).sum())
                    close(best, float(row.maximum_at_floor))
                    assert row.state == (
                        "joint" if best + EPS >= task.required_total else "insufficient_total"
                    )
                verified += 1
        print(series, verified, flush=True)
    print("Verified 400 address transitions and 1600 district commitment tests")


if __name__ == "__main__":
    run()
