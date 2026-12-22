"""Can a single plan also protect a prior allocation? Equal-count comparisons.

The objective here is to keep as many of the priority beneficiaries of
the missing-type proposal as possible once both original benchmarks are met.
A second test also protects the earlier total in each home district.
This differs from maximising aggregate coverage with district counts fixed.
"""

import argparse
from time import monotonic
import pandas as pd
import numpy as np
from design import context, splits, data, save, RESULT, BUDGET, TOL
from extensions import menus, groups
from independent import inputs, draws, shortlist, components, profile, value_at, close


def solve(n=200):
    start = monotonic()
    specs = (
        pd.read_csv(RESULT / "joint_benchmarks.csv", dtype={"series": str})
        .query("series=='filled'")
        .set_index("rep")
    )
    refs = (
        pd.read_csv(RESULT / "matched_districts.csv")
        .query("menu=='inventory'")
        .set_index(["rep", "region"])
        .sort_index()
    )
    records = []
    d = data()
    separate = inputs()
    for (i, held), (j, pool) in zip(splits(n=n), draws(n), strict=True):
        assert i == j and pool == set(np.flatnonzero(held))
        if i == 0:
            continue
        s = specs.loc[i]
        c = context(d, held)
        h, den = groups(c)
        options = menus(c, c.cap)
        baseline, people, total = c.model.solve(BUDGET, c.ref)
        target = s.required_total
        close(s.A_total, total)
        held_seats = (c.model.a.getnnz(axis=1) == 1) & people
        assert len(np.unique(c.model.a[held_seats].indices)) == BUDGET
        prior = h @ people.astype(float)
        close(prior, refs.loc[i].loc[d.names].reference)
        idx = np.flatnonzero(held)
        original = idx[baseline]
        _, denom, homes = shortlist(separate, pool)
        close(denom, den)
        local, shared, _ = components(homes)
        for key in ["grouped", "addresses", "nominated", "open"]:
            mask = options[key]
            cohort = set(idx[mask])
            curves = profile(local, shared, cohort)
            ceiling = h @ c.model.reach(np.flatnonzero(mask)).astype(float)
            previous = None
            for condition in ["benchmarks", "plus_counts"]:
                req = s.required_rate * den / 100
                if condition == "plus_counts":
                    req = np.maximum(req, prior)
                # Independent enumeration verifies feasibility of both sets of obligations.
                best = value_at(*curves, req)
                ok = bool(np.isfinite(best) and best + TOL >= target)
                if condition == "benchmarks":
                    assert ok == s[key + "_joint"]
                if (ceiling + TOL < req).any():
                    assert not np.isfinite(best)
                    status = "out_of_reach"
                elif not np.isfinite(best):
                    status = "too_few_sites"
                else:
                    status = "joint" if ok else "insufficient_total"
                loss = realised = np.nan
                sites = ""
                if ok:
                    floors = list(zip(h, req)) + [(c.w, target)]
                    js, covered, kept = c.model.solve(
                        BUDGET, mask, score=c.w * people, floor=floors
                    )
                    assert len(js) <= BUDGET and mask[js].all()
                    realised = c.w[covered].sum()
                    assert (
                        h @ covered.astype(float) + TOL >= req
                    ).all() and realised + TOL >= target
                    loss = c.w[people & ~covered].sum()
                    close(loss, total - kept)
                    assert loss > TOL
                    sites = " ".join(map(str, idx[js]))
                    if condition == "plus_counts":
                        assert np.isfinite(previous) and previous <= loss + TOL
                previous = loss
                records.append(
                    dict(
                        rep=i,
                        menu=key,
                        condition=condition,
                        reference=total,
                        required_total=target,
                        required_rate=s.required_rate,
                        state=status,
                        maximum_at_floor=best,
                        least_loss=loss,
                        total_at_retention=realised,
                        site_columns=sites,
                    )
                )
        if i % 20 == 0:
            print(i, round(monotonic() - start, 1), flush=True)
    df = pd.DataFrame(records)
    assert len(df) == n * 8
    if n == 200:
        save(df, "continuity")
    print(
        df.groupby(["condition", "menu"])["least_loss"]
        .agg(["count", "median", "min", "max"])
        .to_string()
    )
    print(df.groupby(["condition", "menu"]).state.value_counts().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    solve(5 if p.parse_args().test else 200)
