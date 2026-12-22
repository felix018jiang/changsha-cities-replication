"""Reproduce shortlist comparisons from anonymous, grouped profiles."""

import argparse
import time
import numpy as np
import pandas as pd
from choice import Cover
from design import (
    BUDGET,
    TOL,
    circle,
    context,
    data,
    options,
    reserve,
    save,
    splits,
    test_protection,
    top,
)


def evaluate(c, scheme, rep, extended):
    x, k, initial = options(c)
    model = c.model
    n = int(x["circles"].sum())
    _, ref, base = model.solve(BUDGET, x["inventory"])
    # Other potential meal beneficiaries cannot change the protected priority set
    # when no equally good plan reaches any additional priority profile.
    _, _, alt = model.solve(BUDGET, x["inventory"], score=c.w * ~ref, floor=(c.w, base))
    if alt > TOL:
        entire = Cover(c.incidence, c.zloc)
        _, refm, total = entire.solve(BUDGET, c.ref, score=c.mloc, floor=(c.zloc, base))
        ref = refm[c.zloc > 0]
        _, _, alt = entire.solve(
            BUDGET, c.ref, score=c.zloc * ~refm, floor=[(c.zloc, base), (c.mloc, total)]
        )
    assert alt < TOL
    rows = []
    districts = []
    _, _, best = model.solve(BUDGET)
    one_option = model.a.getnnz(axis=1) == 1
    forced = len(np.unique(model.a[ref & one_option].indices))
    for key, allow in x.items():
        _, y, v = model.solve(BUDGET, allow)
        if key == "inventory":
            y = ref
        else:
            _, y, _ = model.solve(BUDGET, allow, score=c.w * ref, floor=(c.w, v))
        assert abs(v - c.w[y].sum()) < TOL
        add = c.w * (y & ~ref)
        loss = c.w * (ref & ~y)
        assert abs((v - base) - (add.sum() - loss.sum())) < TOL
        if key == "inventory":
            f = dict(
                unreachable=0,
                shortfall_people=0.0,
                status="feasible",
                protected_Z=base,
                protected_loss=0.0,
            )
        else:
            f = test_protection(c, allow, ref, opt=y, retain=(extended and key == "open"))
        row = dict(
            design=scheme,
            rep=rep,
            radius=c.d.radius,
            rule=key,
            cap=c.cap,
            reviewed=int(allow.sum()),
            circle_count=(
                k
                if key == "circles"
                else (int((~c.passage).sum()) if key == "inventory" else np.nan)
            ),
            nominations=initial if key == "nominated" else np.nan,
            priority=c.z.sum(),
            reachable=c.w.sum(),
            reference=base,
            maximum_Z=v,
            gap_pct=100 * (best - v) / best,
            gained=add.sum(),
            forgone=loss.sum(),
            net=v - base,
            mandatory=forced,
            **f
        )
        if extended and key in ("circles", "addresses", "nominated"):
            loose = test_protection(c, allow, ref, level=0.9, opt=y)
            row["status_90"] = loose["status"]
            row["protected_90"] = loose["protected_Z"]
        rows.append(row)
        if extended:
            alt = 0.0
            if key != "inventory":
                _, _, alt = model.solve(
                    BUDGET, allow, score=c.w * ~y, floor=[(c.w, v), (c.w * ref, c.w[y & ref].sum())]
                )
            ceiling = model.reach(np.flatnonzero(allow))
            for j, region in enumerate(c.d.names):
                a = c.home == j
                districts.append(
                    dict(
                        design=scheme,
                        rep=rep,
                        rule=key,
                        region=region,
                        priority=c.z[c.d.home == j].sum(),
                        reachable=c.w[a].sum(),
                        reference=c.w[ref & a].sum(),
                        after=c.w[y & a].sum(),
                        gained=add[a].sum(),
                        forgone=loss[a].sum(),
                        ceiling=c.w[ceiling & a].sum(),
                        alternative_weight=alt,
                    )
                )
    return rows, districts


def budget_tests(c, rep):
    """Same absolute number reviewed. Each final partial circle uses the same site score."""
    out = []
    model = c.model
    _, _, best = model.solve(BUDGET)
    b = int(options(c)[0]["circles"].sum())
    score = np.where(c.near, c.score[None, :], -1.0).max(axis=1)
    for n in [95, 142, 190, b]:
        if n == b and len(out) == 15:
            setting = "matched"
        else:
            setting = "fixed"
        batch, _ = circle(score, c.near, n, last=c.score)
        byneed, _ = circle(c.unserved, c.near, n, last=c.score)
        bymeal, _ = circle(c.mealgap, c.near, n, last=c.score)
        address = top(c.score, n)
        regional, _ = reserve(c, n, c.d.targets)
        _, ref, mval = model.solve(BUDGET, bymeal)
        _, _, extra = model.solve(BUDGET, bymeal, score=c.w * ~ref, floor=(c.w, mval))
        for rule, a in [
            ("meal", bymeal),
            ("circles", byneed),
            ("bundled", batch),
            ("addresses", address),
            ("nominated", regional),
        ]:
            assert int(a.sum()) == n
            _, y, v = model.solve(BUDGET, a)
            protection = {}
            if setting == "matched":
                if extra > TOL:
                    raise ValueError(("tied meal reference", rep, extra))
                protection = test_protection(c, a, ref, opt=y)
            out.append(
                dict(
                    rep=rep,
                    budget=setting,
                    reviewed=n,
                    rule=rule,
                    maximum_Z=v,
                    gap_pct=100 * (1 - v / best),
                    meal_reference=mval,
                    **protection
                )
            )
    return out


def objectives(c, rep):
    m = Cover(c.incidence, c.zloc)
    opts, _, _ = options(c)
    output = []
    for key, var in [("meal", c.mealgap), ("population", c.pop)]:
        opts[key] = circle(var, c.near, c.cap)[0]
    opts["site_meal"] = top(c.elder, opts["circles"].sum())
    vmax = m.solve(BUDGET)[2]
    tmax = m.solve(BUDGET, score=c.mloc)[2]
    for rule, eligible in opts.items():
        _, _, v = m.solve(BUDGET, eligible)
        _, _, t = m.solve(BUDGET, eligible, score=c.mloc)
        output.append(
            dict(
                rep=rep,
                rule=rule,
                reviewed=sum(eligible),
                maximum_Z=v,
                maximum_M=t,
                gap_Z_pct=100 * (1 - v / vmax),
                gap_M_pct=100 * (1 - t / tmax),
            )
        )
    return output


def run(job, reps):
    start = time.monotonic()
    r = int(job) if job.isdigit() else 720
    scheme = "pooled" if job == "pooled" else "stratified"
    d = data("stations" if job == "stations" else "registry", r)
    iterations = [(0, None)] if job == "stations" else splits(scheme, n=reps)
    records = []
    rows = []
    for rep, held in iterations:
        c = context(d, held)
        if job == "budgets":
            rec = budget_tests(c, rep)
        elif job == "objectives":
            rec = objectives(c, rep)
        else:
            rec, regions = evaluate(c, job, rep, job in ("720", "stations", "pooled"))
            rows.extend(regions)
        records.extend(rec)
        if rep % 20 == 0:
            print(job, rep, "elapsed", round(time.monotonic() - start, 1), flush=True)
    suffix = "" if reps == 200 or job == "stations" else "_test"
    save(pd.DataFrame(records), job + suffix)
    if rows:
        save(pd.DataFrame(rows), "districts_" + job + suffix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "job", choices=["720", "630", "540", "stations", "pooled", "objectives", "budgets"]
    )
    parser.add_argument("--reps", type=int, default=200)
    opt = parser.parse_args()
    run(opt.job, opt.reps)
