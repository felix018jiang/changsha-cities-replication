"""Joint benchmarks across alternative candidate pools, definitions and scales.

In each design the two benchmarks refer to the best performances of
the missing-type list and the equally long priority-circle list.
The four alternative lists are scored without access to the benchmarks.
The three fixed workloads change the review count of the alternatives
only. They keep the benchmarks from the matched national register draw.
"""

import argparse
import time
import numpy as np
import pandas as pd
from design import BUDGET, TOL, RESULT, circle, data, context, reserve, top, save, splits
from equity import maximin

PP = 1e-7
SERIES = (
    "matched",
    "index_fill",
    "pooled_matched",
    "short630",
    "short540",
    "upto_one",
    "all_meal",
    "stations",
)
REVIEW = (95, 142, 190)


def menus(c, count, by_index=False):
    ranked = circle(
        c.unserved, c.near, count, last=np.zeros_like(c.score) if by_index else c.score
    )[0]
    best = np.where(c.near, c.score[None, :], -1.0).max(axis=1)
    grouped = circle(best, c.near, count, last=c.score)[0]
    addresses = top(c.score, count)
    nominated = reserve(c, count, c.d.targets)[0]
    assert all(a.sum() == count for a in [ranked, grouped, addresses, nominated])
    return dict(
        inventory=c.ref,
        circles=ranked,
        grouped=grouped,
        addresses=addresses,
        nominated=nominated,
        open=c.all,
    )


def groups(c):
    h = np.stack([c.w * (c.home == j) for j in range(7)])
    den = np.bincount(c.d.home, weights=c.z, minlength=7)
    assert (den > 0).all()
    return h, den


def bounds(c, L, h, den):
    _, opt, total = c.model.solve(BUDGET, L)
    ceiling, rate, at_rate = maximin(c.model, h, den, L, BUDGET, incumbent=opt)
    assert rate <= ceiling + PP and at_rate <= total + TOL
    return total, rate, at_rate


def meet(c, mask, weights, den, target, rate):
    req = rate * den / 100
    ceiling = weights @ c.model.reach(np.flatnonzero(mask)).astype(float)
    if np.any(ceiling + TOL < req):
        return "out_of_reach", np.nan, np.nan, ""
    try:
        js, reach, value = c.model.solve(BUDGET, mask, floor=list(zip(weights, req)))
    except RuntimeError as e:
        if "infeasible" not in str(e).lower():
            raise
        return "too_few_sites", np.nan, np.nan, ""
    assert np.all(mask[js]) and len(js) <= BUDGET
    achieved = 100 * (weights @ reach.astype(float)) / den
    assert achieved.min() + PP >= rate
    assert abs(c.w[reach].sum() - value) < TOL
    state = "joint" if value + TOL >= target else "insufficient_total"
    return state, value, achieved.min(), " ".join(map(str, np.flatnonzero(c.held)[js]))


def collect(tag, rep, c):
    M = menus(c, c.cap, tag == "index_fill")
    h, den = groups(c)
    a, pa, av = bounds(c, M["inventory"], h, den)
    b, pb, bv = bounds(c, M["circles"], h, den)
    t = max(a, b)
    r = max(pa, pb)
    flags = dict(
        higher_B_total_lower_floor=(b > a + TOL and pb + PP < pa),
        required_total=t,
        required_rate=r,
        A_total=a,
        A_rate=pa,
        B_total=b,
        B_rate=pb,
        A_at_best_rate=av,
        B_at_best_rate=bv,
    )

    def row(k, L, scenario):
        state, value, achieved, selected = meet(c, L, h, den, t, r)
        return dict(
            series=scenario,
            rep=rep,
            menu=k,
            reviewed=L.sum(),
            paired_reviews=c.cap,
            **flags,
            state=state,
            maximum_at_floor=value,
            achieved_minimum=achieved,
            site_columns=selected
        )

    rows = [row(k, L, tag) for k, L in M.items() if k not in ["inventory", "circles"]]
    assert rows[-1]["menu"] == "open"
    if rows[-1]["state"] != "joint":
        assert all(rec["state"] != "joint" for rec in rows)
    if tag == "matched" and rep:
        for n in REVIEW:
            for key, L in menus(c, n).items():
                if key in ["circles", "grouped", "addresses", "nominated"]:
                    rows.append(row(key, L, "fixed" + str(n)))
    return rows


def groups_of_draws(tag, n):
    if tag == "stations":
        yield 0, context(data("stations"))
        return
    radius = int(tag[5:]) if tag.startswith("short") else 720
    d = data(radius=radius)
    for rep, held in splits("pooled" if tag == "pooled_matched" else "stratified", n=n):
        if not rep and tag != "matched":
            continue
        yield rep, context(d, held, limit={"upto_one": 1, "all_meal": 3}.get(tag, 0))


def run(n=200):
    rows = []
    start = time.monotonic()
    for tag in SERIES:
        for rep, c in groups_of_draws(tag, n):
            rows.extend(collect(tag, rep, c))
            if rep % 50 == 0:
                print(
                    tag,
                    rep,
                    "records",
                    len(rows),
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    df = pd.DataFrame(rows)
    assert not df.duplicated(["series", "rep", "menu"]).any()
    ref = (
        pd.read_csv(RESULT / "joint_benchmarks.csv", dtype={"series": str})
        .query("series=='filled'")
        .set_index("rep")
    )
    for item in df.query("series=='matched' and rep>0").itertuples():
        v = ref.loc[item.rep]
        np.testing.assert_allclose(
            [v.required_total, v.required_rate],
            [item.required_total, item.required_rate],
            rtol=0,
            atol=1e-6,
        )
        assert item.state == v[item.menu + "_state"]
        assert item.higher_B_total_lower_floor == v.higher_B_total_lower_floor
        if np.isfinite(item.maximum_at_floor):
            assert abs(item.maximum_at_floor - v[item.menu + "_max_at_floor"]) < TOL
    if n == 200:
        assert len(df) == 8008
        save(df, "extensions")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    print(
        run(2 if p.parse_args().test else 200)
        .groupby(["series", "menu"])
        .state.value_counts()
        .unstack(fill_value=0)
        .to_string()
    )
