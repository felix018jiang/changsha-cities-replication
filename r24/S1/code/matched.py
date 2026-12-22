"""Geographic diagnostics at the common number of reviews.

Keep all 201 registered partitions. Zero is the illustration only. Each
district row describes residents, irrespective of the venue's district.
Reopen the priority-circle list to honour all seven reference counts, not
the two joint benchmarks. Record the first feasible revision and a fixed
ten additional reviews. No route to an unreviewed site enters a score.
"""

import numpy as np
import pandas as pd
from time import monotonic
from design import splits, context, data, save, RESULT, BUDGET, TOL, circle
from sequential import sequence, additional
from extensions import menus, groups
from equity import maximin


def codes(inds):
    return " ".join(map(str, inds))


def designated(c, key):
    if key == "inventory":
        return ~c.passage
    if key == "circles":
        order = c.unserved
    elif key == "grouped":
        order = np.where(c.near, c.score[None, :], -1.0).max(axis=1)
    else:
        return None
    admitted, k = circle(order, c.near, c.cap)
    return np.isin(
        np.arange(len(order)), np.argsort(-order, kind="stable")[: k + int(admitted.sum() < c.cap)]
    )


def reviews(c, B, required, rep, ref):
    h, den = groups(c)
    floors = [(w, v) for w, v in zip(h, required) if v > 0]

    def at(added):
        mask = B.copy()
        mask[added] = True
        try:
            js, reach, v = c.model.solve(BUDGET, mask, floor=floors)
        except RuntimeError as exc:
            if "infeasible" not in str(exc).lower():
                raise
            return np.nan
        assert len(js) <= BUDGET and np.all(h @ reach.astype(float) + TOL >= required)
        return v

    for policy in ["deficits", "citywide"]:
        seen, initial, tail = sequence(c, B, required, policy)
        extra = additional(c, seen, tail, floors)
        seq = np.asarray(initial + tail.tolist(), dtype=int)
        n = len(initial) + extra
        assert len(seq) == len(B) - B.sum()
        assert (n == 0) == (ref.status == "feasible")
        assert (len(initial) > 0) == (ref.status == "ceiling")
        v = at(seq[:n])
        ten = at(seq[:10])
        assert np.isfinite(v)
        assert np.isfinite(ten) == (n <= 10)
        if n > 0:
            assert not np.isfinite(at(seq[: n - 1]))
        yield dict(
            rep=rep,
            policy=policy,
            reviewed=int(B.sum()),
            status=ref.status,
            to_ceiling=len(initial),
            to_joint=n,
            extra_review_order=codes(np.flatnonzero(c.held)[seq[:n]]),
            protected_Z=v,
            protected_at_ten=ten,
            reference=required.sum(),
            gain_with_fallback=ten - required.sum() if n <= 10 else 0.0,
        )


def run():
    d = data()
    ref = pd.read_csv(RESULT / "equal_cap.csv").set_index(["rep", "rule"]).sort_index()
    dist = (
        pd.read_csv(RESULT / "districts_720.csv")
        .query("rule=='inventory'")
        .set_index(["rep", "region"])
        .sort_index()
    )
    starts = []
    counts = []
    audit = []
    start = monotonic()
    for rep, held in splits():
        c = context(d, held)
        L = menus(c, c.cap)
        h, den = groups(c)
        prev = dist.loc[rep].loc[d.names].reference.to_numpy()
        kept = np.flatnonzero(held)
        eligible = (c.z > 0) & (d.foot.getnnz(axis=1) > 0)
        home = d.g[eligible]
        assert np.array_equal(d.district[home], c.home)
        assert np.all(c.z[eligible] == c.w)
        single = c.model.a.getnnz(axis=1) == 1
        for key, mask in L.items():
            js, served, total = c.model.solve(BUDGET, mask)
            full = c.model.reach(np.flatnonzero(mask))
            active = (c.model.a.getnnz(axis=0) > 0) & mask
            coverage = h @ full.astype(float)
            proposed = h @ served.astype(float)
            if key == "inventory":
                np.testing.assert_allclose(proposed, prev, rtol=0, atol=TOL)
            if key in ["circles", "addresses", "nominated"]:
                assert abs(ref.loc[(rep, key)].maximum_Z - total) < TOL
            mark = designated(c, key)
            outside = (~mark[home]) if mark is not None else None
            value = lambda x: np.nan if mark is None else x()
            rates = 100 * coverage / den
            cap_rate, common_rate, best_at_common = maximin(
                c.model, h, den, mask, BUDGET, incumbent=served
            )
            close_tol = 1.0e-7
            assert abs(cap_rate - min(rates)) < close_tol
            summaries = dict(
                maximin_pct=common_rate,
                Z_at_maximin=best_at_common,
                rep=rep,
                menu=key,
                reviewed=int(mask.sum()),
                maximum_Z=total,
                selected_sites=codes(kept[js]),
                active_sites=int(active.sum()),
                circle_count=value(lambda: int(mark.sum())),
                share_in_circles=value(lambda: 100 * c.unserved[mark].sum() / den.sum()),
                outside_reach_pct=value(lambda: 100 * c.w[full & outside].sum() / coverage.sum()),
                outside_plan_pct=value(lambda: 100 * c.w[served & outside].sum() / total),
                sole_reachable=c.w[single & full].sum(),
                reachable=coverage.sum(),
                ceiling_pct=min(rates),
                at_total_pct=min(100 * proposed / den),
            )
            starts.append(summaries)
            for j, name in enumerate(d.names):
                useful = (c.model.a[c.home == j].getnnz(axis=0) > 0) & mask
                counts.append(
                    dict(
                        rep=rep,
                        menu=key,
                        region=name,
                        priority=den[j],
                        ceiling=coverage[j],
                        after=proposed[j],
                        reference=prev[j],
                        active_sites=int(useful.sum()),
                        active_columns=codes(kept[useful]),
                        sole_reachable=c.w[single & full & (c.home == j)].sum(),
                        circle_count=value(lambda: int(mark[d.district == j].sum())),
                        outside_circles=value(lambda: c.w[full & outside & (c.home == j)].sum()),
                    )
                )
        audit.extend(reviews(c, L["circles"], prev, rep, ref.loc[(rep, "circles")]))
        if not rep or rep % 25 == 0:
            print(rep, round(monotonic() - start, 1), flush=True)
    save(pd.DataFrame(starts), "matched_lists")
    save(pd.DataFrame(counts), "matched_districts")
    save(pd.DataFrame(audit), "matched_search")


if __name__ == "__main__":
    run()
