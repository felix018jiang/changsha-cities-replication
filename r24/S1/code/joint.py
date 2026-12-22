"""Can one selection attain both circles' better values in a paired partition?

This is an exploratory, ex post test of a conjunction. Baseline access is mapped before screening. Candidate walking links enter
only after admission, when checking the two benchmarks together.
The two benchmarks are used at final selection only.
"""

from joint_common import (
    K,
    shortlist,
    components,
    profile,
    costs,
    value_at,
    close,
    candidate_order,
    grouping,
    scenarios,
    read,
    save,
    EPS,
    PP,
)
from design import data, splits, context, circle, top, reserve
import numpy as np
import pandas as pd
import time


def assessed(stat, req, total):
    min_cost = int(costs(*stat, req)[1].min())
    val = value_at(*stat, req)
    assert (min_cost <= K) == np.isfinite(val)
    return val, bool(np.isfinite(val) and val + EPS >= total)


def trial():
    started = time.monotonic()
    eq = {
        key: read("equity_" + key).set_index(["rep", "rule"]).sort_index()
        for key in ["720", "pooled"]
    }
    cap = read("equal_cap").set_index(["rep", "rule"]).sort_index()
    source = data()
    seeds = {"720": dict(splits()), "pooled": dict(splits("pooled"))}
    records = []
    for tag, rep, input_data, pool in scenarios(200):
        if rep == 0 or tag == "stations":
            continue
        sheets, denom, homes = shortlist(input_data, pool)
        clusters, spanning, _ = components(homes)
        score, order = candidate_order(input_data, pool)
        c = context(source, seeds[tag][rep])
        assert set(np.flatnonzero(c.held)) == pool
        denom2 = np.bincount(c.d.home, weights=c.z, minlength=7)
        close(denom, denom2)
        A = eq[tag].loc[(rep, "inventory")]
        for kind in ["720", "filled"] if tag == "720" else ["pooled"]:
            B = (cap if kind == "filled" else eq[tag]).loc[(rep, "circles")]
            trade = B.maximum_Z > A.maximum_Z + EPS and B.maximin_pct + PP < A.maximin_pct
            target = max(A.maximum_Z, B.maximum_Z)
            floor = max(A.maximin_pct, B.maximin_pct)
            n = int(B.reviewed)
            assert n <= A.reviewed
            if kind == "filled":
                assert n == A.reviewed
            dr = set(order[:n])
            grouped = grouping(input_data, pool, score, n)
            near_scores = np.where(c.near, c.score[None, :], -1.0).max(axis=1)
            group2 = circle(near_scores, c.near, n, last=c.score)[0]
            original_indices = np.flatnonzero(c.held)
            assert dr == set(original_indices[top(c.score, n)])
            assert grouped == set(original_indices[group2])
            nominated = reserve(c, n, c.d.targets)[0]
            if kind != "filled":
                assert sheets["nominated"] == set(original_indices[nominated])
            lists = dict(
                addresses=dr, grouped=grouped, nominated=set(original_indices[nominated]), open=pool
            )
            req = floor * denom / 100
            wgt = np.array([c.w * (c.home == j) for j in range(7)])
            floors = [(w, r) for w, r in zip(wgt, req)]
            rec = dict(
                series=kind,
                rep=rep,
                n_A=int(A.reviewed),
                n_B=n,
                higher_B_total_lower_floor=trade,
                required_total=target,
                required_rate=floor,
                A_total=A.maximum_Z,
                A_rate=A.maximin_pct,
                B_total=B.maximum_Z,
                B_rate=B.maximin_pct,
            )
            for name, s in lists.items():
                assert len(s) == (284 if name == "open" else n)
                stat = profile(clusters, spanning, s)
                value, ok = assessed(stat, req, target)
                rec[name + "_max_at_floor"] = value
                rec[name + "_joint"] = ok
                # Check all finite values with HiGHS and all misses against reach ceilings,
                # or a second feasibility search if the ceiling alone is inconclusive.
                allowed = np.isin(original_indices, list(s))
                cover = c.model.reach(np.flatnonzero(allowed))
                ceiling = wgt @ cover.astype(float)
                below = (ceiling + EPS < req).any()
                if below:
                    assert np.isnan(value) and not ok
                    rec[name + "_state"] = "out_of_reach"
                elif np.isnan(value):
                    try:
                        c.model.solve(K, allowed, floor=floors)
                    except RuntimeError as err:
                        if "infeasible" not in str(err).lower():
                            raise
                    else:
                        raise AssertionError((kind, rep, name))
                    rec[name + "_state"] = "too_few_sites"
                else:
                    places, reach, v = c.model.solve(K, allowed, floor=floors)
                    close(v, value)
                    assert len(places) <= K
                    chosen = set(original_indices[places])
                    assert chosen <= s
                    by_area = np.zeros(7)
                    for (j, where), weight in homes.items():
                        if not chosen.isdisjoint(where):
                            by_area[j] += weight
                    close(by_area.sum(), v)
                    assert (100 * by_area / denom).min() >= floor - PP
                    assert bool(by_area.sum() + EPS >= target) == ok
                    rec[name + "_state"] = "joint" if ok else "insufficient_total"
                    rec[name + "_site_columns"] = " ".join(map(str, sorted(chosen)))
                    rec[name + "_achieved_rate"] = (100 * by_area / denom).min()
            assert rec["open_joint"] or not any(rec[k + "_joint"] for k in lists)
            records.append(rec)
        if rep % 50 == 0:
            print(tag, rep, round(time.monotonic() - started, 2), flush=True)
    d = save(records, "joint_benchmarks")
    assert len(d) == 600
    for tag, b in d.groupby("series"):
        for t in (b, b[b.higher_B_total_lower_floor]):
            print(
                tag,
                len(t),
                "attain both",
                t[[c for c in t if c.endswith("_joint")]].sum().to_dict(),
            )
            print("direct obstacles", t.addresses_state.value_counts().to_dict())
            print(pd.crosstab(t.addresses_joint, t.grouped_joint))
            print("open misses", t.open_state.value_counts().to_dict())


if __name__ == "__main__":
    trial()
