"""Ex post challenge to joint feasibility. Hold the total target and lists fixed.
Vary the particular district obligations, never the residents in the total.
For each of 200 equal-length draws, try the paired floor and fixed 1% and 2%.
Remove each jurisdiction's floor in turn. A zero paired floor is allowed.
"""

import time
from joint_common import (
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
    OUT,
    K,
)
import pandas as pd
import numpy as np
from design import data, splits, context, reserve
from check_joint import permit
from joint_inputs import access, draws


def stress():
    started = time.monotonic()
    base = (
        pd.read_csv(OUT / "joint_benchmarks.csv", dtype={"series": str})
        .query('series=="filled"')
        .set_index("rep")
    )
    assert len(base) == 200 and (base.n_A == base.n_B).all()
    src = data()
    seed = dict(splits())
    profiles, _, _, near = access("720", 0)
    renewed = iter(draws("filled"))
    records = []
    counts = dict(cached=0, solved=0, unreachable=0)
    for tag, rep, frozen, pool in scenarios(200):
        if not rep or tag != "720":
            continue
        assert pool == next(renewed)
        names = list(frozen[0])
        menus, den, homes = shortlist(frozen, pool)
        d = base.loc[rep]
        n = int(d.n_A)
        assert len(menus["inventory"]) == n
        c = context(src, seed[rep])
        idx = np.flatnonzero(c.held)
        assert set(idx) == pool
        air, order = candidate_order(frozen, pool)
        reg = np.zeros((7, 566))
        for _, k, w, foot, reach in profiles:
            if foot <= pool:
                for j in reach:
                    reg[k, j] += w
        close(air, reg.sum(axis=0))
        options = permit(pool, air, reg, near, n)
        assert options["nominated"] == set(idx[reserve(c, n, c.d.targets)[0]])
        assert options["grouped"] == grouping(frozen, pool, air, n)
        assert options["addresses"] == set(order[:n])
        assert options["open"] == pool
        target = d.required_total
        local, cross, _ = components(homes)
        weights = np.array([c.w * (c.home == j) for j in range(7)])
        assert (den > 0).all()
        for name, L in options.items():
            allowed = np.isin(idx, list(L))
            stats = profile(local, cross, L)
            total = value_at(*stats, np.zeros(7))
            assert np.isfinite(total)
            ceiling = np.zeros(7)
            for (zone, sites), w in homes.items():
                if not L.isdisjoint(sites):
                    ceiling[zone] += w
            close(ceiling, weights @ c.model.reach(np.flatnonzero(allowed)).astype(float))
            cache = {}

            def solve(req):
                key = tuple(req)
                if key in cache:
                    counts["cached"] += 1
                    return cache[key]
                value = value_at(*stats, req)
                possible = bool(np.isfinite(value))
                assert possible == (costs(*stats, req)[1].min() <= K)
                if np.any(ceiling + EPS < req):
                    assert not possible
                    counts["unreachable"] += 1
                else:
                    # Compare the DP to one optimisation on the original walking links.
                    counts["solved"] += 1
                    try:
                        places, reach, v = c.model.solve(K, allowed, floor=list(zip(weights, req)))
                    except RuntimeError as err:
                        if "infeasible" not in str(err).lower():
                            raise
                        assert not possible
                    else:
                        close(v, value)
                        chosen = set(idx[places])
                        assert len(chosen) <= K and chosen <= L
                        area = np.zeros(7)
                        for (zone, sites), w in homes.items():
                            if not chosen.isdisjoint(sites):
                                area[zone] += w
                        assert (area + EPS >= req).all()
                        close(area.sum(), v)
                cache[key] = value
                return value

            close(solve(np.zeros(7)), total)
            for spec, pct in [("paired", d.required_rate), ("one", 1.0), ("two", 2.0)]:
                intact = None
                for omit in ["none"] + names:
                    req = den * pct / 100
                    if omit != "none":
                        req[names.index(omit)] = 0.0
                    val = solve(req)
                    can_total = bool(total + EPS >= target)
                    can_floor = bool(np.isfinite(val))
                    can_joint = bool(can_floor and val + EPS >= target)
                    if can_floor:
                        assert val <= total + EPS
                    if omit == "none":
                        intact = val
                        if spec == "paired":
                            assert can_joint == d[name + "_joint"]
                            if can_floor:
                                close(val, d[name + "_max_at_floor"])
                            else:
                                assert pd.isna(d[name + "_max_at_floor"])
                    elif np.isfinite(intact):
                        assert val + EPS >= intact
                    if can_joint:
                        assert can_total and can_floor
                        status = "joint"
                    elif can_total and can_floor:
                        status = "conflict"
                    elif can_total:
                        status = "floor_fails"
                    elif can_floor:
                        status = "total_fails"
                    else:
                        status = "both_fail"
                    records.append(
                        dict(
                            rep=rep,
                            menu=name,
                            reviewed=len(L),
                            threshold=spec,
                            omitted=omit,
                            trade=bool(d.higher_B_total_lower_floor),
                            required_total=target,
                            required_rate=pct,
                            maximum_total=total,
                            maximum_at_floor=val,
                            can_total=can_total,
                            can_floor=can_floor,
                            can_joint=can_joint,
                            status=status,
                        )
                    )
        if rep % 40 == 0:
            print(rep, counts, round(time.monotonic() - started, 1), flush=True)
    assert len(records) == 200 * 4 * 3 * 8
    frame = save(records, "stress_detail")
    summaries = []
    for scope, t in [("all", frame), ("trade", frame[frame.trade])]:
        for (k, o, r), q in t.groupby(["threshold", "omitted", "menu"]):
            assert len(q) == (200 if scope == "all" else 136)
            a = q.status.value_counts()
            summaries.append(
                dict(
                    scope=scope,
                    threshold=k,
                    omitted=o,
                    menu=r,
                    pairs=len(q),
                    **{
                        s: int(a.get(s, 0))
                        for s in ["joint", "conflict", "floor_fails", "total_fails", "both_fail"]
                    }
                )
            )
    result = save(summaries, "stress_summary")
    print(
        result.query('omitted=="none" and (scope=="all" or threshold=="paired")').to_string(
            index=False
        )
    )
    print(result.query('scope=="all" and omitted=="Furong"').to_string(index=False))
    print(counts, round(time.monotonic() - started, 1))


if __name__ == "__main__":
    stress()
