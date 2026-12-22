"""Reconstruct the sequential exercise without the siting solver.
Independently check every next-address decision and both sides of each stopping point.
"""

import argparse
from collections import defaultdict
import time
import numpy as np
import pandas as pd
from independent import (
    BASE,
    K,
    read,
    array,
    inputs,
    shortlist,
    draws,
    components,
    profile,
    costs,
    value_at,
    close,
)


def station_inputs():
    source = read("data/targets")
    tags = {name: j for j, name in enumerate(source.district)}
    origins = read("data/stations")
    order = read("data/areas").set_index("circle").district.map(tags)
    k = {name: j for j, name in enumerate(order.index)}
    three = origins.groupby("circle")[["care", "day", "park"]].max().min(axis=1).loc[order.index]
    # The dummy index -1 is always outside the candidate catalogue.
    meal = [{-1} if v else set() for v in origins.groupby("circle").meal.max().loc[order.index]]
    eligible = [
        (k[r.circle], order[r.circle], r.weight, array(r.foot), array(r.air))
        for r in origins.itertuples()
        if r.care + r.day + r.park + r.meal == 0
    ]
    buffers = read("data/stations_buffers").set_index("circle").loc[order.index]
    return (
        tags,
        source.meal_site_target.to_numpy(),
        three.values,
        meal,
        eligible,
        [set(array(v)) for v in buffers.candidates],
    )


def scenarios(n):
    register = inputs()
    for rep, cols in draws(n):
        yield "720", rep, register, cols
    rng = np.random.default_rng(20261214)
    for rep in range(1, n + 1):
        yield "pooled", rep, register, set(rng.choice(566, 284, replace=False).tolist())
    yield "stations", 0, station_inputs(), set(range(291))


def audit(n):
    previous = {
        d: read("results/districts_" + d)
        .query("rule=='inventory'")
        .set_index(["rep", "region"])
        .sort_index()
        for d in ["720", "pooled", "stations"]
    }
    results = pd.read_csv(
        BASE / "results/sequential.csv", dtype={"design": str}, keep_default_na=False
    )
    terminal = pd.read_csv(BASE / "results/revisions.csv", dtype={"design": str})
    final = terminal.set_index(["design", "rep", "rule", "policy"]).sort_index()
    assert len(final) == len(results) and final.index.is_unique
    idx = results.set_index(["design", "rep"]).sort_index()
    start = time.monotonic()
    runs = steps = 0
    for tag, rep, source, pool in scenarios(n):
        sheets, _, homes = shortlist(source, pool)
        parts, shared, _ = components(homes)
        required = previous[tag].loc[rep].loc[list(source[0]), "reference"].to_numpy(dtype=float)
        cases = idx.loc[(tag, rep), :]
        assert len(cases) == 6
        # Include even homes with an empty eventual walking set.
        by_site = defaultdict(list)
        total = defaultdict(float)
        owners = []
        for _, dist, weight, foot, air in source[4]:
            if not pool.issuperset(foot):
                continue
            i = len(owners)
            available = tuple(j for j in air if j in pool)
            owners.append((dist, weight, available))
            for j in foot:
                by_site[j].append(i)
            for j in available:
                total[j] += weight
        for row in cases.itertuples():
            ordered = array(row.extra_review_order)
            allowed = set(sheets[row.rule])
            assert len(ordered) == row.to_joint and len(allowed) == row.reviewed
            assert allowed.isdisjoint(ordered) and pool.issuperset(ordered)
            reached = set()
            covered = np.zeros(7)

            def reveal(j):
                for i in by_site[j]:
                    if i not in reached:
                        h, weight, _ = owners[i]
                        covered[h] += weight
                        reached.add(i)

            for j in sorted(allowed):
                reveal(j)
            for count, j in enumerate(ordered):
                below = covered + 2.0e-5 < required
                assert below.any() == (count < row.to_ceiling)
                score = total
                if below.any() and row.policy == "deficits":
                    score = defaultdict(float)
                    for i, (h, w, nearby) in enumerate(owners):
                        if below[h] and i not in reached:
                            for k in nearby:
                                score[k] += w
                expect = min(pool - allowed, key=lambda k: (-score[k], k))
                assert expect == j, (tag, rep, row.rule, row.policy, count, expect, j)
                allowed.add(j)
                reveal(j)
                steps += 1
            assert (covered + 2.0e-5 >= required).all()
            curves = profile(parts, shared, allowed)
            assert costs(*curves, required)[1].min() <= K
            end = final.loc[(tag, rep, row.rule, row.policy)]
            assert end.final_reviews == len(allowed) and end.to_joint == len(ordered)
            close(required.sum(), end.reference)
            close(value_at(*curves, required), end.protected_Z)
            close(end.protected_Z - required.sum(), end.protected_gain)
            matched = set(sheets[row.rule]) | set(ordered[:10])
            if len(ordered) < 10:
                more = sorted(pool - matched, key=lambda x: (-total[x], x))[: 10 - len(ordered)]
                matched.update(more)
            assert len(matched) == row.reviewed + 10
            v = value_at(*profile(parts, shared, matched), required)
            if np.isnan(v):
                assert row.to_joint > 10 and np.isnan(end.protected_at_ten)
                assert end.gain_with_fallback == 0
            else:
                assert row.to_joint <= 10
                close(v, end.protected_at_ten)
                close(v - required.sum(), end.gain_with_fallback)
            if ordered:
                assert (
                    costs(*profile(parts, shared, allowed - {ordered[-1]}), required)[1].min() > K
                )
            runs += 1
        if rep % 25 == 0:
            print(
                tag,
                rep,
                steps,
                "additions checked in",
                round(time.monotonic() - start, 2),
                "seconds",
                flush=True,
            )
    assert runs == 6 * (2 * n + 2)
    print(
        runs,
        "sequences and",
        steps,
        "individual reviews and all endpoint optima verified",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=200)
    audit(p.parse_args().reps)
