"""Independently verify equal-count lists, geographic opportunity and search order.

Uses the CSVs and connected-component enumeration, without the MILP solver.
"""

from collections import defaultdict
import numpy as np
import pandas as pd
from independent import (
    K,
    read,
    inputs,
    draws,
    shortlist,
    components,
    profile,
    costs,
    value_at,
    close,
)
from check_joint import permit
from check_repair import fill_last
from joint_inputs import ids, EPS


def audit():
    s = inputs()
    names = list(s[0])
    geo = read("results/matched_districts").set_index(["rep", "menu", "region"]).sort_index()
    figures = read("results/matched_lists").set_index(["rep", "menu"]).sort_index()
    seq = read("results/matched_search").set_index(["rep", "policy"]).sort_index()
    assert list(map(len, [geo, figures, seq])) == [8442, 1206, 402]
    for d, keys in [
        (geo, ["circle_count", "outside_circles"]),
        (figures, ["circle_count", "share_in_circles", "outside_reach_pct", "outside_plan_pct"]),
    ]:
        for k in keys:
            d[k] = pd.to_numeric(d[k])
    registered = read("data/areas").set_index("circle").district.to_list()
    reviews = 0
    for rep, pool in draws(200):
        base, den, homes = shortlist(s, pool)
        local, shared, _ = components(homes)
        n = len(base["inventory"])
        history = []
        air = np.zeros(566)
        tot = np.zeros((7, 566))
        byarea = np.zeros(400)
        for j, h, w, foot, cand in s[4]:
            if set(foot) <= pool:
                byarea[j] += w
                history.append((j, h, w, set(foot), set(cand) & pool))
                for a in cand:
                    air[a] += w
                    tot[h, a] += w
        expected = permit(pool, air, tot, s[-1], n)
        expected.update(inventory=base["inventory"], circles=fill_last(s, pool, base))
        for key, choices in expected.items():
            g = geo.loc[(rep, key)].loc[names]
            row = figures.loc[(rep, key)]
            sites = ids(row.selected_sites)
            assert sites <= choices and len(sites) <= K
            assert len(choices) == row.reviewed
            stats = profile(local, shared, choices)
            close(row.maximum_Z, value_at(*stats, np.zeros(7)))
            close(row.Z_at_maximin, value_at(*stats, den * row.maximin_pct / 100))
            assert costs(*stats, den * (row.maximin_pct + 1.0e-7) / 100)[1].min() > K
            reached = np.zeros(7)
            union = np.zeros(7)
            sole = np.zeros(7)
            outsider = np.zeros(7)
            excluded = 0.0
            active = [set() for _ in names]
            marked = None
            if key == "inventory":
                marked = {i for i, a in enumerate(s[2]) if not a or s[3][i] <= pool}
            if key in ("circles", "grouped"):
                score = (
                    byarea
                    if key == "circles"
                    else [max((air[j] for j in u & pool), default=-1.0) for u in s[-1]]
                )
                order = sorted(range(400), key=lambda i: (-score[i], i))
                marked = set()
                seen = set()
                for i in order:
                    add = (s[-1][i] & pool) - seen
                    if len(seen) == n and add:
                        break
                    marked.add(i)
                    if len(seen) + len(add) > n:
                        seen.update(sorted(add, key=lambda j: (-air[j], j))[: n - len(seen)])
                        break
                    seen.update(add)
                assert choices == seen
            for i, h, w, foot, cand in history:
                active[h] |= foot & choices
                if foot & choices:
                    union[h] += w
                    if len(foot) == 1:
                        sole[h] += w
                    if marked is not None and i not in marked:
                        outsider[h] += w
                if foot & sites:
                    reached[h] += w
                    if marked is not None and i not in marked:
                        excluded += w
            close(g.after, reached)
            close(g.priority, den)
            close(g.ceiling, union)
            close(g.sole_reachable, sole)
            close(row.reachable, union.sum())
            close(row.maximum_Z, reached.sum())
            close(row.sole_reachable, sole.sum())
            close(row.ceiling_pct, (100 * union / den).min())
            if marked is not None:
                assert len(marked) == int(row.circle_count)
                close(row.share_in_circles, 100 * byarea[list(marked)].sum() / den.sum())
                close(row.outside_reach_pct, 100 * outsider.sum() / union.sum())
                close(row.outside_plan_pct, 100 * excluded / reached.sum())
                close(g.outside_circles, outsider)
                close(
                    g.circle_count, [sum(registered[i] == name for i in marked) for name in names]
                )
            assert len(set.union(*active)) == row.active_sites
            assert all(ids(code) == u for code, u in zip(g.active_columns, active))
            if key == "inventory":
                close(g.reference, reached)
        ref = geo.loc[(rep, "inventory")].loc[names].reference.to_numpy()
        for policy in ("deficits", "citywide"):
            a = seq.loc[(rep, policy)]
            close(a.reference, ref.sum())
            order = list(map(int, a.extra_review_order.split()))
            search = set(expected["circles"])
            assert n == a.reviewed and len(order) == a.to_joint
            for i, record in enumerate(order):
                score = np.zeros(566)
                bg = np.zeros(7)
                for _, h, w, foot, _ in history:
                    if foot & search:
                        bg[h] += w
                below = bg + EPS < ref
                assert below.any() == (i < a.to_ceiling)
                if policy == "deficits" and below.any():
                    for _, h, w, foot, candidates in history:
                        if below[h] and not foot & search:
                            for v in candidates:
                                score[v] += w
                else:
                    score = air
                next_site = min(pool - search, key=lambda x: (-score[x], x))
                assert record == next_site
                search.add(record)
                reviews += 1
            if order:
                prior = profile(local, shared, search - {order[-1]})
                assert costs(*prior, ref)[1].min() > K
            close(value_at(*profile(local, shared, search), ref), a.protected_Z)
            ten = expected["circles"] | set(order[:10])
            ten.update(sorted(pool - ten, key=lambda j: (-air[j], j))[: n + 10 - len(ten)])
            assert len(ten) == n + 10
            v = value_at(*profile(local, shared, ten), ref)
            if np.isnan(v):
                assert len(order) > 10 and a.protected_at_ten == ""
            else:
                close(v, float(a.protected_at_ten))
                assert len(order) <= 10
            close(a.gain_with_fallback, v - ref.sum() if np.isfinite(v) else 0.0)
        if rep % 50 == 0:
            print(rep, reviews, flush=True)
    print("Verified 1206 lists, 8442 district rows, 402 searches and", reviews, "ordered additions")


if __name__ == "__main__":
    audit()
