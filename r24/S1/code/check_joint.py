"""Independent audit of 600 paired targets and 2,400 candidate lists.

Reconstruct group ranking, nominations, sites and union reach from the input
tables. Check directly that a listed witness attains both absolute targets
or the union of admitted catchments misses a target. Other failure types
use the optimisation and enumeration certificates supplied by joint.py.
"""

from joint_inputs import access, source, draws, ids, OUT, read, EPS, PP

from collections import Counter
import numpy as np
import pandas as pd


def permit(pool, air, geo, near, n):
    order = lambda s, v: sorted(s, key=lambda j: (-v[j], j))
    ads = order(pool, air)[:n]
    grouped = set()
    blocks = [j & pool for j in near]
    for k in sorted(
        range(len(near)), key=lambda k: (-max((air[j] for j in blocks[k]), default=-1.0), k)
    ):
        remain = n - len(grouped)
        grouped.update(order(blocks[k] - grouped, air)[:remain])
        if len(grouped) == n:
            break
    goals = source("targets").sort_values("district").meal_site_target.to_list()
    q = [divmod(g * n, sum(goals)) for g in goals]
    seats = [j for j, t in q]
    leftover = n - sum(seats)
    for j in sorted(range(7), key=lambda j: (-q[j][1], j))[:leftover]:
        seats[j] += 1
    reservations = set()
    for j, b in enumerate(seats):
        reservations.update(order([w for w in pool if geo[j, w] > 0], geo[j])[:b])
    reservations.update(order(pool - reservations, air)[: n - len(reservations)])
    assert len(reservations) == len(grouped) == len(ads) == n
    return {"addresses": set(ads), "nominated": reservations, "grouped": grouped, "open": pool}


def main():
    sources = read("equity_720").set_index(["rep", "rule"]).sort_index()
    pooled = read("equity_pooled").set_index(["rep", "rule"]).sort_index()
    filled = read("equal_cap").set_index(["rep", "rule"]).sort_index()
    joint = pd.read_csv(OUT / "joint_benchmarks.csv", dtype={"series": str})
    profiles, three, meals, near = access("720", 0)
    stats = []
    methods = ["grouped", "addresses", "nominated", "open"]
    counts = Counter()
    for series in ["720", "filled", "pooled"]:
        records = joint[joint.series.eq(series)].sort_values("rep")
        assert list(records.rep) == list(range(1, 201))
        for event, pool in zip(records.itertuples(), draws(series), strict=True):
            rep = event.rep
            f = pooled if series == "pooled" else sources
            x = f.loc[(rep, "inventory")]
            y = (filled if series == "filled" else f).loc[(rep, "circles")]
            assert (
                bool(x.maximum_Z + EPS < y.maximum_Z and x.maximin_pct > y.maximin_pct + PP)
                == event.higher_B_total_lower_floor
            )
            total = max(x.maximum_Z, y.maximum_Z)
            floor = max(x.maximin_pct, y.maximin_pct)
            assert abs(total - event.required_total) < EPS and abs(floor - event.required_rate) < PP
            avail = set().union(
                *(v & pool for j, v in enumerate(near) if not three[j] or meals[j] <= pool)
            )
            assert len(avail) == x.reviewed and y.reviewed == event.n_B
            if series == "filled":
                assert x.reviewed == y.reviewed
            area = np.zeros(400)
            den = np.zeros(7)
            geo = np.zeros((7, 566))
            air = np.zeros(566)
            active = []
            for j, k, pop, walk, cand in profiles:
                if pool.issuperset(walk):
                    den[k] += pop
                    area[j] += pop
                    if walk:
                        active.append((k, pop, walk))
                    for col in cand:
                        geo[k, col] += pop
                        air[col] += pop
            menus = permit(pool, air, geo, near, int(y.reviewed))

            def results(mask):
                district = np.zeros(7)
                for j, w, walk in active:
                    if not mask.isdisjoint(walk):
                        district[j] += w
                return district.sum(), 100 * min(district / den)

            for name, L in menus.items():
                state = getattr(event, name + "_state")
                if state == "out_of_reach":
                    assert results(L)[1] < floor - PP
                elif state in ("joint", "insufficient_total"):
                    chosen = ids(getattr(event, name + "_site_columns"))
                    assert chosen <= L and len(chosen) <= 46
                    t, p = results(chosen)
                    assert abs(p - getattr(event, name + "_achieved_rate")) < PP
                    assert abs(t - getattr(event, name + "_max_at_floor")) < EPS
                    assert p + PP >= floor and (t + EPS >= total) == (state == "joint")
                else:
                    assert state == "too_few_sites"
                assert getattr(event, name + "_joint") == (state == "joint")
                counts[state] += 1
        for label, t in (
            ("all", records),
            ("higher_total_lower_minimum", records[records.higher_B_total_lower_floor]),
        ):
            one = t.addresses_joint
            two = t.grouped_joint
            rec = dict(
                series=series,
                scope=label,
                pairs=len(t),
                **{g: sum(t[g + "_joint"]) for g in methods},
                only_address=sum(one & ~two),
                only_group=sum(two & ~one),
                both=sum(one & two),
                neither=sum(~one & ~two)
            )
            assert (
                rec["only_address"] + rec["only_group"] + rec["both"] + rec["neither"]
                == rec["pairs"]
            )
            stats.append(rec)
    summary = pd.DataFrame(stats)
    summary.to_csv(OUT / "joint_summary.csv", index=False)
    print(summary.to_string(index=False))
    assert sum(counts.values()) == 2400
    print("Checked 2,400 menus", dict(counts))


if __name__ == "__main__":
    main()
