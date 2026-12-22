"""Read published tables and reproduce the equal-count comparisons.

No optimisation is needed. For independent calculations of the underlying
solutions, see the four check scripts listed under decision replay in README.
"""

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1] / "results"
EPS = 2e-5
PP = 1e-7
METHODS = ("grouped", "addresses", "nominated", "open")


def read(name, paired=True):
    v = pd.read_csv(HERE / (name + ".csv"), dtype={"series": str, "design": str})
    return v[v.rep > 0].copy() if paired else v


def counts(frame, keys=METHODS):
    return tuple(int((frame[frame.menu == k].state == "joint").sum()) for k in keys)


def classify(v):
    return tuple(int(v[m + "_joint"].sum()) for m in METHODS)


def check():
    a = read("matched_lists")
    b = read("matched_districts")
    v = read("joint_benchmarks").query("series=='filled'").set_index("rep")
    assert set(v.index) == set(range(1, 201)) and len(v) == 200
    assert (v.n_A == v.n_B).all() and (v.n_A.min(), v.n_A.median(), v.n_A.max()) == (137, 156, 187)
    m = {
        k: a[a.menu.eq(k)].set_index("rep").sort_index() for k in ("inventory", "circles") + METHODS
    }
    for k, lists in m.items():
        assert len(lists) == 200
        if k != "open":
            assert (lists.reviewed == v.n_A).all()
        d = b[b.menu.eq(k)].groupby("rep")
        assert d.size().eq(7).all()
        for col, sum_name in [
            ("ceiling", "reachable"),
            ("after", "maximum_Z"),
            ("sole_reachable", "sole_reachable"),
        ]:
            np.testing.assert_allclose(d[col].sum(), lists[sum_name], rtol=0, atol=EPS)
        assert (lists.maximin_pct <= lists.ceiling_pct + PP).all()
    A, B = m["inventory"], m["circles"]
    for x, y in [
        (v.A_total, A.maximum_Z),
        (v.B_total, B.maximum_Z),
        (v.A_rate, A.maximin_pct),
        (v.B_rate, B.maximin_pct),
        (v.required_rate, np.maximum(A.maximin_pct, B.maximin_pct)),
        (v.required_total, np.maximum(A.maximum_Z, B.maximum_Z)),
    ]:
        np.testing.assert_allclose(x, y, rtol=0, atol=EPS)
    diff = B.maximum_Z - A.maximum_Z
    change = B.maximin_pct - A.maximin_pct
    trade = (diff > EPS) & (change < -PP)
    inverse = (diff < -EPS) & (change > PP)
    assert (trade == v.higher_B_total_lower_floor).all()
    assert (
        int((diff > EPS).sum()),
        round(diff.median()),
        int(trade.sum()),
        int(inverse.sum()),
    ) == (199, 2791, 136, 1)
    assert int(((diff > EPS) & (change > PP)).sum()) == 44 and int((abs(change) <= PP).sum()) == 19
    assert (v.required_rate[trade] > PP).all() and (v.required_rate <= PP).sum() == 18
    print("Equal-count comparisons. Gain in 199 of 200. Median gain", round(diff.median(), 3))
    assert [int((L.maximin_pct > PP).sum()) for L in (A, B)] == [176, 63]
    for pct, expected in [(1, (78, 43)), (2, (17, 29))]:
        assert tuple(int((L.maximin_pct >= pct - PP).sum()) for L in (A, B)) == expected
    whole = read("repair")
    for k, expected in [("inventory", (159, 24)), ("filled", (155, 137))]:
        z = whole[(whole.design == "720") & (whole.rule == k)]
        assert (sum(z.missed_in_plan != "none"), sum(z.missed_on_list != "none")) == expected
        assert set(z.missed_on_list) == {"none", "Furong"}
    x = v[trade]
    assert classify(x) == (15, 96, 132, 136)
    assert classify(v) == (30, 160, 195, 200)
    assert classify(v[inverse]) == (1, 1, 1, 1)
    assert sum(x.addresses_joint & ~x.grouped_joint) == 82
    assert sum(~x.addresses_joint & x.grouped_joint) == 1
    print(
        "In 136 split comparisons, grouped, individual, nominated and open successes", classify(x)
    )
    totals = read("joint_summary", False)
    for row in totals.itertuples():
        u = read("joint_benchmarks")
        u = u[u.series.eq(row.series)]
        if row.scope != "all":
            u = u[u.higher_B_total_lower_floor]
        assert row.pairs == len(u)
        assert classify(u) == tuple(getattr(row, k) for k in METHODS)
        g = u.grouped_joint
        d = u.addresses_joint
        assert (row.only_address, row.only_group, row.both, row.neither) == (
            sum(d & ~g),
            sum(g & ~d),
            sum(g & d),
            sum(~g & ~d),
        )
    grid = read("stress_detail")
    agg = read("stress_summary", False)
    assert len(grid) == 19200 and len(agg) == 192
    assert not grid.duplicated(["rep", "threshold", "omitted", "menu"]).any()
    assert (grid.can_joint == (grid.maximum_at_floor + EPS >= grid.required_total)).all()
    assert (grid.can_total == (grid.maximum_total + EPS >= grid.required_total)).all()
    assert (grid.can_floor == grid.maximum_at_floor.notna()).all()
    assert (grid.trade.to_numpy() == v.higher_B_total_lower_floor.loc[grid.rep].to_numpy()).all()
    for row in agg.itertuples():
        q = grid[
            (grid.threshold == row.threshold)
            & (grid.menu == row.menu)
            & (grid.omitted == row.omitted)
        ]
        if row.scope == "trade":
            q = q[q.trade]
        assert row.pairs == len(q)
        for name in ("joint", "conflict", "floor_fails", "total_fails", "both_fail"):
            assert getattr(row, name) == sum(q.status.eq(name))
    z = grid[grid.omitted.eq("none")]
    for k, expected in [("one", (36, 149, 181, 186)), ("two", (15, 116, 152, 158))]:
        assert (
            tuple(int(z[(z.threshold == k) & (z.menu == i)].can_joint.sum()) for i in METHODS)
            == expected
        )
    ext = read("extensions", False)
    assert len(ext) == 8008
    for tag, answer in [
        ("matched", (30, 160, 195, 200)),
        ("index_fill", (32, 160, 196, 200)),
        ("pooled_matched", (23, 169, 198, 200)),
        ("short630", (60, 191, 180, 197)),
        ("short540", (107, 177, 179, 195)),
        ("upto_one", (14, 164, 120, 173)),
        ("all_meal", (7, 63, 15, 76)),
        ("stations", (0, 1, 1, 1)),
    ]:
        h = ext[(ext.series == tag) & ((ext.rep > 0) | (tag == "stations"))]
        assert counts(h) == answer
    for n, seq in [(95, (0, 0, 66, 78)), (142, (6, 3, 146, 189)), (190, (127, 125, 190, 199))]:
        assert counts(ext[ext.series == "fixed" + str(n)], ("circles",) + METHODS[:3]) == seq
    ct = read("continuity")
    assert len(ct) == 1600
    assert (ct.least_loss.notna() == ct.state.eq("joint")).all()
    old = ct[ct.condition.eq("benchmarks")]
    fixed = ct[ct.condition.eq("plus_counts")]
    assert counts(old) == classify(v)
    assert counts(fixed) == (0, 50, 16, 173)
    opened = fixed[fixed.menu.eq("open") & fixed.state.eq("joint")]
    assert (
        round(opened.least_loss.median()) == 961
        and round((100 * opened.least_loss / opened.reference).median(), 1) == 6.8
    )
    promises = read("district_promises")
    assert counts(promises[promises.series == "matched"]) == counts(fixed)
    assert counts(promises[promises.series == "pooled_matched"]) == (0, 26, 160, 194)
    switched = read("address_changes")
    assert (switched.grouped_only_Z > 0).all() and (switched.individual_only_Z > 0).all()
    s = switched[switched.series == "matched"]
    assert (
        round(s.swaps.median()),
        round(s.individual_only_Z.median()),
        round(s.grouped_only_Z.median()),
    ) == (39, 4919, 646)
    expected = m["addresses"].reachable - m["grouped"].reachable
    np.testing.assert_allclose(
        (s.individual_only_Z - s.grouped_only_Z).values, expected, atol=EPS, rtol=0
    )
    search = read("matched_search")
    s = search.pivot(index="rep", columns="policy", values="to_joint")
    assert tuple(s[["deficits", "citywide"]].median()) == (8, 34)
    assert tuple((s[["deficits", "citywide"]] <= 10).sum()) == (125, 10)
    assert sum(s.deficits < s.citywide) == 188 and sum(s.deficits == s.citywide) == 12
    print(
        "Adding prior counts, stratified and pooled",
        counts(fixed),
        counts(promises[promises.series == "pooled_matched"]),
    )
    print(
        "At ten extra reviews, district gaps and citywide ranking",
        sum(s.deficits <= 10),
        sum(s.citywide <= 10),
    )
    dependency = pd.read_csv(HERE / "refusals.csv", keep_default_na=False)
    assert len(dependency) == 585 and not dependency.duplicated(["rep", "menu"]).any()
    assert dependency.reviewed.sum() == 117139 and dependency.witness_count.sum() == 26910
    for row in dependency.itertuples():
        source = v.loc[row.rep]
        assert source[row.menu + "_joint"] and row.trade == source.higher_B_total_lower_floor
        listed = set(source[row.menu + "_site_columns"].split())
        reasons = [
            x
            for txt in [row.reach_columns, row.limit_columns, row.total_columns]
            for x in txt.split()
        ]
        assert row.witness_count == len(listed) <= 46 and set(reasons) <= listed
        assert len(set(reasons)) == len(reasons) == row.critical and row.robust == (not reasons)
    for mask, sizes, still in [
        (dependency, (30, 160, 195, 200), (1, 48, 65, 108)),
        (dependency[dependency.trade], (15, 96, 132, 136), (0, 26, 46, 76)),
    ]:
        assert tuple(mask.groupby("menu").size().reindex(METHODS)) == sizes
        assert tuple(mask.groupby("menu").robust.sum().reindex(METHODS)) == still
    print("Joint feasibility after any one withdrawal, 136 pairs", still)
    print("All equal-count tables agree.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O for analytical checks.")
    check()
