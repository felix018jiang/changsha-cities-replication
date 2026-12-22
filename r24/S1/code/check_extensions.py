"""Audit joint targets and example site sets from data profiles.

For the main, fixed-count, registration-field, pooled, alternate ordering,
distance and station designs, independently compute optima with component
enumeration. For the two broader populations, which have much larger
connected components, recompute site membership, ceilings and achieved
coverage from scratch and test the reported optima with a second, unpooled
integer programme. Both integer formulations use HiGHS.
"""

import time, warnings
from collections import defaultdict
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix, eye, hstack, vstack
from joint_inputs import access, source, draws, ids, OUT, EPS, PP
from check_joint import permit
from check_sequences import station_inputs
from independent import K, components, profile, value_at, costs, close


def expanded(mask, homes, den, lower=None, optimise_floor=False, retain=None, target=None):
    # One binary selector per site, one continuous coverage variable per
    # home profile. A common rate variable is used only to check maximin.
    sites = {v: i for i, v in enumerate(sorted(mask))}
    rows = [(d, w, s & mask) for d, w, s in homes if not s.isdisjoint(mask)]
    m, n = len(rows), len(sites)
    links = [(i, sites[j]) for i, (d, w, s) in enumerate(rows) for j in s]
    inc = csr_matrix((np.ones(len(links)), tuple(zip(*links))), shape=(m, n))
    obj = np.array([w for _, w, _ in rows])
    district = csr_matrix((obj, ([d for d, _, _ in rows], np.arange(m))), shape=(7, m))
    count = csr_matrix(np.r_[np.ones(n), np.zeros(m)][None, :])
    base = vstack([count, hstack([-inc, eye(m)])])
    reg = hstack([csr_matrix((7, n)), -district])
    bounds = np.r_[K, np.zeros(m)]
    if optimise_floor:
        M = vstack(
            [hstack([base, csr_matrix((1 + m, 1))]), hstack([reg, csr_matrix(den[:, None] / 100)])]
        )
        C = np.r_[np.zeros(n + m), -1.0]
        bounds = np.r_[bounds, np.zeros(7)]
    else:
        C = np.r_[np.zeros(n), -obj]
        if lower is None:
            M = base
        else:
            M = vstack([base, reg])
            bounds = np.r_[bounds, -np.maximum(0.0, lower - 1.0e-7)]
    if retain is not None:
        assert target is not None and not optimise_floor
        earlier = np.array(
            [w if not s.isdisjoint(retain) else 0.0 for _, w, s in homes if not s.isdisjoint(mask)]
        )
        M = vstack([M, csr_matrix(C[None, :])])
        bounds = np.r_[bounds, -target + 1.0e-7]
        C = np.r_[np.zeros(n), -earlier]
    end = np.ones(len(C))
    if optimise_floor:
        end[-1] = 100.0
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*", category=RuntimeWarning
        )
        problem = dict(
            c=C,
            bounds=Bounds(np.zeros(len(end)), end),
            integrality=np.r_[np.ones(n), np.zeros(len(C) - n)],
            constraints=LinearConstraint(M, -np.inf, bounds),
            options={
                "mip_rel_gap": 0.0,
                "mip_abs_gap": 1.0e-9,
                "mip_feasibility_tolerance": 1.0e-9,
                "primal_feasibility_tolerance": 1.0e-9,
                "time_limit": 180,
            },
        )
        r = milp(**problem)
        # Recheck tight weighted cut-offs at the identical tolerance without
        # presolve before classifying a constraint set as impossible.
        if r.status == 2:
            problem["options"]["presolve"] = False
            r = milp(**problem)
    if r.status == 2:
        return np.nan
    if not r.success:
        raise RuntimeError(r.message)
    actual = np.array(district @ ((inc @ np.round(r.x[:n])) > 0)).ravel()
    assert np.round(r.x[:n]).sum() <= K
    if lower is not None:
        assert (actual + EPS >= lower).all()
    answer = (100 * actual / den).min() if optimise_floor else actual.sum()
    if retain is not None:
        assert actual.sum() + EPS >= target
        answer = earlier @ ((inc @ np.round(r.x[:n])) > 0)
    close(answer, -r.fun)
    return answer


def load_inputs(tag):
    if tag == "stations":
        st = station_inputs()
        return (
            [(i, h, w, set(f), set(a)) for i, h, w, f, a in st[4]],
            st[2],
            st[3],
            st[5],
            [(0, set(range(291)))],
        )
    dist = tag[5:] if tag.startswith("short") else "720"
    q = {"upto_one": 1, "all_meal": 3}.get(tag, 0)
    prof, three, meals, near = access(dist, q)
    series = list(enumerate(draws("pooled" if tag == "pooled_matched" else "720"), 1))
    if tag == "matched":
        strata = source("strata")
        series.insert(0, (0, set(strata.loc[strata.field_group == 1, "column"])))
    return prof, three, meals, near, series


def audit():
    records = pd.read_csv(
        OUT / "extensions.csv", dtype={"site_columns": str}, keep_default_na=False
    )
    assert len(records) == 8008 and not records.duplicated(["series", "rep", "menu"]).any()
    table = records.set_index(["series", "rep"]).sort_index()
    total = 0
    start = time.monotonic()
    witness = 0
    for tag in [
        "matched",
        "index_fill",
        "pooled_matched",
        "short630",
        "short540",
        "stations",
        "upto_one",
        "all_meal",
    ]:
        prof, three, meals, near, stream = load_inputs(tag)
        for rep, pool in stream:
            den = np.zeros(7)
            zone = np.zeros(400)
            geo = np.zeros((7, 566))
            air = np.zeros(566)
            viable = []
            links = defaultdict(float)
            for g, d, w, foot, cand in prof:
                if foot <= pool:
                    den[d] += w
                    zone[g] += w
                    for j in cand:
                        air[j] += w
                        geo[d, j] += w
                    if foot:
                        viable.append((d, w, foot))
                        links[(d, tuple(sorted(foot)))] += w
            A = set().union(
                *(v & pool for i, v in enumerate(near) if not three[i] or meals[i] <= pool)
            )

            def bycounts(n):
                B = set()
                for i in sorted(range(400), key=lambda i: (-zone[i], i)):
                    more = (near[i] & pool) - B
                    if tag == "index_fill":
                        ranked = sorted(more)
                    else:
                        ranked = sorted(more, key=lambda j: (-air[j], j))
                    B.update(ranked[: n - len(B)])
                    if len(B) == n:
                        break
                return B

            e = table.loc[(tag, rep)].iloc[0]
            assert len(A) == e.paired_reviews
            simple = tag not in ("upto_one", "all_meal")
            if simple:
                local, shared, _ = components(links)
            for ref, T, h, V in [
                (A, e.A_total, e.A_rate, e.A_at_best_rate),
                (bycounts(len(A)), e.B_total, e.B_rate, e.B_at_best_rate),
            ]:
                lower = h * den / 100
                if simple:
                    p = profile(local, shared, ref)
                    close(value_at(*p, np.zeros(7)), T)
                    assert costs(*p, lower)[1].min() <= K
                    assert costs(*p, (h + PP) * den / 100)[1].min() > K
                    close(value_at(*p, lower), V)
                else:
                    close(expanded(ref, viable, den), T)
                    assert abs(expanded(ref, viable, den, optimise_floor=True) - h) < PP
                    close(expanded(ref, viable, den, lower), V)
            series = [tag] + (
                ["fixed95", "fixed142", "fixed190"] if tag == "matched" and rep else []
            )
            for k in series:
                n = len(A) if k == tag else int(k[5:])
                options = permit(pool, air, geo, near, n)
                if k != tag:
                    del options["open"]
                    options["circles"] = bycounts(n)
                rows = table.loc[(k, rep)]
                assert set(rows.menu) == set(options)
                for item in rows.itertuples():
                    required = max(e.A_total, e.B_total)
                    rate = max(e.A_rate, e.B_rate)
                    close(item.required_total, required)
                    assert abs(item.required_rate - rate) < PP and item.paired_reviews == len(A)
                    assert item.higher_B_total_lower_floor == (
                        e.B_total > e.A_total + EPS and e.A_rate > e.B_rate + PP
                    )
                    L = options[item.menu]
                    assert item.reviewed == len(L)

                    def covered(sites):
                        v = np.zeros(7)
                        for d, w, f in viable:
                            if not sites.isdisjoint(f):
                                v[d] += w
                        return v

                    req = den * rate / 100
                    if (covered(L) + EPS < req).any():
                        assert item.state == "out_of_reach" and not item.site_columns
                    else:
                        best = (
                            value_at(*profile(local, shared, L), req)
                            if simple
                            else expanded(L, viable, den, req)
                        )
                        if np.isnan(best):
                            assert item.state == "too_few_sites" and not item.site_columns
                        else:
                            witness += 1
                            choices = ids(item.site_columns)
                            assert (
                                choices <= L
                                and len(choices) <= K
                                and len(choices) == len(item.site_columns.split())
                            )
                            v = covered(choices)
                            close(float(item.maximum_at_floor), best)
                            close(v.sum(), best)
                            assert abs((100 * v / den).min() - float(item.achieved_minimum)) < PP
                            assert (v + EPS >= req).all()
                            assert item.state == (
                                "joint" if best + EPS >= required else "insufficient_total"
                            )
                    total += 1
            if rep % 50 == 0:
                print(tag, rep, total, witness, round(time.monotonic() - start, 1), flush=True)
    assert total == 8008
    print("Rechecked", total, "lists,", witness, "plans at feasible district floors.")


if __name__ == "__main__":
    audit()
