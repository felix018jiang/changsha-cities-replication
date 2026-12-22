"""Check matched district exclusions and the least loss from avoiding every zero.
Rebuild lists from CSV, enumerate overlapping catchments without a MIP solver,
and test both the claimed identity of omitted districts and the constrained optimum.
"""

import argparse
import time
import numpy as np
import pandas as pd
from check_sequences import scenarios
from independent import BASE, shortlist, components, profile, value_at, close


def fill_last(source, pool, sheets):
    scores = np.zeros(len(source[-1]))
    addresses = np.zeros(566)
    for i, _, w, walk, air in source[4]:
        if pool.issuperset(walk):
            scores[i] += w
            for j in air:
                addresses[j] += w
    cap = len(sheets["inventory"])
    chosen = set()
    for i in sorted(range(len(scores)), key=lambda k: (-scores[k], k)):
        new = (source[-1][i] & pool) - chosen
        if len(new) + len(chosen) > cap:
            assert chosen == sheets["circles"]
            chosen.update(sorted(new, key=lambda k: (-addresses[k], k))[: cap - len(chosen)])
            break
        chosen.update(new)
    assert len(chosen) == cap and chosen >= sheets["circles"]
    return chosen


def audit(n):
    start = time.monotonic()
    df = (
        pd.read_csv(BASE / "results/repair.csv", dtype={"design": str})
        .set_index(["design", "rep", "rule"])
        .sort_index()
    )
    assert df.index.is_unique
    tested = 0
    for tag, rep, source, pool in scenarios(n):
        if tag == "stations":
            continue
        sheets, _, homes = shortlist(source, pool)
        parts, cross, _ = components(homes)
        districts = list(source[0])
        facility = np.zeros((7, 566))
        for (district, sites), weight in homes.items():
            for j in sites:
                facility[district, j] += weight
        # A positive total must be at least as large as the smallest
        # nonzero district catchment of a single venue. Use half of this
        # strictly positive lower bound to keep distance from solver tolerances.
        step = facility[facility > 0].min() / 2
        assert step > 1.0e-6
        any_access = np.full(7, step)
        if tag == "720":
            sheets["filled"] = fill_last(source, pool, sheets)
        for key, L in sheets.items():
            if key not in ("inventory", "circles", "filled"):
                continue
            obs = df.loc[(tag, rep, key)]
            assert len(L) == obs.reviewed
            stat = profile(parts, cross, L)
            best = value_at(*stat, np.zeros(7))
            close(best, obs.maximum_Z)
            totals = np.zeros(7)
            for (district, sites), weight in homes.items():
                if not L.isdisjoint(sites):
                    totals[district] += weight
            fu = districts.index("Furong")
            assert (facility[fu, list(L)] > 0).sum() == obs.furong_options
            close(totals[fu], obs.furong_bound)
            assert (
                "|".join(d for d, v in zip(districts, totals) if not v) or "none"
            ) == obs.missed_on_list
            missed = set() if obs.missed_in_plan == "none" else set(obs.missed_in_plan.split("|"))
            assert missed.issubset(districts)
            # Certify that this exact pattern can achieve the unconstrained best.
            forbidden = set()
            condition = any_access.copy()
            for name in missed:
                index = districts.index(name)
                forbidden.update(np.flatnonzero(facility[index] > 0))
                condition[index] = 0.0
            witness = value_at(*profile(parts, cross, L - forbidden), condition)
            close(witness, best)
            positive = value_at(*stat, any_access)
            if np.isnan(positive):
                assert np.isnan(obs.Z_with_all) and np.isnan(obs.cost_positive)
                assert (totals == 0).any()
            else:
                close(positive, obs.Z_with_all)
                close(best - positive, obs.cost_positive)
                assert (totals > 0).all()
                assert (best - positive > 2.0e-5) == bool(missed)
            tested += 1
        if rep % 40 == 0:
            print(
                tag,
                rep,
                tested,
                "lists in",
                round(time.monotonic() - start, 2),
                "seconds",
                flush=True,
            )
    assert tested == 5 * n + 3
    print(tested, "plans, district exclusions and positive-coverage optima verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=200)
    audit(p.parse_args().reps)
