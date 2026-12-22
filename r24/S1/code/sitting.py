"""Restore finite seating without changing the search or the target group."""

import argparse
import time
import numpy as np
import pandas as pd
from design import data, options, context, save, table, splits, BUDGET, TOL
from seat_bounds import parts, solve


def run(tag, reps):
    d = data()
    places = table("seating")
    assert np.array_equal(places.column, np.arange(d.n))
    seats = places.seats.to_numpy(dtype=float)
    assert np.all(seats > 0) and np.median(seats) == 20
    start = time.monotonic()
    for rep, held in splits("pooled" if tag == "pooled" else "stratified", n=reps):
        c = context(d, held)
        lists = options(c)[0]
        population = np.bincount(d.home, weights=c.z, minlength=len(d.names))
        for variant, cap in [
            ("reported", seats[held]),
            ("equal", np.full(held.sum(), np.median(seats))),
        ]:
            sets = parts(c.model.a, c.w, c.home, cap)
            for key, allowed in lists.items():
                v, minimum = solve(sets, c.model.a, c.w, c.home, population, cap, allowed, BUDGET)
                assert v <= np.sort(cap[allowed])[-BUDGET:].sum() + TOL
                assert minimum * population.sum() / 100 <= v + TOL
                yield dict(
                    design=tag,
                    rep=rep,
                    rule=key,
                    sitting=variant,
                    reviewed=allowed.sum(),
                    assigned=v,
                    assignment_floor_pct=minimum,
                )
        if rep % 20 == 0:
            print(tag, rep, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=200)
    n = p.parse_args().reps
    save(
        pd.DataFrame(r for tag in ["720", "pooled"] for r in run(tag, n)),
        "sitting" if n == 200 else "sitting_test",
    )
