"""Repeat the priority-count screen with 64 shifted square partitions.
The home districts, individual walking links, slot count and exact review length are fixed.
"""

import numpy as np
import pandas as pd
from design import BUDGET, RESULT, TOL, circle, context, data, matrix, options, save, splits, table
import argparse
import time


def partitions():
    a = table("grid_weights")
    b = table("grid_buffers")
    assert set(a.grid) == set(b.grid) == set(range(64))
    out = []
    for key in range(64):
        p = a[a.grid == key]
        s = b[b.grid == key]
        assert np.array_equal(s.cell, np.arange(len(s)))
        out.append(
            (
                key,
                p.cell.to_numpy(),
                p.weight.to_numpy(),
                matrix(p.foot, 566),
                matrix(s.candidates, 566),
            )
        )
    return out


def run(reps):
    d = data()
    blocks = partitions()
    prior = pd.read_csv(RESULT / "districts_720.csv").query('rule=="inventory"').set_index("rep")
    start = time.monotonic()
    rows = []
    for rep, held in splits("stratified", n=reps):
        c = context(d, held)
        opts, k, _ = options(c)
        n = int(opts["circles"].sum())
        targets = prior.loc[rep].set_index("region").loc[d.names].reference.to_numpy()
        assert abs(targets.sum() - c.model.solve(BUDGET, c.ref)[2]) < TOL
        best = c.model.solve(BUDGET)[2]
        base = c.model.solve(BUDGET, opts["circles"])[2]
        floors = [(c.w * (c.home == j), target) for j, target in enumerate(targets) if target > 0]
        denom = np.bincount(d.home, weights=c.z, minlength=len(d.names))
        for grid, cell, w, walk, buffer in blocks:
            count = np.bincount(cell, weights=w * (~(walk @ ~held)), minlength=buffer.shape[0])
            assert abs(count.sum() - c.z.sum()) < TOL
            offered, k = circle(count, buffer[:, held].toarray(), n, last=c.score)
            ceiling = np.bincount(
                c.home, weights=c.w * c.model.reach(np.flatnonzero(offered)), minlength=len(d.names)
            )
            below = ceiling + TOL < targets
            has_zero = ceiling < 1.0e-10
            _, chosen, v = c.model.solve(BUDGET, offered)
            if below.any():
                status = "ceiling"
            elif np.all(
                np.bincount(c.home, weights=c.w * chosen, minlength=len(d.names)) + TOL >= targets
            ):
                status = "feasible"
            else:
                try:
                    c.model.solve(BUDGET, offered, floor=floors)
                    status = "feasible"
                except RuntimeError as e:
                    if "infeasible" not in str(e).lower():
                        raise
                    status = "sites"
            rows.append(
                dict(
                    rep=rep,
                    grid=grid,
                    reviewed=n,
                    complete_cells=k,
                    maximum_Z=v,
                    gap_pct=100 * (best - v) / best,
                    change_from_circles=v - base,
                    status=status,
                    below_floor=below.sum(),
                    zero_districts=has_zero.sum(),
                    zero_Furong=int(has_zero[d.names == "Furong"][0]),
                    zero_elsewhere=int(has_zero[d.names != "Furong"].sum()),
                    ceiling_pct=100 * (ceiling / denom).min(),
                )
            )
        if rep % 10 == 0:
            print("grid", rep, round(time.monotonic() - start, 1), flush=True)
    save(pd.DataFrame(rows), "grid_tests" + ("" if reps == 200 else "_test"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=200)
    run(p.parse_args().reps)
