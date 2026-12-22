"""Ex post minimum number of excluded addresses needed to meet home-area floors.
Run simulation.py for the named job before running this file. Access to all candidate
walking links is assumed here, in contrast with the shortlist scores.
"""

import argparse
import time
import numpy as np
import pandas as pd
from choice import Cover
from design import BUDGET, RESULT, TOL, context, data, options, save, splits


def compare(tag, rep, c, records):
    x, _, _ = options(c)
    model = c.model
    _, ref, base = model.solve(BUDGET, c.ref)
    _, _, other = model.solve(BUDGET, c.ref, score=c.w * ~ref, floor=(c.w, base))
    if other > TOL:
        entire = Cover(c.incidence, c.zloc)
        _, y, mt = entire.solve(BUDGET, c.ref, score=c.mloc, floor=(c.zloc, base))
        ref = y[c.zloc > 0]
    bounds = [(c.w * (c.home == j), c.w[ref & (c.home == j)].sum()) for j in range(len(c.d.names))]
    floors = [(w, b) for w, b in bounds if b > 0]
    target = records.loc["open", "protected_Z"]
    mandatory = np.unique(model.a[ref & (model.a.getnnz(axis=1) == 1)].indices)
    for key in ["circles", "addresses", "nominated"]:
        a = x[key]
        s = records.loc[key, "status"]
        p = records.loc[key, "protected_Z"]
        if s == "feasible":
            minimum = 0
        else:
            _, _, minimum = model.solve(BUDGET, minimum=True, site_cost=~a, floor=floors)
            assert minimum > 0
        if s == "sites":
            _, _, k = model.solve(len(a), a, minimum=True, floor=floors)
            assert k > BUDGET
        else:
            k = np.nan
        _, _, value = model.solve(BUDGET, quotas=[(~a, minimum)], floor=floors)
        if s == "feasible":
            assert abs(value - p) < TOL
        assert value + TOL >= base and value <= target + TOL
        _, _, full = model.solve(BUDGET, minimum=True, site_cost=~a, floor=floors + [(c.w, target)])
        assert full >= minimum
        if len(mandatory) == BUDGET:
            assert minimum <= sum(~a[mandatory])
        yield dict(
            design=tag,
            rep=rep,
            rule=key,
            status=s,
            sites_if_fixed=k,
            extra_min=int(minimum),
            best_at_min=value,
            extra_for_best=int(full),
            forced_outside=sum(~a[mandatory]),
            reference=base,
            protected_open=target,
            active_floors=len(floors),
        )


def run(tag):
    d = data("stations" if tag == "stations" else "registry")
    it = [(0, None)] if tag == "stations" else splits("pooled" if tag == "pooled" else "stratified")
    records = pd.read_csv(RESULT / (tag + ".csv")).set_index(["rep", "rule"])
    rows = []
    start = time.monotonic()
    for rep, held in it:
        rows.extend(compare(tag, rep, context(d, held), records.loc[rep]))
        if rep % 20 == 0:
            print(tag, rep, round(time.monotonic() - start, 1), flush=True)
    save(pd.DataFrame(rows), "reopen_" + tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["720", "pooled", "stations"])
    run(p.parse_args().tag)
