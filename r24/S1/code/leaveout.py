"""Keep the catalogue, list, eligibility and K fixed. Remove one district at a time
from the common rate and comparative floors only. The other six are reoptimised.
"""

import argparse
import time
from equity import maximin
import numpy as np
import pandas as pd
from design import BUDGET, RESULT, TOL, context, data, options, save, splits


def run(tag):
    d = data()
    scheme = "pooled" if tag == "pooled" else "stratified"
    mat = pd.read_csv(RESULT / ("equity_" + tag + ".csv")).set_index(["rep", "rule"])
    source = pd.read_csv(RESULT / ("districts_" + tag + ".csv")).set_index(["rep", "rule"])
    start = time.monotonic()
    rows = []
    for rep, held in splits(scheme):
        c = context(d, held)
        wgt = np.stack([c.w * (c.home == j) for j in range(len(d.names))])
        denominator = np.bincount(d.home, weights=c.z, minlength=len(d.names))
        for key, a in options(c)[0].items():
            h = source.loc[(rep, key), :].set_index("region").loc[d.names]
            level = mat.loc[(rep, key), "maximin_pct"]
            assert np.allclose(h.priority, denominator, atol=TOL, rtol=0)
            for i, j in enumerate(d.names):
                keep = d.names != j
                ceil = (100 * h.ceiling / h.priority).to_numpy()[keep].min()
                # The seven-district value is a lower bound on the six-district value.
                if abs(ceil - level) < 1.0e-8:
                    equal = ceil
                else:
                    _, equal, _ = maximin(c.model, wgt[keep], denominator[keep], a, BUDGET)
                    assert equal + 1.0e-7 >= level
                below = (h.ceiling + TOL < h.reference).to_numpy()[keep]
                if below.any():
                    status = "ceiling"
                elif (
                    key in ("inventory", "open")
                    or ((h.after + TOL >= h.reference).to_numpy()[keep]).all()
                ):
                    status = "feasible"
                else:
                    floors = [
                        (v, b) for v, b in zip(wgt[keep], h.reference.to_numpy()[keep]) if b > 0
                    ]
                    try:
                        c.model.solve(BUDGET, a, floor=floors)
                        status = "feasible"
                    except RuntimeError as e:
                        if "infeasible" not in str(e).lower():
                            raise
                        status = "sites"
                rows.append(
                    dict(
                        design=tag,
                        rep=rep,
                        rule=key,
                        omitted=j,
                        ceiling_pct=ceil,
                        maximin_pct=equal,
                        status=status,
                    )
                )
        if rep % 20 == 0:
            print(tag, rep, round(time.monotonic() - start, 1), flush=True)
    save(pd.DataFrame(rows), "leaveout_" + tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["720", "pooled"])
    run(p.parse_args().tag)
