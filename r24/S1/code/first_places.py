"""Reserve one review per district before the whole-circle search.
Shortlisting uses straight-line scores. After the list closes, compare plans on the
walking network. The matched citywide control reserves the same number of places.
"""

import time
import numpy as np
import pandas as pd
from design import BUDGET, RESULT, TOL, circle, context, data, options, save, splits, top
from equity import maximin


def lists(c):
    original = options(c)[0]["circles"]
    n = int(original.sum())
    positive = c.scores.max(axis=1) > 0
    choices = c.scores[positive].argmax(axis=1)
    reserved = np.zeros_like(original)
    reserved[choices] = True
    q = int(reserved.sum())
    assert 0 < q < n and np.all(c.score[reserved] > 0)
    for rule, initial in [
        ("circles", np.zeros_like(original)),
        ("overall_first", top(c.score, q)),
        ("district_first", reserved),
    ]:
        free = ~initial
        chosen = initial.copy()
        chosen[free] = circle(
            c.unserved, c.near[:, free], n - int(initial.sum()), last=c.score[free]
        )[0]
        assert int(chosen.sum()) == n
        if rule == "circles":
            assert np.array_equal(chosen, original)
        yield rule, chosen, int(initial.sum()), int((chosen & ~original).sum())


def run(tag):
    start = time.monotonic()
    d = data("stations" if tag == "stations" else "registry")
    trials = (
        [(0, None)] if tag == "stations" else splits("pooled" if tag == "pooled" else "stratified")
    )
    prev = pd.read_csv(RESULT / (tag + ".csv")).set_index(["rep", "rule"]).sort_index()
    targets = (
        pd.read_csv(RESULT / ("districts_" + tag + ".csv")).set_index(["rep", "rule"]).sort_index()
    )
    for rep, held in trials:
        c = context(d, held)
        proposals = list(lists(c))
        # Only the evaluation below reads the earlier proposal and candidate walking links.
        by_area = targets.loc[(rep, "inventory"), :].set_index("region").loc[d.names]
        weights = np.stack([c.w * (c.home == j) for j in range(len(d.names))])
        denominator = np.bincount(d.home, weights=c.z, minlength=len(d.names))
        target = by_area.reference.to_numpy()
        assert np.allclose(denominator, by_area.priority, rtol=0, atol=TOL)
        best = prev.loc[(rep, "open"), "maximum_Z"]
        floors = [(w, b) for w, b in zip(weights, target) if b > 0]
        for key, allowed, k, added in proposals:
            _, solution, value = c.model.solve(BUDGET, allowed)
            ceilings = weights @ c.model.reach(np.flatnonzero(allowed)).astype(float)
            upper, level, at_level = maximin(
                c.model, weights, denominator, allowed, BUDGET, incumbent=solution
            )
            if np.any(ceilings + TOL < target):
                status = "ceiling"
            elif np.all(weights @ solution.astype(float) + TOL >= target):
                status = "feasible"
            else:
                try:
                    c.model.solve(BUDGET, allowed, floor=floors)
                    status = "feasible"
                except RuntimeError as e:
                    if "infeasible" not in str(e).lower():
                        raise
                    status = "sites"
            if key == "circles":
                assert abs(prev.loc[(rep, key), "maximum_Z"] - value) < TOL
                assert status == prev.loc[(rep, key), "status"]
            assert abs(upper - min(100 * ceilings / denominator)) < 1.0e-7
            yield dict(
                design=tag,
                rep=rep,
                rule=key,
                reviewed=int(allowed.sum()),
                preselected=k,
                exchanged=added,
                maximum_Z=value,
                gap_pct=100 * (best - value) / best,
                maximin_pct=level,
                Z_at_maximin=at_level,
                zero_districts=int((ceilings == 0).sum()),
                zero_Furong=int(ceilings[list(d.names).index("Furong")] == 0),
                status=status,
            )
        if rep % 20 == 0:
            print(tag, rep, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    save(
        pd.DataFrame(row for tag in ["720", "pooled", "stations"] for row in run(tag)),
        "first_places",
    )
