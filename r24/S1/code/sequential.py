"""Sequential review after an unmet district commitment.

Only the seven reference totals, the baseline deficits, the list of candidates
and straight-line scores are supplied in advance. Walking links to any candidate
are revealed for this exercise only when it has entered the review list.
"""

import time
import numpy as np
import pandas as pd

from design import BUDGET, RESULT, TOL, context, data, options, save, splits


def sequence(c, initial, target, policy):
    # Include *all* priority profiles, also those with no eventual walking
    # option. Excluding the latter would leak candidate information into scores.
    relevant = c.z > 0
    district = c.d.home[relevant]
    weights = c.z[relevant]
    disks = c.d.air[relevant][:, c.held]
    routes = c.d.foot[relevant][:, c.held].tocsc()
    current = initial.copy()
    seen = routes[:, current].getnnz(axis=1) > 0
    original_score = c.score.copy()
    added = []
    while True:
        reached = np.bincount(district, weights=weights * seen, minlength=len(target))
        below = reached + TOL < target
        if not below.any():
            break
        if policy == "deficits":
            score = disks.T @ (weights * ~seen * below[district])
        else:
            score = original_score
        available = np.where(current, -1.0, score)
        j = int(available.argmax())
        assert available[j] > 0 and not current[j]
        current[j] = True
        added.append(j)
        seen[routes.indices[routes.indptr[j] : routes.indptr[j + 1]]] = True
    # Once each district's requirement is in reach, both policies follow
    # the same fixed citywide order until joint feasibility at 46 sites.
    tail = np.flatnonzero(~current)
    tail = tail[np.argsort(-original_score[tail], kind="stable")]
    return current, added, tail


def verify_joint(c, reviewed, extra, floors):
    trial = reviewed.copy()
    trial[extra] = True
    try:
        _, plan, _ = c.model.solve(BUDGET, trial, floor=floors)
        assert all(w[plan].sum() + TOL >= b for w, b in floors)
        return True
    except RuntimeError as exc:
        if "infeasible" not in str(exc).lower():
            raise
        return False


def additional(c, reviewed, tail, floors):
    # Feasibility is monotone along the fixed tail. Locate the first feasible
    # prefix, including a check of the immediately preceding shorter prefix.
    if verify_joint(c, reviewed, tail[:0], floors):
        return 0
    lo = 0
    hi = 1
    while not verify_joint(c, reviewed, tail[:hi], floors):
        assert hi < len(tail)
        lo, hi = hi, min(hi * 2, len(tail))
    while hi > lo + 1:
        mid = (lo + hi) // 2
        if verify_joint(c, reviewed, tail[:mid], floors):
            hi = mid
        else:
            lo = mid
    return hi


def run(tag):
    d = data("stations" if tag == "stations" else "registry")
    trials = (
        [(0, None)] if tag == "stations" else splits("pooled" if tag == "pooled" else "stratified")
    )
    previous = pd.read_csv(RESULT / ("reopen_" + tag + ".csv")).set_index(["rep", "rule"])
    totals = (
        pd.read_csv(RESULT / ("districts_" + tag + ".csv")).set_index(["rep", "rule"]).sort_index()
    )
    start = time.monotonic()
    for rep, held in trials:
        c = context(d, held)
        target = (
            totals.loc[(rep, "inventory"), :]
            .set_index("region")
            .loc[d.names, "reference"]
            .to_numpy()
        )
        floors = [(c.w * (c.home == j), v) for j, v in enumerate(target) if v > 0]
        for rule, initial in options(c)[0].items():
            if rule in ("inventory", "open"):
                continue
            v = previous.loc[(rep, rule)]
            for policy in ["citywide", "deficits"]:
                current, first, tail = sequence(c, initial, target, policy)
                more = additional(c, current, tail, floors)
                n = len(first) + more
                assert (n == 0) == (v.status == "feasible")
                assert (len(first) > 0) == (v.status == "ceiling")
                assert v.extra_min <= n <= len(initial) - initial.sum()
                yield dict(
                    design=tag,
                    rep=rep,
                    rule=rule,
                    policy=policy,
                    reviewed=initial.sum(),
                    status=v.status,
                    extra_min=v.extra_min,
                    to_ceiling=len(first),
                    to_joint=n,
                    extra_review_order=" ".join(
                        str(j) for j in np.flatnonzero(c.held)[first + tail[:more].tolist()]
                    ),
                )
        if rep % 20 == 0:
            print(tag, rep, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    save(pd.DataFrame(r for tag in ["720", "pooled", "stations"] for r in run(tag)), "sequential")
