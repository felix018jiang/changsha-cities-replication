"""At first feasibility, how many priority residents could the revised list reach?
Each endpoint allows 46 sites. For a matched ten extra reviews, continue with
the citywide order after feasibility. A separate fallback retains the old
proposal intact when the revised list cannot satisfy all commitments.
"""

from time import monotonic
import pandas as pd
import numpy as np
from design import RESULT, TOL, BUDGET, data, context, options, save, splits


def endpoints():
    steps = pd.read_csv(RESULT / "sequential.csv", dtype={"design": str}, keep_default_na=False)
    by = steps.set_index(["design", "rep"]).sort_index()
    start = monotonic()
    for tag in ("720", "pooled", "stations"):
        catalog = data("stations" if tag == "stations" else "registry")
        counts = pd.read_csv(RESULT / f"districts_{tag}.csv")
        ref = counts[counts.rule.eq("inventory")].pivot(
            index="rep", columns="region", values="reference"
        )
        open_values = pd.read_csv(RESULT / f"{tag}.csv").set_index(["rep", "rule"]).sort_index()
        stream = (
            [(0, None)]
            if tag == "stations"
            else splits("pooled" if tag == "pooled" else "stratified")
        )
        for rep, held in stream:
            c = context(catalog, held)
            index = np.flatnonzero(c.held)
            lists = options(c)[0]
            targets = ref.loc[rep, c.d.names].to_numpy()
            base = targets.sum()
            full = open_values.loc[(rep, "open"), "protected_Z"]
            floors = [(c.w * (c.home == h), w) for h, w in enumerate(targets) if w > 0]
            for path in by.loc[(tag, rep), :].itertuples():
                extra = [int(q) for q in path.extra_review_order.split()]
                listed = lists[path.rule].copy()
                listed |= np.isin(index, extra)
                assert listed.sum() == path.reviewed + path.to_joint
                _, plan, best = c.model.solve(BUDGET, listed, floor=floors)
                assert all(w[plan].sum() + TOL >= target for w, target in floors)
                assert base - TOL <= best <= full + TOL
                if not extra:
                    assert abs(best - open_values.loc[(rep, path.rule), "protected_Z"]) < TOL
                # Infeasibility through any earlier prefix follows by monotonicity.
                at_ten = np.nan
                if path.to_joint <= 10:
                    matched = listed.copy()
                    tail = np.flatnonzero(~matched)
                    more = tail[np.argsort(-c.score[tail], kind="stable")[: 10 - path.to_joint]]
                    matched[more] = True
                    assert matched.sum() == path.reviewed + 10
                    _, alt, at_ten = c.model.solve(BUDGET, matched, floor=floors)
                    assert all(w[alt].sum() + TOL >= target for w, target in floors)
                    assert best - TOL <= at_ten <= full + TOL
                yield dict(
                    design=tag,
                    rep=rep,
                    rule=path.rule,
                    policy=path.policy,
                    to_joint=len(extra),
                    final_reviews=listed.sum(),
                    reference=base,
                    protected_Z=best,
                    protected_gain=best - base,
                    open_protected=full,
                    protected_at_ten=at_ten,
                    gain_with_fallback=0.0 if np.isnan(at_ten) else at_ten - base,
                )
            if rep % 50 == 0:
                print(tag, rep, round(monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    output = pd.DataFrame(endpoints())
    assert len(output) == 2412
    save(output, "revisions")
