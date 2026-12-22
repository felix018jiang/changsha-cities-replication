"""Check the minimum loss of reference beneficiaries under the two joint tests."""

import numpy as np
import pandas as pd
from independent import close, K
from check_extensions import expanded
from check_joint import permit
from joint_inputs import ids, access, draws, OUT, EPS, PP


def run():
    people, _, _, near = access("720", 0)
    records = pd.read_csv(OUT / "continuity.csv", keep_default_na=False)
    assert len(records) == 1600 and not records.duplicated(["rep", "menu", "condition"]).any()
    refs = pd.read_csv(OUT / "matched_lists.csv").query("menu=='inventory'").set_index("rep")
    targets = (
        pd.read_csv(OUT / "joint_benchmarks.csv", dtype={"series": str})
        .query("series=='filled'")
        .set_index("rep")
    )
    solved = 0
    for i, pool in enumerate(draws("filled"), 1):
        air = np.zeros(566)
        geo = np.zeros((7, 566))
        den = np.zeros(7)
        earlier = np.zeros(7)
        ref = refs.loc[i]
        choice = ids(ref.selected_sites)
        assert choice <= pool
        homes = []
        forced = set()
        for j, d, w, foot, straight in people:
            if foot <= pool:
                for v in straight:
                    air[v] += w
                    geo[d, v] += w
                den[d] += w
                if foot:
                    homes.append((d, w, foot))
                if choice & foot:
                    earlier[d] += w
                    if len(foot) == 1:
                        forced.update(foot)
        assert len(forced) == K and forced == choice
        close(earlier.sum(), ref.maximum_Z)
        target = targets.loc[i]
        L = permit(pool, air, geo, near, ref.reviewed)
        for row in records[records.rep.eq(i)].itertuples():
            close(row.reference, earlier.sum())
            close(row.required_total, target.required_total)
            assert abs(row.required_rate - target.required_rate) < PP
            m = L[row.menu]
            floor = row.required_rate * den / 100
            if row.condition == "plus_counts":
                floor = np.maximum(floor, earlier)
            else:
                assert row.state == target[row.menu + "_state"]
            cap = np.zeros(7)
            for d, w, foot in homes:
                if m & foot:
                    cap[d] += w
            if (cap + EPS < floor).any():
                assert row.state == "out_of_reach" and not row.site_columns
                continue
            optimum = expanded(m, homes, den, lower=floor, retain=choice, target=row.required_total)
            if row.state != "joint":
                assert np.isnan(optimum) and not row.site_columns
                continue
            chosen = ids(row.site_columns)
            assert chosen <= m and len(chosen) <= K
            after = np.zeros(7)
            lost = 0.0
            for d, w, foot in homes:
                if chosen & foot:
                    after[d] += w
                elif choice & foot:
                    lost += w
            assert np.all(after + EPS >= floor) and after.sum() + EPS >= row.required_total
            close(earlier.sum() - lost, optimum)
            close(float(row.least_loss), lost)
            close(float(row.total_at_retention), after.sum())
            solved += 1
        if i % 50 == 0:
            print(i, solved, flush=True)
    print("Verified 1600 constrained tests and", solved, "minimum-loss solutions")


if __name__ == "__main__":
    run()
