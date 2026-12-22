"""Would a plan still be possible after any one venue declined?

Work only from initially successful shortlists. The site choice is allowed
to adapt after each possible refusal. A site outside an existing witness
selection cannot be necessary. Hold both targets and the original review
set fixed, with no new invitations. These are adversarial scenarios.
"""

from time import monotonic
from collections import defaultdict
import numpy as np
import pandas as pd
from independent import components, profile, value_at, close, K
from joint_inputs import access, draws, ids, OUT, EPS
from check_joint import permit

KEYS = ("grouped", "addresses", "nominated", "open")


def serial(xs):
    return " ".join(map(str, sorted(xs)))


def run():
    start = monotonic()
    people, _, _, near = access("720", 0)
    tasks = (
        pd.read_csv(OUT / "joint_benchmarks.csv", dtype={"series": str})
        .query("series=='filled'")
        .set_index("rep")
    )
    records = []
    tests = 0
    for rep, pool in enumerate(draws("filled"), 1):
        air = np.zeros(566)
        geo = np.zeros((7, 566))
        den = np.zeros(7)
        links = defaultdict(float)
        for _, d, w, foot, straight in people:
            if foot <= pool:
                for col in straight:
                    geo[d, col] += w
                    air[col] += w
                den[d] += w
                if foot:
                    links[d, tuple(sorted(foot))] += w
        local, shared, _ = components(links)
        s = tasks.loc[rep]
        opts = permit(pool, air, geo, near, s.n_A)
        for name in KEYS:
            if not s[name + "_joint"]:
                continue
            menu = opts[name]
            chosen = ids(s[name + "_site_columns"])
            assert chosen <= menu and len(chosen) <= K
            t = s.required_total
            req = den * s.required_rate / 100

            def district(L):
                vec = np.zeros(7)
                for (d, foot), w in links.items():
                    if not L.isdisjoint(foot):
                        vec[d] += w
                return vec

            first = district(chosen)
            assert first.sum() + EPS >= t and (first + EPS >= req).all()
            close(first.sum(), s[name + "_max_at_floor"])
            losses = defaultdict(set)
            for j in sorted(chosen):
                reduced = menu - {j}
                tests += 1
                if (district(reduced) + EPS < req).any():
                    losses["reach"].add(j)
                    continue
                best = value_at(*profile(local, shared, reduced), req)
                if not np.isfinite(best):
                    losses["sites"].add(j)
                elif best + EPS < t:
                    losses["total"].add(j)
            n = sum(map(len, losses.values()))
            records.append(
                dict(
                    rep=rep,
                    menu=name,
                    trade=s.higher_B_total_lower_floor,
                    reviewed=len(menu),
                    witness_count=len(chosen),
                    critical=n,
                    robust=n == 0,
                    reach_columns=serial(losses["reach"]),
                    limit_columns=serial(losses["sites"]),
                    total_columns=serial(losses["total"]),
                )
            )
        if not rep % 25:
            print(rep, tests, round(monotonic() - start, 1), flush=True)
    df = pd.DataFrame(records)
    assert len(df) == 585 and not df.duplicated(["rep", "menu"]).any()
    df.to_csv(OUT / "refusals.csv", index=False)
    for d in (df, df[df.trade]):
        print(
            d.groupby("menu")
            .critical.agg(["size", "median", "max", "sum"])
            .assign(
                robust=d.groupby("menu").robust.sum(),
                reach=d.groupby("menu").reach_columns.apply(lambda col: sum(bool(s) for s in col)),
            )
        )
    print(
        "Initial successes",
        len(df),
        "possible refusals",
        df.reviewed.sum(),
        "witness members tested",
        tests,
    )


if __name__ == "__main__":
    run()
