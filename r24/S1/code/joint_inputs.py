"""Reconstruct the draws and address sets without importing the siting code."""

from pathlib import Path
import numpy as np
import pandas as pd
from functools import lru_cache

OUT = Path(__file__).resolve().parents[1] / "results"
EPS = 2e-5
PP = 1e-7


def read(name):
    df = pd.read_csv(OUT / (name + ".csv"))
    return df.loc[df.rep > 0].copy()


@lru_cache(None)
def source(name):
    return pd.read_csv(
        OUT.parent / "data" / (name + ".csv"),
        dtype={"foot": str, "air": str, "candidates": str},
        keep_default_na=False,
    )


def draws(kind):
    rng = np.random.default_rng(20261214 if kind == "pooled" else 20261213)
    parts = source("strata").groupby("stratum", sort=False)
    tags = sorted(parts.groups, key=lambda x: (x == "Outside", x))
    blocks = [
        (parts.get_group(k).column.to_numpy(), int(parts.get_group(k).field_group.sum()))
        for k in tags
    ]
    for i in range(1, 201):
        if kind == "pooled":
            yield set(rng.choice(566, 284, replace=False))
        else:
            yield set().union(*(set(rng.choice(ix, n, replace=False)) for ix, n in blocks))


def ids(txt):
    return frozenset(map(int, txt.split()))


@lru_cache(None)
def access(radius, limit):
    areas = source("areas")
    grp = areas.set_index("circle").district
    codes = {s: i for i, s in enumerate(sorted(set(grp)))}
    people = source("registry_" + radius)
    near = source("buffers_" + radius).set_index("circle").loc[areas.circle]
    order = {s: i for i, s in enumerate(areas.circle)}
    profiles = [
        (order[r.circle], codes[grp[r.circle]], r.weight, ids(r.foot), ids(r.air))
        for r in people.itertuples()
        if r.care + r.day + r.park <= limit
    ]
    three = people.groupby("circle")[["care", "day", "park"]].max().min(axis=1)
    mealsets = [set() for _ in order]
    for p in people.itertuples():
        mealsets[order[p.circle]].update(ids(p.foot))
    return profiles, three.loc[areas.circle].to_numpy(), mealsets, [ids(u) for u in near.candidates]
