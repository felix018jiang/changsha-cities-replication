"""Reproduce the inventory assessment, threshold contrasts and local transitions."""

import numpy as np
import pandas as pd
from choice import Cover
from design import context, data, save, table


def describe():
    pairs = [
        ("cell_count", 720),
        ("age65", 720),
        ("density", 720),
        ("short", 720),
        ("cell_count", 630),
        ("cell_count", 540),
    ]
    rows = []
    for measure, radius in pairs:
        d = data(radius=radius)
        if measure != "cell_count":
            d.pop = table("weights")[measure].to_numpy()
        v = np.c_[d.types, d.foot.getnnz(axis=1) > 0]
        group = lambda q: np.bincount(d.g, weights=d.pop * q, minlength=d.nc)
        counts = np.stack([group(col) for col in v.T], axis=1)
        pop = group(np.ones(len(d.g)))
        zero = group(~v.any(axis=1))
        four = group(v.all(axis=1))
        if measure == "cell_count" and radius == 720:
            details = pd.DataFrame(
                dict(
                    circle=d.areas,
                    district=d.names[d.district],
                    population=pop,
                    care=counts[:, 0],
                    day=counts[:, 1],
                    park=counts[:, 2],
                    meal=counts[:, 3],
                    priority=zero,
                    all_four=four,
                )
            )
            save(details, "inventory")
        for pct in [0, 1, 5, 10, 20]:
            lower = counts.min(axis=1)
            passes = (lower > 0 if pct == 0 else lower >= pop * pct / 100) & (pop > 0)
            z = zero[passes].sum()
            rows.append(
                dict(
                    measure=measure,
                    radius=radius,
                    cut_pct=pct,
                    population=pop.sum(),
                    priority=zero.sum(),
                    passing=passes.sum(),
                    omitted=z,
                    omitted_pct=100 * z / zero.sum(),
                    no_joint_access=(passes & (four == 0)).sum(),
                )
            )
    save(pd.DataFrame(rows), "omission")


if __name__=="__main__":describe()
