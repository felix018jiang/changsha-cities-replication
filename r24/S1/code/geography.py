"""Locate selection losses in the chain from area designation to potential reach.
Re-evaluate the relative guarantees using a population-ranked alternative reference.
"""

import argparse
import time
import numpy as np
import pandas as pd
from choice import Cover
from design import BUDGET, TOL, circle, context, data, options, save, splits, test_protection, top


def geography(c, tag, rep):
    d = c.d
    options_, k, _ = options(c)
    areas = {"inventory": ~c.passage, "circles": top(c.unserved, k)}
    for key, scores in [("population", c.pop), ("meal", c.mealgap), ("share", c.unserved / c.pop)]:
        a, count = circle(scores, c.near, c.cap)
        areas[key] = top(scores, count)
    for key, selected in areas.items():
        a = c.near[selected].any(axis=0)
        if key in options_:
            assert np.array_equal(a, options_[key])
        within = selected[c.reachable[c.zloc > 0]]
        covered = c.model.reach(np.flatnonzero(a))
        # If an origin is in a designated circle and can walk to a candidate,
        # that candidate must be in its straight-line buffer.
        assert not np.any(within & ~covered)
        v = c.model.solve(BUDGET, a)[2] if key == "share" else np.nan
        for j, name in enumerate(d.names):
            h = c.home == j
            g = d.district == j
            yield dict(
                design=tag,
                rep=rep,
                rule=key,
                region=name,
                circles=int(selected[g].sum()),
                priority=c.unserved[g].sum(),
                designated=c.unserved[g & selected].sum(),
                reachable=c.w[h].sum(),
                reachable_inside=c.w[h & within].sum(),
                reachable_outside=c.w[h & ~within & covered].sum(),
                ceiling=c.w[h & covered].sum(),
                reviewed=a.sum(),
                share_screen_total=v,
            )


def benchmark(c, tag, rep):
    opts, _, _ = options(c)
    n = opts["circles"].sum()
    alt, _ = circle(c.pop, c.near, n, last=c.score)
    model = c.model
    _, ref, v = model.solve(BUDGET, alt)
    _, _, extra = model.solve(BUDGET, alt, score=c.w * ~ref, floor=(c.w, v))
    if extra > TOL:
        entire = Cover(c.incidence, c.zloc)
        _, refm, total = entire.solve(BUDGET, alt, score=c.mloc, floor=(c.zloc, v))
        ref = refm[c.zloc > 0]
        _, _, extra = entire.solve(
            BUDGET, alt, score=c.zloc * ~refm, floor=[(c.zloc, v), (c.mloc, total)]
        )
    assert extra < TOL
    for key in ["circles", "addresses", "nominated"]:
        a = opts[key]
        f = test_protection(c, a, ref)
        yield dict(design=tag, rep=rep, rule=key, reviewed=n, population_reference=v, **f)


def run(tag):
    d = data("stations" if tag == "stations" else "registry")
    it = [(0, None)] if tag == "stations" else splits("pooled" if tag == "pooled" else "stratified")
    rows = []
    secondary = []
    start = time.monotonic()
    for rep, held in it:
        c = context(d, held)
        rows.extend(geography(c, tag, rep))
        secondary.extend(benchmark(c, tag, rep))
        if rep % 20 == 0:
            print(tag, rep, round(time.monotonic() - start, 1), flush=True)
    save(pd.DataFrame(rows), "designation_" + tag)
    save(pd.DataFrame(secondary).drop(columns=["protected_loss"]), "population_" + tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["720", "pooled", "stations"])
    run(p.parse_args().tag)
