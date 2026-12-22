"""Inputs and list construction for the exploratory joint-target analyses."""

from pathlib import Path
import numpy as np
import pandas as pd
from independent import K, shortlist, components, profile, costs, value_at, close
from check_sequences import scenarios
from check_repair import fill_last

OUT = Path(__file__).resolve().parents[1] / "results"
EPS = 2e-5
PP = 1e-7


def read(name):
    df = pd.read_csv(OUT / (name + ".csv"))
    return df.loc[df.rep > 0].copy()


def save(records, name):
    df = pd.DataFrame(records)
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.13g")
    return df


def candidate_order(source, pool):
    scores = np.zeros(566)
    for _, _, w, walk, air in source[4]:
        if pool.issuperset(walk):
            for j in air:
                scores[j] += w
    return scores, sorted(pool, key=lambda j: (-scores[j], j))


def grouping(source, pool, score, n):
    # Same address scores, grouped by the circle's highest local score.
    # Include a partial last group, as in the matched-budget exercise.
    groups = [sites & pool for sites in source[-1]]
    best = [max((score[j] for j in c), default=-1.0) for c in groups]
    seen = set()
    for k in sorted(range(len(groups)), key=lambda k: (-best[k], k)):
        block = groups[k] - seen
        if len(seen) + len(block) > n:
            seen.update(sorted(block, key=lambda j: (-score[j], j))[: n - len(seen)])
            break
        seen.update(block)
        if len(seen) == n:
            break
    assert len(seen) == n
    return seen
