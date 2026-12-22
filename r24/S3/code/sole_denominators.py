"""Compare the population with exactly one walkable site with the older population at large.

Use the S2 settlement counts and the S3 site histories. Counts are weights. None
of the leave-one-out comparisons refits the lists or pools draws between cities.
"""
from collections import defaultdict
import csv
import math
from pathlib import Path
import sys

GROUPS = {"rural": "Rural", "town": "Town or semi-dense", "urban": "Urban centre"}
SCORES = ("direct", "network")
HUNAN = ("Changsha", "Zhuzhou", "Xiangtan")
OTHER = ("Wuhan", "Nanchang")
CITIES = HUNAN + OTHER


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    assert math.isclose(a, b, rel_tol=2e-10, abs_tol=2e-5), (a, b)


def input_records(s2, folder):
    geography = read(s2 / "results/municipal_geographies.csv")
    groups = {(r["city"], r["settlement"]): r for r in geography}
    assert len(groups) == len(geography) == len(GROUPS) * len(CITIES)
    sample = read(s2 / "results/municipal_sample.csv")
    sizes = {r["city"]: int(r["locations"]) for r in sample}
    sites = defaultdict(list)
    for row in read(folder / "sole_sites.csv"):
        sites[row["city"]].append(row)
        close(math.fsum(float(row[k]) for k in (*GROUPS, "water")), float(row["alone"]))
        assert int(row["direct_O"]) == int(row["network_O"]) > 0
        for score in SCORES:
            lower = [int(row[f"{score}_{m}"]) for m in "GDN"]
            assert 0 <= max(lower) <= int(row[f"{score}_any"]) <= int(row[f"{score}_O"])
            assert int(row[f"{score}_any"]) <= sum(lower)
    assert set(sites) == set(CITIES) == set(sizes)
    totals = {(r["city"], r["test"]): r for r in read(folder / "sole_counts.csv")}
    items = {}
    for city in CITIES:
        rows = sites[city]
        assert len(rows) == sizes[city] and {int(r["site"]) for r in rows} == set(range(sizes[city]))
        for group, name in GROUPS.items():
            g = groups[city, name]
            older, reachable, one = (float(g[k]) for k in ("older", "with_option", "one"))
            assert 0 < one <= reachable <= older
            close(one, math.fsum(float(r[group]) for r in rows))
            close(one, float(totals[city, "sole"][group]))
            for score in SCORES:
                omitted = math.fsum(float(r[group]) for r in rows
                                    if all(int(r[f"{score}_{m}"]) == 0 for m in "GDN"))
                close(omitted, float(totals[city, score][group]))
                assert 0 <= omitted <= one + 2e-5
                items[city, group, score] = (older, reachable, one, omitted)
    return items


def tabulate(data):
    samples = {c: (c,) for c in CITIES}
    samples.update({"All": CITIES, "Hunan": HUNAN, "Outside Hunan": OTHER})
    samples.update({"Without " + c: tuple(z for z in CITIES if z != c) for c in CITIES})
    result = []
    for scope, cities in samples.items():
        for score in SCORES:
            for group in GROUPS:
                series = [data[c, group, score] for c in cities]
                older, reachable, one, omitted = map(math.fsum, zip(*series))
                row = dict(scope=scope, count=len(cities), score=score, group=group,
                           older=older, with_option=reachable, one=one,
                           no_option=older-reachable, omitted=omitted,
                           one_pct=100*one/older, no_option_pct=100*(older-reachable)/older)
                for j, key in enumerate(("all", "covered", "sole")):
                    row[key+"_pct"] = 100*omitted/math.fsum(r[j] for r in series)
                    row["mean_"+key+"_pct"] = 100*math.fsum(r[3]/r[j] for r in series)/len(cities)
                close(row["all_pct"], row["one_pct"] * row["sole_pct"] / 100)
                assert 0 <= row["all_pct"] <= row["covered_pct"] <= row["sole_pct"] + 1e-7
                result.append(row)
    index = {(r["scope"], r["score"], r["group"]): r for r in result}
    for score in SCORES:
        for group in GROUPS:
            total = index["All", score, group]
            for field in ("older", "with_option", "one", "omitted", "no_option"):
                for city in CITIES:
                    close(total[field], index[city, score, group][field] +
                          index["Without " + city, score, group][field])
                close(total[field], index["Hunan", score, group][field] +
                      index["Outside Hunan", score, group][field])
    return result


if __name__ == "__main__":
    parent, folder = map(Path, sys.argv[1:])
    output = tabulate(input_records(parent, folder))
    with (folder / "sole_denominators.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print("Reconciled", len(output), "settlement, score and municipal comparisons.")

