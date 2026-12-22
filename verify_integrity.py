"""Offline verification of R24 distribution files and public institution tables."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "r24"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(test, explanation):
    if not test:
        raise ValueError(explanation)


def manifest(path):
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key = line[66:]
        require(len(line) > 66 and line[64:66] == "  " and key not in records,
                f"Malformed or duplicate record in {path.name}")
        records[key] = line[:64]
    return records


def tables(name):
    with (SNAPSHOT / "S2" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(archive=None):
    local = manifest(ROOT / "SHA256SUMS")
    complete = manifest(ROOT / "release/archive-files.sha256")
    release = json.loads((ROOT / "release/archive.json").read_text(encoding="utf-8"))
    require(release["data_scope"] == "INSTITUTION_ONLY", "Unknown evidence scope")
    for key, expected in local.items():
        p = ROOT / key
        require(p.resolve().is_relative_to(ROOT) and p.is_file() and not p.is_symlink(),
                f"Missing or unsafe file {key}")
        require(digest(p) == expected, f"Modified checkout file {key}")
        if key.startswith("r24/") and p.name != "SHA256SUMS.txt":
            require(complete.get(key[4:]) == expected, f"Archive mismatch for {key}")
    print(f"Verified {len(local)} checkout files and analytical provenance.", flush=True)
    if archive:
        require(digest(archive) == release["sha256"], "Unexpected release asset digest")
        with ZipFile(archive) as z:
            require(len(z.namelist()) == release["entries"] == len(complete) + 1,
                    "Unexpected archive size")
            require(set(z.namelist()) == set(complete) | {"SHA256SUMS.txt"},
                    "Unexpected archive contents")
            require(z.read("SHA256SUMS.txt") == (ROOT / "release/archive-files.sha256").read_bytes(),
                    "Archive manifest mismatch")
            for key, expected in complete.items():
                with z.open(key) as stream:
                    require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, key)
        print("Verified the complete numerical archive in place.", flush=True)

    county = {"county_" + k + ".csv" for k in
              ("annual", "assessments", "previous", "sites", "totals")}
    require({p.name for p in (SNAPSHOT / "S2/data").glob("county_*")} == county,
            "Unexpected county inputs")
    require({r["quarter"] for r in tables("data/county_totals.csv")} == {"2026Q1", "2026Q3"},
            "Unexpected subsidy period")
    require({r["signal"] for r in tables("results/institution_orders.csv")} == {"Published"},
            "Unexpected ranking source")
    require({r["scope"] for r in tables("results/published_sets.csv")} == {"Wuhan"},
            "Unexpected facility subset")
    subprocess.run([sys.executable, "-I", "-S", "-B",
                    str(SNAPSHOT / "S2/code/check_institutional.py")], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Downloaded Replication_Package.zip")
    verify(parser.parse_args().archive)
