# Reproducing R24

## 1. Verify the checkout

Use Python 3.12 with assertions enabled. Run commands from the repository root. The first command needs only the Python standard library.

```sh
python -I -S -B verify_integrity.py
```

This verifies the checkout file digests and the source archive digests of the retained analytical files. It also runs the [independent facility checker](r24/S2/code/check_institutional.py). The versioned archive checksum is in [release/Replication_Package.zip.sha256](release/Replication_Package.zip.sha256).

## 2. Reproduce the summary results

The repository includes a compact working set of inputs. The pinned environment is provided for users who also want to run the underlying solvers.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B replicate.py
```

The summary run needs only NumPy and pandas beyond the standard library. It checks two table collections, 515 underlying measures and the Changsha equal-budget comparisons. The independent provider check evaluates all eight-place lists from 14 county canteens and all nine-place lists from 16 Wuhan institutions. The county test requires a contributing facility with an assessment in each area. Adding a four-quarter history condition changes the count of qualifying lists from 231 to zero. Allowing one exception restores 60. The Wuhan test has 79 qualifying lists at 90% of the best same-size volume.

For statistical figures and the conceptual diagram, run `python -B r24/figures.py`. The command writes new files under `r24/display/`, `r24/artwork/` and `r24/checks/`. It does not alter the reference PDFs in [figures/](figures/README.md). Figure 2 requires separate geographic layers and the project layout documented in the [map source](r24/map_source/location.py). Font metrics can vary between systems.

## 3. Replay the full numerical archive

Download [Replication_Package.zip](https://github.com/felix018jiang/changsha-cities-replication/releases/download/v3.0.0/Replication_Package.zip) to the repository root. The GitHub-generated source downloads contain the compact checkout. Solver replays require the larger asset. Use a new extraction directory and retain free space for temporary comparisons.

```sh
python -I -S -B verify_integrity.py --archive Replication_Package.zip
python -m zipfile -e Replication_Package.zip reproduced
cd reproduced
python -B verify.py --tables
python -B S1/code/article_checks.py
python -B S2/code/verify.py operations
python -B S2/code/verify.py notice
python -B S3/code/replay.py S2 --rebuild
```

The archive contains 2,146 files, including 365 NumPy archives and 1,398 CSV files. It expands to about 410 MB. The grouped inputs and solver results use different directory manifests from the checkout. Run the final commands inside the extracted directory. Preserve the archive unmodified.

The operating check rebuilds township comparisons and links public facility states to walking profiles. The notice check tests the Wuhan grouping comparison. The S3 rebuild compares 28 tables against the frozen results. The comparison uses the numerical tolerances in [replay.py](r24/S3/code/replay.py). The [validation record](validation/replication_report.json) lists the completed checks for this archive digest.

## 4. Optional analyses and limits

Additional groups include `python -B S2/code/verify.py changsha`, `python -B S2/code/verify.py municipal` and `python -B S2/code/verify.py ceilings`. Use these only in the extracted full archive. Some analyses write intermediate files or rerun optimisation and may take substantially longer. The recorded validation covers the named runs, not every optional scenario.

The numerical replay starts with grouped opportunities. Reconstructing all geographic inputs from original roads, grids, polygons and historical registers is a separate task. [Sources and access](DATA_SOURCES.md) explains those dependencies.
