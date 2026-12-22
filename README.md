# Recruiting neighbourhood meal providers for older people

**R24 · v3.0.0 · 22 December 2026**

[Full replication archive](https://github.com/felix018jiang/changsha-cities-replication/releases/download/v3.0.0/Replication_Package.zip) · [Release notes](https://github.com/felix018jiang/changsha-cities-replication/releases/tag/v3.0.0) · [Data dictionary](DATA_DICTIONARY.md) · [Research figures](figures/README.md) · [Source register](r24/S2/notice_register.csv)

Which neighbourhoods can a city serve if it can invite only a limited number of providers? These data and programs compare ways to form a shortlist, select sites and revise invitations when a provider declines.

| Comparison | Unit and scope | Start here |
|---|---|---|
| Neighbourhood recruitment | 400 Changsha living circles, a fixed meal register and a separate pool of 291 community care stations | [Circle inventory](r24/S1/results/inventory.csv) · [Independent hosts](r24/S2/results/proxy_hosts.csv) |
| Municipal access | Changsha, Zhuzhou, Xiangtan, Wuhan and Nanchang, including towns and rural settlements | [Budgets and populations](r24/S2/results/municipal_sample.csv) · [Denominators](r24/S3/results/sole_denominators.csv) |
| Provider eligibility | Government facility tables for Nanchang County and the Wuhan Economic and Technological Development Zone | [County screening](r24/S2/results/institution_screens.csv) · [Wuhan combinations](r24/S2/results/published_sets.csv) · [Figure 6](figures/Fig_6.pdf) |

The operating comparisons use **INSTITUTION_ONLY** data. Public rosters, assessments and aggregate subsidy tables describe facilities. One person may account for multiple visits. A modelled walking catchment describes potential access. Neither measure identifies who used a facility.

## Run a first check

From the repository root with Python 3.12, run

```sh
python -I -S -B verify_integrity.py
```

This offline check uses the standard library. It verifies the tracked release files, compares the analytical subset with the full archive manifest and enumerates 3,003 county lists and 11,440 Wuhan lists.

For the two table collections and the Changsha comparisons, use a Python environment with NumPy and pandas installed.

```sh
python -B replicate.py
```

## Choose the files you need

| Distribution | Contents |
|---|---|
| Git checkout or GitHub source download | All 187 analytical Python files, the inputs for checking 515 measures and the two table collections, 130 historical audit tables, ten single-page figures and documentation. |
| [Replication_Package.zip](https://github.com/felix018jiang/changsha-cities-replication/releases/download/v3.0.0/Replication_Package.zip) | Complete R24 numerical archive, including the grouped walking profiles, solver records and all 28 community and sole-option result tables. Use this for the full replay. |

[Reproduction instructions](REPRODUCIBILITY.md) describe the two workflows and the inputs needed to rebuild maps. The [validation record](validation/replication_report.json) identifies the tested archive by SHA-256. The paper and submission files are outside this release.

## Citation and earlier results

Use [CITATION.cff](CITATION.cff) for this version. Credit the [source datasets](DATA_SOURCES.md), including © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). See the [reuse terms](LICENSE.md) and [data availability statement](DATA_AVAILABILITY.md).

The earlier Changsha study has a different scope. Use [v2.1.0](https://github.com/felix018jiang/changsha-cities-replication/releases/tag/v2.1.0) or [v2.0.0](https://github.com/felix018jiang/changsha-cities-replication/releases/tag/v2.0.0) to reproduce those results. [Version history](CHANGELOG.md)
