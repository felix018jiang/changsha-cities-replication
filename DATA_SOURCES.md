# Sources and transformations

| Source | Vintage and use | Reproduction record |
|---|---|---|
| Ju et al., [ASPECT v1](https://doi.org/10.6084/m9.figshare.27323106.v1) | 2020 census, 100 m population grid. The analysis combines ages 60–64 and 65 or above and allocates cell weights by overlap. | [Circle counts](r24/S1/results/inventory.csv) and [municipal sample](r24/S2/results/municipal_sample.csv). |
| Fu, [Changsha community facilities v1](https://doi.org/10.6084/m9.figshare.28468649.v1) | Living-circle geometry and 2023 facility data. Overlaps are assigned in circle identifier order. Cultural facilities are a proxy for daytime activity. | [Inventory](r24/S1/results/inventory.csv) and [map code](r24/map_source/location.py). |
| Schiavina, Melchiorri and Pesaresi, [GHS-SMOD R2023A](https://doi.org/10.2905/A0DF7A6F-49DE-46EA-9BDE-563437A6E2BA) | European Commission, Joint Research Centre. 2020 epoch, 1 km settlement classes. | [Access by settlement](r24/S3/results/sole_denominators.csv). The town group includes semi-dense settlements. |
| © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) | Parks and pedestrian links. The Changsha circle network uses the November 2026 snapshot. The wider comparisons use December 2026 extracts. | [Hunan](r24/S2/results/hunan_streets.csv), [Hubei](r24/S2/results/hubei_streets.csv) and [Jiangxi](r24/S2/results/jiangxi_streets.csv) list snapshot timestamps and digests. |
| [National eldercare service information platform](https://yanglao.mca.gov.cn/#/index/foodAreaList) | Meal directory retrieved 8 November and 17–18 December 2026. Eligibility, location and overlap checks precede partitioning. | [Register split](r24/S2/results/registry_partition.csv) and [municipal inventory](r24/S2/results/municipal_sample.csv). |
| [Changsha Civil Affairs Bureau](https://ylfw.cszhmz.cn/psp/pc/yldt_1692694093000/index.html) | 3 November 2026 care station directory. The alternative pool tests hypothetical hosts and uncertain address overlap. | [Host tests](r24/S2/results/proxy_hosts.csv). |
| [Provincial construction targets](https://www.yueyang.gov.cn/nanhu/uploadfiles/202406/2024061916211845926.pdf) | Hunan, 2024. The totals scale the opening budget in the Changsha circle exercise. | [Design and budget table](r24/main.json). |

## Institutional disclosures

The [notice register](r24/S2/notice_register.csv) lists 40 public sources with original links and translated descriptions. Its keys are local to this release. The [facility source log](r24/S2/public_sources.csv) lists publication addresses, access times and hashes. The log preserves source metadata. Only the institution-level extracts needed for the analysis enter the calculations.

- **Nanchang County.** R17, R20, R21, R23–R25 and R27 document prior assessments, the operating roster, evaluations and subsidies. R18, R19, R22 and R26 support the rural township comparison. The published first-quarter facility lines sum to one more than the printed total. Both are retained. Ranking uses the printed facility lines.
- **Wuhan development zone.** R31 gives the indicative population criterion. R32–R34 cover public proposals, facility records and the 2025 operating totals announced in 2026. Tests of a firm threshold are hypothetical.
- **Named communities.** [Publications and digests](r24/S3/data/public_sources.csv) identify the local lists used to check how recognition affects screening.

Retain the source credits and respect the terms of each provider when reusing material. See the [repository licence](LICENSE.md). Historical live-service responses, original source workbooks and raw street extracts are outside this distribution.
