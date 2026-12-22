# Reading the data

Paths below start in [r24/](r24/) in the Git checkout and at the root of the full release archive. CSV files use UTF-8. Blank cells can indicate an unavailable score or an inapplicable test. Preserve these blanks. A zero has a different meaning.

## Recruitment and spatial access

| Field | Interpretation |
|---|---|
| `rep` | Register partition. In the Changsha example, 0 denotes a register-year split. The main repeated comparisons use 1–200. Pair results on the same scenario and partition. |
| `circle`, `district`, `city` | Analytical planning area, residential jurisdiction and municipality. The Changsha municipal analysis extends beyond the 400-circle footprint. |
| `M`, `Z` | M includes older residents without a baseline meal venue in walking range. Z is the subset also lacking primary care, daytime activity and park access. |
| `menu`, `rule` | In the spatial comparisons G groups venues, D ranks individual addresses, N takes nominations and O opens review to all candidates. Some tables use the long forms. Grouping units and nomination quotas depend on the experiment. |
| `candidates`, `reviews`, `openings` | Eligible locations, places available for consideration, and maximum number of selected sites. A review slot does not guarantee an opening. |
| `positive`, `initial`, `robust` | In municipal summaries these count partitions with a positive minimum, successful lists and lists that survive any single refusal with reselection. Read within one promise and municipality. |
| `level`, `passes`, `can_relist`, `open_fails` | In municipal floor comparisons, the common gain per thousand unserved residents and the counts of successes, repairable failures and failures under open review. |

Population weights can be fractional. The principal walking standard is 720 metres. Counts of partitions describe sensitivity to dividing a fixed register. They do not estimate a probability that a provider will sign a contract.

- [S1 circle inventory](r24/S1/results/inventory.csv) gives population and reach by service. A service can reach someone in a circle even when many residents cannot reach it.
- [S1 equal-budget results](r24/S1/results/extensions.csv) distinguish the stratified, pooled and broader-priority experiments. [S2 minimum replacements](r24/S2/results/nominated_minimum_checked.csv) stores the feasible number of changes, lower bound and proof status.
- [S2 municipal sample](r24/S2/results/municipal_sample.csv) contains budgets and settlement coverage. [Municipal agreements](r24/S2/results/municipal_agreements.csv) separates promises. Use the rural promise for the combined territorial test.
- [S3 sole sites](r24/S3/results/sole_sites.csv) compares direct and network scores. A persistent omission means the location never entered a limited list when available as a candidate. The [denominator table](r24/S3/results/sole_denominators.csv) uses `omitted / one` for `sole_pct` and `omitted / older` for `all_pct`, each multiplied by 100. The `no_option_pct` denominator is also `older`. Use scope `All` for pooled population weights.

## Public institution tables

Identifiers denote facilities or grouped spatial units. Keep their prefixes. A record in a rural notice can recur under the same name without establishing continuous operation.

| File within S2 | Fields and units |
|---|---|
| [data/county_sites.csv](r24/S2/data/county_sites.csv) | `site` identifies the institution, `area` its management area and `listed_april` membership in the April 2026 roster. |
| [data/county_totals.csv](r24/S2/data/county_totals.csv) | One printed facility line per quarter. `reported_orders` is the published aggregate count of subsidised visits. `reported_CNY` is the subsidy in yuan. The printed total repeats across rows and must not be summed. |
| [data/county_assessments.csv](r24/S2/data/county_assessments.csv) | The quarter identifies the assessment round. Read `state` alongside `score`. Prior history and proposed awards come from [previous assessments](r24/S2/data/county_previous.csv) and the [annual table](r24/S2/data/county_annual.csv). |
| [results/institution_orders.csv](r24/S2/results/institution_orders.csv) | The signal is always `Published`. The `reverse` flag changes the tie order. `volume` counts third-quarter visits, `areas` counts areas contributing visits, and `scored` requires a contributor with a September assessment. |
| [results/institution_screens.csv](r24/S2/results/institution_screens.csv) | For the history comparison select `April`, `Also scored`, `Normalised`. `full_best` is the best same-size volume. `min_total` is 90% rounded up. `achievable` counts qualifying lists. `minimum` and `plans` give the minimum exceptions and associated list count. |
| [results/linked_walks.csv](r24/S2/results/linked_walks.csv) | For `July out`, `only_of_covered` divides the affected population by those already within walking range. [Municipal outcomes](r24/S2/results/linked_outcomes.csv) use unchanged baselines and targets. |
| [results/township_summary.csv](r24/S2/results/township_summary.csv) | `earlier` and `later` identify the notice pair. `min_towns` and `max_towns` bound represented townships across tied rankings. |
| [results/wuhan_attendance.csv](r24/S2/results/wuhan_attendance.csv) | WH codes identify institutions. `approved_visits` is the 2025 institutional total. [Published sets](r24/S2/results/published_sets.csv) count all possible lists, qualifying lists and common facilities. [Matched populations](r24/S2/results/evidence_population.csv) give estimated walking populations and approved visits for five register matches. |

## Reference outputs

[main.json](r24/main.json) and [supplement.json](r24/supplement.json) contain two and fifteen table definitions with formatted cells, respectively. [displays.json](r24/displays.json) stores numerical values with source descriptions. Its labels R, U, V and I refer to the original circle, extended, recognition and institutional analyses. Those sources now reside in S1, S2, S3 and the institutional subset of S2. The [audit index](r24/audit/index.csv) maps the 130 retained historical tables to subject and row scope. Historical table keys are independent of current display numbering.
