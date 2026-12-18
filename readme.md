# Sustained contraction of full-time faculty in US higher education

Risk prediction, faculty hiring and instructional allocation

[中文说明](readme_cn.md)

The study asks whether contract lengths improve forecasts of sustained faculty losses when full-time enrollment holds up, how subsequent hiring differs across tracks, and how instructional staffing and credits change. The unit is an institution and baseline fall. The hiring and staffing results describe associations. They do not identify causes, individual departures or renewals.

**Start with `python -B code/run.py check` after installation.** All final processed inputs and the saved forecasts are included. This path rebuilds the downstream analyses and renders the paper's 3 main and 11 supplementary tables and 11 figures offline. Only `train` fits the prediction models. The method, comparisons, ablations and refits use the original research outputs in this release.

## 1. Files and entry points

```text
repo/
├── readme.md
├── readme_cn.md
├── requirements.txt
├── code/
│   ├── run.py  paths.py  reporting.py  compare.py
│   ├── sources.csv  sources.py  ipeds.py  02_document.py  03_build.py
│   ├── design.py  margins.py  forests.py  dtrf.py  classical.py  inference.py
│   ├── deepening/
│   ├── tables.py
│   └── figures/
├── data/
│   ├── baseline.parquet  cohort.parquet  development.parquet  development_folds.csv
│   ├── model_inputs.parquet  predictor_dictionary.csv  sample_flow.csv
│   └── deepening/
├── results/
│   ├── prediction/
│   ├── analysis/
│   └── plot/
└── work/   (generated)
```

The tree lists the main files. `paths.py` selects the input tree and `reporting.py` resolves table and plot sources. `data/` and `results/` are reference inputs. `data/deepening/` adds the annual ledger, school-year study file, enrollment mix, activity totals and bargaining categories. `results/prediction/` contains probabilities, scores, comparisons and numerical audits. `results/analysis/` holds estimates, sample keys, matching and inference. `results/plot/` holds point and curve data. `code/deepening/` implements the extensions. Use the runner for ordered execution. It writes only under `work/`, including caches in `work/tmp/`. Repeating a command can replace its generated files. Start with an empty `work/` when switching source versions.

## 2. Environment and installation

Run all commands from `repo/` in Bash. Checked on Linux with Python 3.12.3 and CPU. Keep assertions enabled. Versions in `requirements.txt` come from the analysis environment. NumPy, pandas, PyArrow, SciPy, statsmodels and scikit-learn handle data, models and inference. Interpret supplies EBM. The runner limits numerical threads to 1 per process. No GPU, model downloads, R or LaTeX are needed.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Plots and CSV labels follow the Chinese paper. For plots, install [Noto Sans SC](https://fonts.google.com/noto/specimen/Noto+Sans+SC) Regular and Bold. `code/figures/_style.py` registers `NotoSansSC-*.ttf` under `~/.local/share/fonts/` or a directory specified by `FIGURE_FONT_DIR`. Noto Sans CJK SC, Source Han Sans SC and Microsoft YaHei are fallbacks. For example, with those TTF files in a local `fonts/` folder use `export FIGURE_FONT_DIR="$PWD/fonts"`. Source rebuilding also needs Poppler (`pdftotext` and `pdftoppm`), and downloading uses curl with `--remove-on-error` support. Only the optional Access check needs Linux `memfd_create`, `/proc`, mdbtools and enough RAM for one uncompressed database plus data frames.

## 3. Offline reproduction

```bash
python -B code/run.py check
```

This command runs `analyze`, compares the new results with the archive, and makes the tables and figures from the recomputed estimates plus the preserved method results. To use separate stages run the following commands as needed.

```bash
python -B code/run.py tables
python -B code/run.py figures
python -B code/run.py analyze
python -B code/run.py tables --fresh
python -B code/run.py figures --fresh
```

- `tables` and `figures` alone read the archive directly. `--fresh` selects the latest downstream outputs after `analyze`. Both modes retain the saved prediction experiments. The outputs are UTF-8 `work/tables/T1_1.csv` through `T3_2.csv` and `S1_1.csv` through `S11_3.csv` (one file per panel in reading order), PDF and SVG in `work/figures/` and `work/figures/supplementary/`.
- `analyze` validates the forecast and input hashes, joins outcomes, recomputes paired scores and cluster inference in `work/prediction/`, and runs the regressions, propensity matching, balance, decompositions, corrections and independent checks in `work/analysis/`. `code/figures/prepare_data.py` then produces six CSV files in `work/plot/`. It uses existing DTRF probabilities and fixed bins. It does not train any forecaster.
- To reproduce the paper's typography and rendering versions, use this **separate** environment after `check`. It only runs the plot scripts.

```bash
python3.12 -m venv .venv-fig
.venv-fig/bin/python -m pip install -r code/figures/requirements.txt
.venv-fig/bin/python -B code/run.py figures --fresh
```

## 4. Raw sources and rebuilding the inputs

No required processed input was omitted for size. Raw files stay outside the checkout. The optional rebuild uses the `group,path,url,sha256,size,downloaded` fields of [code/sources.csv](code/sources.csv). Each path is relative to `IPEDS_RAW`. Download the listed files intact, without extracting or renaming ZIP members. The SHA-256 digests refer to complete source files. The recorded download time describes the research copy.

**Data credit.** National Center for Education Statistics, US Department of Education (2013–2026), [IPEDS Complete Data Files](https://nces.ed.gov/ipeds/datacenter/DataFiles.aspx?gotoReportId=7), data years 2012–2025. Use the annual data and matching dictionaries. The [NCES file collection](https://nces.ed.gov/ipeds/complete-data-files/) and original download addresses are recorded by file. For hiring definitions see NCES, IPEDS 2021–22 Human Resources survey, Part H, and Changes to the IPEDS Data Collection Starting in 2022–23. Respect each provider's usage terms. No additional redistribution rights are assumed.

The study inventory recorded CC0 1.0 for four specific catalog entries only, [HR](https://catalog.data.gov/dataset/ipeds-human-resources-number-of-staff-by-occupational-category-faculty-and-tenure-sta-2024), [enrollment](https://catalog.data.gov/dataset/ipeds-fall-enrollment-race-ethnicity-gender-attendance-status-and-level-of-student-fa-2024), [finance](https://catalog.data.gov/dataset/ipeds-finance-private-not-for-profit-institutions-or-public-institutions-using-fasb-f-2018), [reporting status](https://catalog.data.gov/dataset/ipeds-institutional-characteristics-response-status-for-all-survey-components-2024-25). This does not establish a repository-wide license.

| Group and relative location | Files and use |
|---|---|
| `study` · `{y}/` | 2012–2024 `HD{y}`, `IC{y}`, `FLAGS{y}`, `EAP{y}`, `S{y}_SIS`, `EF{y}A`. Fiscal years ending 2012–2021 use `F1112_F1A` and `F1112_F2` through `F2021_F1A` and `F2021_F2`. Each stem has `.zip` and `_Dict.zip`. 196 files. |
| `study` · `deepening/{y}/` | 2012–2024 `S{y}_NH`, `S{y}_OC`, `EF{y}D` and `GR{y}`. 2013–2025 `EFIA{y}`, plus `HD2025` and `FLAGS2025`. The same two suffixes give 134 files. Hiring uses 2018–2024. Earlier years, retention and graduation data support the annual ledger and the full multiple-testing families. |
| `study` · `deepening/sources/NEA2022.pdf` | National Education Association, [The Benefits of Collective Bargaining in Public Education](https://www.nea.org/sites/default/files/2022-01/28263%20Benefits%20of%20Bargaining%20in%20Education%20v5.pdf), PDF page 20, July 2021 state categories. `15_law.py` uses these for additional hypotheses in the correction families. |
| `notices` · `metadata/announce{y}.html` | Seven NCES *This Week in IPEDS* pages for 2018–2024 release evidence. |
| `history` · `access/` | Four NCES `IPEDS_2018-19_Provisional.zip` through `IPEDS_2021-22_Provisional.zip` archives. 2018, 2019 and 2021 use the specified Internet Archive captures. 2020 uses NCES directly. |

For a new download, use an empty dedicated directory outside `repo/`. If the files are already present, set `IPEDS_RAW` to the existing directory and skip the download commands. `sources.py curl` emits a configuration on standard output. Only the separate curl command writes raw downloads. Run from the same shell. Stop on any error.

```bash
export IPEDS_RAW="$(cd .. && pwd)/ipeds_raw"
mkdir -p "$IPEDS_RAW"
python -B code/sources.py list study
download_ipeds_group() {
    python -B code/sources.py curl "$1" | (
        cd "$IPEDS_RAW" && curl --config - --create-dirs --location --fail --fail-early --retry 3 --remove-on-error
    )
}
download_ipeds_group study
python -B code/sources.py check study
python -B code/run.py build
python -B code/run.py check --rebuilt
```

`build` verifies 331 sources. `02_document` and `03_build` read the dictionaries, check identities and link a baseline, labels and development sample. `08_vintage_check` checks aggregates. `28_rebuild_features` and `folds` rebuild the unscaled matrix and school splits. `14_recheck` writes `work/prediction/independent_raw_check.csv`. `deepening/03_sources`, `04_ledger`, `04b_complete`, `06_demand`, `15_law` and `20_activity` assemble the linked extensions. The runner compares 20 files in `work/data/` with `data/` byte for byte. Additional intermediate joins and audits stay in `work/`. `--rebuilt` uses these inputs with the original forecasts.

After `build`, the two optional audits can run independently.

```bash
download_ipeds_group notices
python -B code/run.py notices
download_ipeds_group history
python -B code/run.py history --rebuilt
```

`08_availability.py` reconstructs and compares `work/data/release_evidence.csv` and `rolling_dates.csv`. `20_access.py` and `22_crosswalk.py` use the study ZIPs and in-memory provisional databases to write `work/prediction/access_*.csv`. The historical `access_sources.csv` recorded a `data/raw/` path prefix. The new report uses paths relative to `IPEDS_RAW`. Updated downloads, HTML changes and unavailable snapshots can prevent exact reconstruction. The digest check stops on a different version. Obtain the matching vintage or use the included processed files for the offline path. Do not substitute revised `_rv` records.

## 5. Cohort, variables and time order

- Join on `UNITID,year` across the 50 states and DC. The 63,917 directory records for 2013–2021 include repeated schools and overlapping follow-ups. Keep active degree-granting Title IV four-year or higher public and private nonprofit institutions (`SECTOR` 1/2) with a tenure system, F ≥ 50 and positive J, N, S. Require independent HR, enrollment and finance reporting, stable state, sector and reporting scope in both baseline years, consecutive 12-month fiscal years and consistent accounting forms. Check flags and identities, exclude imputations and infer a structural zero only when totals establish it. See `eligibility_by_school.csv`, `sample_flow.csv`, `measurement_audit.csv`, `sis_crosscheck.csv` and `source_totals.csv` under `data/`.
- November 1 full-time instructional staff with faculty status F = J + N. J = tenured T + on-track K. N = annual + shorter than annual + other (multiyear or indefinite). `share_annual` and `share_short` use N as denominator. `Q10` is ten times their sum. Use `EAPCAT/EAPFT`, `FACSTAT/SISTOTL` and full-time undergraduate plus graduate S from `EFALEVEL=21, EFTOTLT`. `tuition,state,instruction` are net tuition, state appropriations and instructional spending in current dollars. `ipeds.py` maps F1A/F2 and flags. See `field_dictionary.csv`, `category_dictionary.csv` and `predictor_dictionary.csv`.
- `baseline.parquet` holds 10,537 eligible rows from 1,300 institutions. `cohort.parquet` adds follow-up. For fall b, set Y = 1 if `100 max(F₂,F₃) ≤ 95 F₀` **and** `100 min(S₂,S₃) ≥ 98 S₀`. Subscripts are years since b. Unknown outcomes for 278 records remain missing after linkage and coverage checks. Of 10,259 scorable rows at 1,284 institutions, 368 at 254 schools qualify. The 4,681 meeting the student threshold underpin the retrospective comparisons. `F_margin,S_margin` store fractional changes. The model uses percentage-point distances f = 95 − 100 Fmax/F and s = 100 Smin/S − 98, calculated only for training outcomes.
- `development.parquet` uses 2013–2015. `development_folds.csv` fixes five disjoint institution folds (`GroupKFold`, seed 631213). Of 3,438 observations at 1,200 institutions, 504 meet the F criterion, 1,908 the S criterion and 107 both. The product of the two rates is 8.14% and the observed joint rate is 3.11%. Each forecast for b = 2018–2021 is dated June 30 of b+2 and uses known training outcomes from baselines 2013 through b−3. Features use only b and b−1. Of 4,678 issued forecasts, 142 lack labels. Scoring uses 4,536 rows at 1,203 schools with 174 events. 96.47% of issued forecasts concern previously seen institutions. There are 155 scorable unseen cases with 14 events.

## 6. DTRF, comparisons and optional training

`design.py` transforms 38 base variables using log1p, symmetric growth, shares and asinh of thousands of nominal dollars. Add zero, one or two contract shares. Clip designated continuous features at the training 0.5th and 99.5th percentiles and standardize using training statistics. `model_inputs.parquet` is the independent unscaled reconstruction for `29_replay_dtrf.py`. `dtrf.py`, `forests.py` and `margins.py` implement the dual-threshold risk forest. `Mabcd` records four switches, 1 for enabled.

- A adds nine recent-change measures to the forest. B fits 500 trees with minimum leaf size 30, square-root candidate count and joint targets Y and `clip(0.5 + min(f,s)/10,0,1)`. Prediction uses the Y output.
- C couples marginal logistic probabilities with a common odds ratio matching training event frequency. With C off, the expert predicts the joint event directly. D averages logistic slopes at −5, 0 and +5 points and recenters intercepts at the target prevalences. Ridge C = 0.01. The final probability is 0.75 forest + 0.25 expert. See `forecasts.json` for thresholds, seed and hashes.

**Optional and computationally expensive. This branch was not rerun for delivery.** The following commands use the bundled inputs. Append `--rebuilt` to both after rebuilding if desired. Keep `work/training/` separate across code or data versions because the refit routine verifies the identity of partial results.

```bash
python -B code/run.py train --jobs 1
python -B code/run.py check --trained
```

The first command writes to `work/training/`. `04_classics` selects by pooled out-of-fold Brier across 52 configurations in `classical.py`. `07_validate` computes the 16 ablations including the complete model, the branch and coupling alternatives and five reported mixtures from the same branch predictions. `24_common_features` repeats selection with A shared. `feature_audit` fixes the candidate count. `09_forecast` issues probabilities before joining labels. `10_evaluate`, `11_diagnostics`, `16_candidates` and `25_method_intervals` produce scores, calibration, equal-candidate tests and method intervals. `12_refit` and `export_refits` produce forecasts and sample multiplicities. `29_replay_dtrf` independently reconstructs the fitted probabilities. The second command evaluates newly trained outputs against the archive. Exact agreement of refitted models across software and hardware has not been tested.

## 7. Paper crosswalk and interpretation

In the tables below P = `results/prediction/`, A = `results/analysis/`, G = `results/plot/`. T denotes a main table. S denotes a supplementary table. Every figure has its own script `code/figures/fig<number>_*.py`, including the S prefix for supplemental figures. `code/tables.py` constructs all table panels. Within the CSV files use full precision for calculations and round only for presentation. To inspect an estimate, for example, run

```bash
python -B -c "import pandas as pd; d=pd.read_csv('results/analysis/paper_results.csv'); print(d.loc[d.id.eq('II1'), ['spec','n','schools','estimate','lo','hi','holm']])"
```

### Forecasts and loss differences

| Paper | Sources and code | Reading the result |
|---|---|---|
| T1 | `data/development.parquet`, P `coverage.json`, A `paper_results.csv`, `paper_samples.parquet` | Development plus main rows I1, II1, IV2, III2, III1 and III5. Read `n` as school-years and `schools` as distinct institutions. |
| T2, S1 | P `training_manifest.csv`, `validation.csv`, `issued_*.parquet`, `oot_performance.csv`, `method_intervals.csv`, `11_diagnostics`, `25_method_intervals` | Pooled DTRF Brier 0.02972827 in development and 0.03674162 out of time. Filter `period=oot` and multiply R and `R_bonf_*` by 100. Only RF clears zero among six simultaneous comparisons, 0.486% [0.029, 0.962]. EBM AUC 0.6205. Annual DTRF counts 1,143/1,134/1,132/1,127. |
| T3 | P `validation_predictions.parquet`, `validation.csv`, `method_intervals.csv`, `07_validate` | `M0000`–`M1111`, `tree_only`, `expert_only`, `alt_rate_product`, `alt_symmetric_chain`. Removing A/B/C/D separately raises Brier by 0.00007435/0.00002125/0.00005655/0.00000976. Advantage over the calibrated product 0.008% [−0.090, 0.107], descriptive development interval. |
| S2 | P `classics_*`, `shared_features_*`, `fusion_grid.csv`, `fusion_oof.parquet`, `candidate_audit.json`, `04_classics`, `24_common_features`, `feature_audit` | Six families, both grids and fold predictions. Sharing A reduces the RF contrast from 0.395% to 0.267%. The five mixtures use `w` for the logistic branch. With seven candidates, dropping A costs 0.00003787. |
| Fig. S1, S1 | P `calibration_deciles.csv`, `paired_predictions.parquet`, G `rq1_dtrf_period.csv`, `rq1_precision_recall.csv`, `rq1_calibration.csv`, `rq1_ranking.csv` | Prevalence 3.84%, AP 6.20% [4.61, 8.41], AUC 0.6173 [0.570, 0.663]. Fixed probability deciles and 4,000 institution resamples, seed 631213. |
| Fig. 1, S3 | P `inference.csv`, `school_bootstrap.npz`, A `I_scores.csv`, `I1`, `10_evaluate`, `inference.py`, `02_metrics` | Main Brier 0.03675458 → 0.03674162, D = 0.00001296 (SE 0.00001736), R = 0.0353%, 95% [−0.0572, 0.1257], 90% [−0.0439, 0.1116]. Difference p = 0.4556 (0.456 in S3). Holm equivalence p = 1.80e−22. Log loss improves 0.1733%, p = 0.196, Holm equivalence p = 4.98e−9. |
| Fig. 1, Fig. S2, S3–S4 | P `annual_and_ebm.csv`, `candidate_count_check.csv`, `candidate_count_predictions.parquet`, A `I_scores.csv`, `16_candidates` | `merged/enrollment100/faculty100` Brier improvements 0.0220/0.0275/0.0516%. At ±0.5%, log loss for faculty100 fails equivalence (p = 0.0522). Omitting 2020 gives −0.0034% Brier improvement. EBM gives 0.1038%, equal candidate counts 6 and 7 give 0.0411% and 0.0549%. |
| Fig. 1, S4 | P `refit_replicates.csv`, `refit_summary.csv`, `refit_predictions.parquet`, `refit_samples.parquet`, `12_refit` | Generator seed 812000 + replicate. Runs 1–10 vary the seed (4 positive). Runs 11–209 sample schools with multiplicities and model seed 631213 (77 positive). The two Parquets preserve 977,702 paired forecast rows and 258,700 school frequencies. |

For contract comparisons use `scenario,UNITID,year`, then `scorable`. `p0` excludes contract details and `p1` includes them. Brier is mean squared error over equally weighted school-years. D = B0 − B1 and R = D/B0. `R_pct` and `improve_pct` already use percent. Natural-log loss uses nats. For Brier, the 95% interval uses 20,000 paired institution resamples with seed 631213. The 90% interval and log-loss intervals invert cluster tests of the mean of `loss0 − loss1 − r × loss0`. Equivalence takes the larger one-sided p at ±1% or ±0.5%. See `inference.adjust` for the main pair, separate three-check families and wider Holm corrections. `school_bootstrap.npz` contains only D and R draws for five comparisons.

### Hiring, instructional allocation and audits

A `paper_results.csv` contains 15 IDs × 4 specifications. Filter by `id,spec` or `role=main`. `paper_samples.parquet` adds `UNITID,year`. `unit`, `comparison0/1`, `g0_estimate/g1_estimate`, `estimate,se,lo,hi` and `p,holm,holm44,holm77` separate units, groups, contrasts and adjustments. `source` refers to a generated file in `work/analysis/`, `script` to `code/deepening/`. `30_registry.py` uses `all_77.csv`'s 13 families, including the 44 school-type tests. Additional tests are retained to reproduce adjusted p-values. `stage` identifies prespecified and exploratory work. Unless indicated, use CR1 by institution, t with G−1 degrees of freedom and two-sided 95% intervals. Ratios use Fieller inversion with the numerator–denominator covariance.

| Paper | Sources and code | Reading the result |
|---|---|---|
| Fig. 2, S8 | II1–II3, A `paper_ratios.csv`, `05_process`, `23_flow_audit` | 2017–2021, 2,140 rows/853 schools, 216 events. Adjusted annual hires per 100 baseline F, years 1–3. Event 5.645 vs other student-qualified 8.577. Gap −2.932 [−3.472, −2.393], split into N −1.819 and J −1.114. Shortfall 2.932 of net loss gap 5.886, residual 2.954, share 49.82% [41.84, 57.80]. |
| Fig. 2, Fig. S4, S9 | II5–II6, A `paper_hire_components.csv`, `25_flow_change`, `08_process_follow` | 2018–2021 change relative to baseline, 1,692 rows/771 schools. Gap −1.995, event group −0.466 with interval crossing zero. Annual or shorter versus other N contracts, −1.645 − (−0.173) = −1.472 per 100 F. |
| Fig. 3, S9 | II7, G `rq3_contract_points.csv`, `08_process_follow`, `prepare_data.py` | At least 10 N hires over three years, 127 event rows/100 schools. Partial regression slope +7.126 [5.805, 8.446] percentage points per 10-point rise in the baseline contract share. |
| Fig. 4, S10 | II4, IV1–IV2, G `rq3_paired_rates.csv`, `05_process`, `16_groups`, `18_group_follow` | Each track starts with ≥10. Per 100 in its own track, 196 event rows/153 schools, N 12.945 − J 3.802 = 9.143. Year-adjusted doctoral (Carnegie 15–17) contrast −6.714 in 1,968 rows/786 schools, −6.619 with CCBASIC. Private nonprofit vs public +4.345 in 1,972 rows/787 schools, alternate clustering by 50 states. |
| Fig. S3, S5 | A `III_*`, `IIIc_*`, `matching.py`, `10_balance`, `11_events`, `21_activity_match`, `26_rebalance` | See `*_support.csv`, `*_balance.csv`, `*_pairs.parquet`, `*_weights.parquet`, `III_event_paths.csv` and `IIIc_paths.csv`. Matched event/control counts for staffing 358/1,026, ratio 318/942, credits 163/491. All three final maximum absolute standardized differences < 0.001. |
| Fig. 5, S6–S7 | III2–III4, A `III_parts.csv`, `paper_ratios.csv`, `11_events`, `12_mechanisms` | 1,384 rows/720 schools. Part-time equivalent share +3.661 points [2.583, 4.739]. Full-time component 2.800 averaging both substitution orders (2.719, 2.882), 76.49% [60.50, 104.81]. Part-time component 0.861. Difference in the decline of N/F +2.737 points. |
| Fig. 6, S6 | III1, III5, A `paper_results.csv`, `11_events`, `22_activity_effects` | Official `STUFACR` +0.649 [0.397, 0.901] student equivalents per staff equivalent in 1,260 rows/684 schools. Of 5,381 comparable credit rows, 654 at 378 schools enter the main comparison. +10.320 log points [7.719, 12.920] converts to +10.87% via 100 × (exp(estimate/100) − 1). |
| Fig. S5, S11 | A `influence_values.csv`, `influence_summary.csv`, `audit_estimates.csv`, `audit_memberships.csv`, `audit_ratios.csv`, `31_independent`, `32_identity_check`, `44_influence` | 15 main analyses, 10,434 school deletions holding predictions, selected samples and matching weights fixed. Largest absolute shift 0.615 full-sample standard errors in III3. |
| S11 | P `independent_raw_check.csv`, `access_*.csv`, `independent_model_check.csv`, `independent_probabilities.parquet`, `reproduction_check.csv`, `independent_inference_check.csv`, `bootstrap_recheck.json` | Source audits, historical independent model replay and original file comparison, paired-loss checks. See the separate verification statuses below. |

**Hiring.** `SNHCAT/HRTOTLT` records permanent-position hires, excluding return from sabbatical and contracts below nine months. From 2022 inclusion also requires presence on the November 1 payroll. Other student-qualified rows include one-fall declines. `models.py` implements year, region, sector, medical, size, staffing, contract and financial controls, with group levels evaluated at pooled means. `two_year` shortens the window. `strict` requires no enrollment decline. `large20/large` require F ≥ 100 and each track ≥ 20/10. `min20` requires each track ≥ 20. `bounded` caps both student totals at 105% of baseline. `two_pre` averages two baseline hire counts. `twenty` requires 20 N hires.

**Matching.** Controls exceed 95% of baseline F in both target falls. Require the prior, baseline and both target values. Within year and sector use propensity logits (L2, C = 0.2), a 0.25 SD caliper and up to five nearest neighbors by standardized Euclidean distance with replacement. Each event has weight one, divided among its controls. If the maximum absolute standardized difference exceeds 0.10, rebalance by entropy with penalty 0.0001 and preserve stratum totals. Compare (X₂ + X₃)/2 − X₀ with stratum fixed effects. `all_controls` reweights all eligible controls. `growth` includes realized enrollment changes for retrospective checks only. Year 1 paths are descriptive.

Use W = `all_FT` and P = `PT` for instructional staff including those without faculty status. The ledger column `P` itself denotes change. Staff equivalents E = W + P/3 and the part-time share is 100 P/(3W + P). Official fall ratios use the published definition. July–June EFIA uses `CDACTUA` and `CDACTGA` credits matched to the starting fall, consistent calendars, credit-only reporting, zero professional-practice doctoral FTE and compatible credit/FTE counts. Convert quarter credits by 2/3, then use 100 ln(credits/E).

## 8. Checks completed and remaining limits

**Executed here**

- `build`, `notices` and `history` read the original local archive without modifying it. All 342 manifest entries matched their digests. The 20 analysis inputs and two release files matched the bundled data byte for byte. The independent raw check found zero discrepancies in 346,609 items. All 32 Access tables agreed across 7,316,605 field pairs (6,140,195 present and 1,176,410 jointly missing).
- Ran the offline and rebuilt-input workflows, including `check` and `check --rebuilt`. `compare.py` verified coverage, grouped folds, paired scores, 32 downstream tables, the independent bootstrap audit and arrays of school draws. The default numeric comparison uses relative tolerance 1e−8 and absolute tolerance 1e−10, with additional checks on p-values and draws. Independent checks of 100,000 pairs of bootstrap statistics and 20 score endpoints differed by at most 4.74e−17 and 2.43e−13. The 60 analysis samples agreed on keys. The maximum independent numerical discrepancy was 5.78e−12. School deletion and Fieller checks ran.
- Compared 43 panels (338 rows) with `main.tex` and `supplementary_material.tex` at the reported precision. The 2,275 directly compared numerical tokens agreed. S2 parameter labels are expanded in the CSV. S11 gives the numerical error below the paper's bound and an explicit count for identical files. The 2020 log improvement 0.520472…% rounds to 0.520% in the text and 0.5205% in S4. No correction was applied.
- Fig. 3 partial residuals differed by at most 1.92e−13, consistent with floating-point variation. With the paper environment (Matplotlib 3.11.2 and Noto Sans SC), all 11 redrawn PDFs matched the paper references pixel for pixel when rasterized at 125 dpi. Matplotlib 3.10.3 in the analysis environment produced small rendering differences. The paper comparisons were performed locally. The distributed `check` compares numerical outputs with `results/` and regenerates figures and tables without needing the manuscripts.

**Reused and unverified steps**

- No predictive training, tuning, comparative experiment, ablation, candidate-count refit, repeated fit or independent model replay was rerun. Tables using those values were checked against the paper by reading the original outputs. The 41 fits and 43,394 probabilities (maximum difference 2.8011441236e−8) and 307 byte-identical files in S11 describe historical checks. The paths in `reproduction_check.csv` identify the original comparison set. This release has a different file inventory. For S2 the historical fixed-seven, A-off diagnostic retained only pooled and fold scores and a probability digest. The optional training code also exports `candidate_dev_predictions.parquet` for future runs.
- The URL-to-path mapping was checked. Fresh remote downloads and installation into a new environment were not tested. 2018 and 2021 provisional captures postdate their forecast dates. The 2019 capture predates its forecast and the 2020 direct file has no capture date. File timestamps cannot prove release dates. See `data/vintages.csv`, `rolling_dates.csv` and P `access_sources.csv`. Exact as-of reporting states cannot be guaranteed.
