# Master thesis: code and results

Maximilian Tuppeck

*Heterogeneous Effects in Post-Earnings-Announcement Drift: A Causal Forest Extension of the Double Machine Learning Approach*

## Overview

The code runs in five stages. Each stage only needs the output of the stages before it.

```
WRDS ──> 01-02 ──> data/raw ──> 04-13 ──> data/processed/panel_final_v2(_ALPHA)
                                                │
                                                v
                                    14-17 (Google Colab)
                                    residuals, conditional effects
                                                │
                                                v
                                    18-34 (local)
                                    tables, figures and logs in results/ and figures/
                                                │
                                                v
                                    35-36 (Google Colab)
                                    firm hold-out, sub-windows
```

| Stage | Scripts | Runs on | Input | Output |
|---|---|---|---|---|
| 1 Download | 01, 02 | local, needs a WRDS account | WRDS | `data/raw/` |
| 2 Data preparation | 04 to 13 | local | `data/raw/` | `data/processed/panel_final_v2(_ALPHA).parquet`, `scripts/kontrollliste_v2.csv` |
| 3 Estimation | 14 to 17 | Google Colab | final panels, control list | DML residuals and conditional effects in `results/` |
| 4 Analysis | 18 to 34 | local | results of stage 3, final panels; 28, 30 and 32 also the raw CRSP and Compustat files | tables, figures and logs in `results/` and `figures/` |
| 5 Firm hold-out and sub-windows | 35, 36 | Google Colab | final panels, control list, results of 16; 36 also the results of 28 and 32 | `nested_*`, `day_split_orth_v2.*` |

## Contents

```
scripts/          code 01-36, helper modules lib_inference.py and lib_sample.py, control list kontrollliste_v2.csv
results/          estimation output (marketmodel/, marketmodel_cf/: market-model CAR; noEARET/: DML without EARET)
figures/          Fig. 5.1 to 5.3 and B.1 (figA to figD)
Internetquellen/  cited online sources (PDF)
```

## Data availability

All data come from WRDS and are licensed to subscribing institutions only. The WRDS terms of use do not allow publishing them. This repository therefore contains neither `data/` nor the `.parquet` files in `results/`, which hold firm-level observations. All other results are included.

The files used in the thesis are stored in a private Hugging Face repository that is accessible to the examiners. It contains `data/raw/`, `data/processed/` and the `.parquet` files of `results/`; copied into the same folders of this repository, they allow every stage from 04 on to be rerun.

Scripts 01 and 02 download the raw data with a WRDS account, and the later scripts build every other file from there. A new download differs slightly from the files used in the thesis (see Running the code).

## Data

All data were downloaded from WRDS:

- CRSP Daily Stock File with the CRSP value-weighted index
- Compustat North America, quarterly and annual
- Global Factor Data of Jensen, Kelly and Pedersen (2023), table `contrib_global_factor.global_factor`
- CRSP-Compustat link via CUSIP (`comp.security`, `crsp.stocknames`), since the CCM link table was not available

Sample: US common stocks (share codes 10 and 11) on NYSE, AMEX and NASDAQ, earnings announcements from February 1974 to October 2024. 

| File | Content | Script |
|---|---|---|
| `raw/contrib_gf.parquet` | firm characteristics (Global Factor Data) | 01 |
| `raw/crsp_daily.parquet` | daily returns, prices, volume, market index | 02 |
| `raw/compustat_quarterly.parquet`, `raw/compustat_annual.parquet` | fundamentals | 02 |
| `raw/link_table.parquet` | CUSIP link | 02 |
| `processed/events_crsp.parquet` | return-based variables per announcement | 04 |
| `processed/events_compustat.parquet` | earnings and Compustat variables per announcement | 04 |
| `processed/green_remaining.parquet` | further characteristics of Green, Hand and Zhang (2017) | 04 |
| `processed/panel_final_neu(_ALPHA).parquet` | panel after scripts 05 to 11 (market-adjusted / market-model CAR) | 10, 11 |
| `processed/panel_final_v2(_ALPHA).parquet` | estimation panels | 13 |

## From the raw data to the final panel

The analysis runs on `panel_final_v2.parquet`, with one row per earnings announcement. Scripts 05 to 13 build this file step by step: each script takes the panel of the script before it, adds or corrects columns and saves it.

| Script | Step | Main panel | ALPHA panel |
|---|---|---|---|
| 01, 02 | download the raw data | | |
| 04 | compute the variables per announcement, still in separate files | | |
| 05 | merge all files into one panel | `panel_final` | |
| 06, 07, 08 | recompute BETA (06), correct further variables (07, 08) | `panel_final` | |
| 09 | save a copy of the panel, then switch to market-adjusted returns | `panel_final` | `panel_final_ALPHA_backup` (the copy) |
| 10 | add SUE_BT | `panel_final_neu` | `panel_final_neu_ALPHA` |
| 11 | add EAR | `panel_final_neu` | (in 13) |
| 12 | choose the controls, no new panel | | |
| 13 | match by fiscal quarter, lag controls, set the final sample | **`panel_final_v2`** | **`panel_final_v2_ALPHA`** |
| 14 to 36 | analysis | all main results | only 14, 16, 22, 23 and 33 |

From 09 on there are two panels. Their final versions contain the same announcements and differ only in the abnormal returns (CAR, EARET and RUNUP):

- Main panel: market-adjusted, return minus market return.
- ALPHA panel: market model, return minus (alpha + beta x market return), as in Hansen and Siggaard (2024). It serves as the alternative outcome.

The estimation in 14 to 17 needs only the two final panels and `scripts/kontrollliste_v2.csv` from 12.

## From the final panel to the results

Notebooks 14 to 17 estimate the models and save the results. The later scripts evaluate these saved results; only 26, 35 and 36 fit machine learning models again.

| Question | Scripts |
|---|---|
| How large is the drift on average? | 14 estimates it with double machine learning, 19 adds clustered standard errors |
| Does the drift differ between announcements? | 16 estimates one effect per announcement with the causal forest, 21 tests the differences and draws the figures |
| Which characteristics matter? | 18 projects the effects on the eight features, 23 and 24 compare firms of similar size |
| Does the forest work for firms it has not seen? | 26, 27 and 35 predict firms that were left out of the estimation |
| When does the drift occur? | 17 before and after March 2020, 28 by period and firm size, 32 and 36 by days after the announcement |
| Are the results robust? | 15 and 31 without EARET, 20 in the sample window of Hansen and Siggaard (2024), 22, 29 and 33 further checks |
| Data and tables | 25 descriptive statistics, 30 quality of the CRSP-Compustat link, 34 Table 6.1 |

The table below lists the output and the thesis section of the analysis scripts.

## Running the code

Python 3.10 with pandas, numpy, pyarrow, scipy, statsmodels, scikit-learn and matplotlib. Scripts 01 and 02 need `wrds` and a WRDS account, the forests (16, 17, 26, 35) need `econml==0.16.0`. All seeds are fixed, so the same data and package versions give the same results.

**1. Data preparation (local):** 01, 02, 04, 05, 06, 07, 08, 09, 10, 11, 12, 13 in this order (there is no script 03).

- A new WRDS download differs slightly from the stored files. To reproduce the results, start at 04 with `data/raw/` or at 14 with `data/processed/`.
- `panel_final` and `panel_final_ALPHA_backup` are intermediate files and not included.
- 04, 06 and 09 reuse `events_crsp`, `events_compustat`, `beta_weekly` and `panel_final_ALPHA_backup` if these files exist in `data/processed/`. For a full rerun, delete them first.
- 12 writes `scripts/kontrollliste_v2.csv`, which sets the controls for 13 to 17, 35 and 36.

**2. Estimation (Google Colab):** notebooks 14, 15, 16, 17.

- Copy this folder to Google Drive as `MyDrive/Datenträger` or change `DRIVE_ROOT` in step 2 (`ROOT` in cell 2 of `35_36_colab.ipynb`).
- 14 and 16 run twice: `PANEL_FILE = "panel_final_v2.parquet"`, then `"panel_final_v2_ALPHA.parquet"` (step 3).
- An interrupted run continues from its checkpoints.

**3. Analysis (local):** 18 to 34 in numerical order, started from this folder, e.g. `python scripts/18_blp.py`. 

**4. Full firm hold-out and sub-windows (Google Colab):** `35_36_colab.ipynb` runs 36 and 35.

## Outputs of scripts 14 to 36

| Script | Content | Output | Thesis |
|---|---|---|---|
| 14 | DML with lasso and random forest, both outcomes | `dml_ate_*.csv`, `dml_residuals.parquet`, `dml_summary.txt`, `marketmodel/` | 5.1 |
| 15 | DML without EARET in the controls | `noEARET/` | 5.5.2 |
| 16 | causal forest and leaf sizes, both outcomes | `cate_estimates.parquet`, `cate_feature_importance.csv`, `cate_leafsize*`, `cate_summary.txt`, `marketmodel_cf/` | 5.2 to 5.5 |
| 17 | causal forest before and after March 2020 | `cate_estimates_pre/post.parquet`, `cate_feature_importance_pre/post.csv`, `cate_regime_summary.txt` | 5.4.3 |
| 18 | best linear projection, five cluster variants, Holm | `cate_blp_v2.*` | 5.3.2 |
| 19 | average effects with HC3 and clustered standard errors | `dml_clustered_se_v2.*` | 5.1, 5.5.5, App. B |
| 20 | sample window of Hansen and Siggaard (1984 to 2020) | `hs_window_v2.*` | 5.5.4 |
| 21 | calibration, group effects, regimes, figures | `numbers_v2.txt`, `fig*.csv`, `figures/` | 5.2.2, 5.3, 5.4.3, App. B |
| 22 | correlation and VIF, H&S interactions, other learners and surprises, leaf size, multiple testing | `zusatzrechnungen_v2.txt`, csv files | 4.4, 5.1.1, 5.3.1, 5.5, App. B |
| 23 | log-scale projection, size-liquidity component, double sorts, regimes, outcome definition | `pruefung_v2.txt`, `pruefung_v2_*.csv` | 5.1.2, 5.3, App. B |
| 24 | finer size control, decades by size quartile | `pruefung_v2b.txt` | 5.3.3, App. B |
| 25 | descriptive statistics | `table_numbers_v2.txt` | 4.2, 4.4 |
| 26 | final forest refitted on four firm folds, prediction for the fifth | `cate_firm_holdout.parquet`, `firm_holdout_*` | App. C |
| 27 | forest against parametric projections on held-out firms | `horse_race_v2.*` | App. C |
| 28 | drift by period and NYSE size group | `time_nyse_v2.*`, `crsp_exchcd_by_year.parquet`, `crsp_last_date.parquet` | 5.4.1 |
| 29 | inference table, bounds within size, overlap, delisting, selectivity, market-value shares, portfolio sorts | `diagnostics_*` | 5.3.3, 5.5.4, 5.5.5, 6.3, App. B, App. D |
| 30 | quality of the CUSIP link | `cusip_link_v2.txt` | 4.1, 6.4 |
| 31 | effects with and without EARET | `noearet_v2.*` | 5.5.2, App. B |
| 32 | drift in days 2 to 5 and 6 to 61 | `day_split_v2.*`, `car_windows_v2.parquet` | 5.4.2 |
| 33 | H&S design with liquidity interactions, size deciles, calibration regression | `robustness_checks_v2.txt` | 5.1.1, 5.2.2, 5.3.1 |
| 34 | calibration ratios, Table 6.1 | `calibration_size_v2.txt` | 5.2.2, 6.3 |
| 35 | firm hold-out with the whole estimation separated | `nested_*`, `cate_nested_holdout_v2.parquet` | 5.2.2, 5.2.3, App. C |
| 36 | sub-windows with residualized outcomes | `day_split_orth_v2.*`, `car_windows_res_v2.parquet` | 5.4.2 |
| | `lib_inference.py`: moments, clustered standard errors, projection; `lib_sample.py`: forest sample of 16 for 35 and 36 | | |

