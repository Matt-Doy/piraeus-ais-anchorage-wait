# Predicting Cargo Anchorage Waiting Time at the Port of Piraeus

Predicting how long a cargo vessel waits at anchorage before berthing at the Port of
Piraeus, reconstructed end-to-end from raw AIS position data.

## Executive summary

This project builds a fully transparent data pipeline that turns raw AIS vessel
positions into a clean table of cargo port calls, and then models the anchorage waiting
time before berthing. Because the dataset ships no anchorage or quay polygon — and the
official port polygon turns out to cover **none** of the cargo traffic — the operational
zones are derived empirically with a density-based (DBSCAN) method, and stops are
detected from speed and position alone (there is no navigational-status field). The
modelling dataset is engineered to be **free of temporal leakage** by construction, and
the model is evaluated with **strictly temporal** validation (train on the past, test on
the future). The honest result: a gradient-boosted model beats a median baseline by only
~3.5% in mean absolute error, congestion features explain about 30% of the model's
signal (time-of-day explains more), and even that small edge disappears when noisier data
is re-included — which is reported as a finding, not hidden.

## Business problem and why it matters

Port congestion is costly. A cargo vessel that must wait at anchorage before a berth
frees up burns fuel, delays cargo, and ties up capital. If waiting time can be
anticipated from the state of the port at arrival — how many vessels are already waiting,
how fast others have been arriving — then operators can plan berth windows, bunkering,
and onward logistics more efficiently. This project asks a focused, testable version of
that question: **at the moment a cargo vessel arrives at anchorage, can we predict how
long it will wait, and does port congestion actually help predict it?**

## Data

- **Source:** Piraeus AIS Dataset (University of Piraeus), Zenodo DOI
  [10.5281/zenodo.5562629](https://doi.org/10.5281/zenodo.5562629).
- **Period:** May 2017 – December 2019 (kinematic AIS positions).
- **Volume:** ~23.2 million cargo positions across 32 months; 6,264 reconstructed cargo
  port calls, of which 397 have an observed anchorage wait.
- **Schema note:** timestamps are epoch **milliseconds**; `vessel_id` is a stable
  hexadecimal hash (not an integer, despite the dataset README); there is **no
  navigational-status field**, so stops must be inferred from speed and position.

> **Data availability.** The raw AIS data is **not included in this repository**. It is
> licensed **CC BY-NC-SA 4.0** (non-commercial, share-alike) and must be obtained
> directly from Zenodo at the DOI above. This repository contains only code,
> documentation, and figures. The pipeline is written to run against the data once it is
> downloaded and extracted locally (see *Reproduction*).

## Pipeline overview

Raw AIS is refined into a model in one clear chain:

```text
raw AIS positions  (per-month CSV, epoch ms)
        │  ingest, out-of-core, into DuckDB (UTC)
        ▼
cargo positions    (AIS type 70–79 only)
        │  derive operational zones empirically (DBSCAN)
        ▼
anchorage & quay zones   (official port polygon covers 0% of cargo)
        │  detect stops from speed+position, match anchorage → quay
        ▼
port-call table    (escales: arrival, departure, quay entry, waiting time)
        │  engineer features with a hard ts ≤ arrival filter (no leakage)
        ▼
modelling dataset  (397 waits, congestion-reliability flagged)
        │  strictly temporal validation (train past → test future)
        ▼
model + honest evaluation   (baseline vs Ridge vs LightGBM)
```

The full reasoning behind every step — decisions, rejected alternatives, and thresholds
— is in **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)**.

## Results

The single figure that motivates the whole spatial method: the official port polygon
(red) covers none of the cargo traffic, so the anchorage (green, south) and quay
(purple, north) zones were derived empirically from the cargo positions themselves.

![Project geography](docs/figures/project_geography.png).

**Model performance (weighted MAE over two temporal folds, in real hours):**

| Model | MAE (h) | RMSE (h) |
|---|---|---|
| **LightGBM** | **9.93** | 15.42 |
| Baseline (median) | 10.29 | 16.72 |
| Ridge | 10.56 | 15.70 |

Read honestly, without overselling:

- **The gain is modest, ~3.5%, and not clean.** LightGBM actually loses to the baseline
  on fold 1 (test = 2018); its entire average advantage comes from fold 2 (test = 2019).
  The predicted-vs-actual scatter shows weak, noisy discrimination and systematic
  under-prediction of long waits.
- **Congestion is real but not dominant.** Congestion features explain **30.5%** of the
  model's total gain; the single most important feature is **time-of-day** (`hour_sin`,
  20%). The port's daily rhythm weighs more, on its own, than any individual congestion
  feature. (`arr_rate_24h`/`arr_rate_48h` are correlated at 0.76, so their combined
  importance is understated by the split.)
- **The port drifted.** Median wait rose from 3.5 h (2017) to 6.1 h (2019), making the
  2019 test fold structurally harder for every model, baseline included.
- **The edge does not survive noisier data.** Re-including the 133 port calls flagged as
  having *unreliable* congestion (due to AIS outages) flips the ranking — Ridge becomes
  best and LightGBM no longer beats the baseline. This **validates the reliability
  measure** and indicates the small LightGBM edge is most consistent with sampling noise.

Predicted vs actual on the test folds — the baseline is a flat median line, LightGBM adds
only weak discrimination and under-predicts long waits:

![Predicted vs actual](docs/figures/pred_vs_actual.png)

LightGBM feature importance — congestion (green) matters, but time-of-day (`hour_sin`)
leads:

![Feature importance](docs/figures/feature_importance.png)

## Limitations and next steps

- **Small sample.** 264 core port calls (397 including unreliable-congestion cases); only
  74 available for the first training fold. Conclusions are drawn with that reserve.
- **No hyperparameter tuning — by design.** On this sample size, an internal search would
  overfit the validation itself. Parameters are fixed a priori and printed in the code.
- **Target drift** across years limits how far any single model generalises.
- **Extensions:** more data (further years or additional ports); a first-stage classifier
  for *wait vs no-wait* before regressing the wait length; weather features (NOAA data is
  present in the dataset but unused here).

## Reproduction

**Prerequisites:** Python and [`uv`](https://docs.astral.sh/uv/); the raw dataset
downloaded from Zenodo (see *Data availability*) and extracted at the repository root
(`unipi_ais_dynamic_2017/`, `ais_static/`, `geodata/`, …).

```bash
# 1. Install the environment (creates .venv from pyproject.toml + uv.lock)
uv sync

# 2. Ingest and build the base tables (writes data/processed/piraeus.duckdb)
uv run python src/ingest.py                    # pilot month (September 2017)
uv run python src/filter_cargo.py              # cargo filter (AIS 70–79)
uv run python src/geo_prep.py                  # spatial "in_port" join

# 3. Derive the operational zones
uv run python src/anchorage.py                 # anchorage zone (DBSCAN)
uv run python src/quay_zone.py                 # quay zone (DBSCAN)

# 4. Build the port-call table, scaling across all months
uv run python src/ingest_year.py               # 2017
uv run python src/ingest_2018_2019.py          # 2018–2019
uv run python src/build_escales_all.py         # consolidated escales_cargo_all

# 5. Build the leakage-free modelling dataset
uv run python src/features_prep.py             # unified cargo ping layer
uv run python src/build_model_dataset.py       # features + reliability flag

# 6. Train, evaluate, and report
uv run python src/train_model.py               # models + temporal validation + control
uv run python src/model_report.py              # written report + figures
uv run python src/make_doc_figures.py          # English figures for docs/
```

## Repository structure

```text
.
├── README.md                 # this file
├── CLAUDE.md                 # detailed project log (French)
├── pyproject.toml, uv.lock   # environment (uv)
├── docs/
│   ├── METHODOLOGY.md        # in-depth methodology (English)
│   ├── leakage_audit.md      # per-feature temporal-leakage audit
│   └── figures/              # figures referenced by the docs
├── src/
│   ├── ingest*.py            # AIS ingestion (out-of-core into DuckDB)
│   ├── filter_cargo.py       # cargo filter (AIS type 70–79)
│   ├── geo_prep.py           # spatial in-port join
│   ├── anchorage.py          # empirical anchorage zone (DBSCAN)
│   ├── quay_zone.py          # empirical quay zone (DBSCAN)
│   ├── build_escales*.py     # stop detection + port-call table
│   ├── features_prep.py      # unified ping layer for congestion features
│   ├── build_model_dataset.py# leakage-free feature engineering
│   ├── train_model.py        # temporal validation, 3 models, control
│   ├── model_report.py       # evaluation report + figures
│   ├── make_doc_figures.py   # English figures for the documentation
│   └── map_*.py              # interactive HTML validation maps
└── notebooks/                # generated reports, figures, interactive maps
```

Interactive HTML maps of the derived zones and trajectories live in `notebooks/`
(`checkpoint1_map.html`, `checkpoint2_quay_map.html`,
`checkpoint2_trajectories_map.html`) as dynamic counterparts to the static geography
figure above.

## Data licence and citation

The Piraeus AIS Dataset is licensed **CC BY-NC-SA 4.0** (Attribution – NonCommercial –
ShareAlike). Use is **non-commercial**. The dataset is not redistributed here; obtain it
from Zenodo at the DOI below and comply with its licence.

> Tritsarolis, A., Kontoulis, Y., & Theodoridis, Y. (2022). *The Piraeus AIS Dataset for
> Large-Scale Maritime Data Analytics.* Zenodo. DOI:
> [10.5281/zenodo.5562629](https://doi.org/10.5281/zenodo.5562629)
