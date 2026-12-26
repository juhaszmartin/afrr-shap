# aFRR imbalance forecasting with SHAP

Short-term forecasts of the imbalance price (long and short) and imbalance volume for 20 European countries (BA and LT are excluded; ES and NL have no usable volume, see PIPELINE.md), with SHAP explanations of what drives them. Per country, a neural network, a ridge regression and LightGBM are compared with the naive forecast (value now carried forward), 15–75 min ahead (15-min countries) or 1–2 h ahead (hourly countries). Models train on data before 2025, use 2025 (dev) for early stopping and tuning, and are scored on January to October 2026 (test).

**[PIPELINE.md](PIPELINE.md) is the full documentation**: data sources, every preprocessing step, the model, SHAP, built-in assumptions, known issues and the current results.

## Quickstart

```bash
python -m venv venv
venv/bin/pip install -r requirements.txt   # tested with Python 3.14.6
venv/bin/pip install --no-deps -e .        # --no-deps keeps the tested versions
./run_pipeline.sh                          # preprocess -> train -> SHAP -> plots
```

Default pipeline settings live in `configs/default.yaml`; country metadata is in
`configs/countries.yaml`. The baseline experiment is captured in
`configs/experiments/baseline.yaml`.
Set `AFRR_CONFIG=configs/experiments/baseline.yaml` to run with another
configuration file.

The installed `afrr` CLI exposes the same stages:

```bash
afrr preprocess --countries DE,FR
afrr train --countries DE,FR
afrr explain --countries DE,FR
afrr report
afrr pipeline
```

`run_pipeline.sh` needs the raw data in `data/raw/` (see below). On a GPU the full run takes a few hours; most of it is training 100 seeds per country and SHAP. Steps can be run per country, e.g. `PYTHONPATH=src .venv/bin/python scripts/train_models.py DE,FR`. Unit tests: `PYTHONPATH=src .venv/bin/python -m pytest tests`.

## Data

The raw data is **not in the repository**. To get it:

1. Download the data package of the paper from Zenodo (TODO: DOI) and unpack its `raw_data.zip` in the repository folder. It has the series that may be passed on.
2. Copy `.env.example` to `.env` and fill in an ENTSO-E API key (free).
3. Run `PYTHONPATH=src python scripts/download_data.py`. It downloads the series that are missing from their publishers. The SI volume has to be saved by hand (`scripts/borzen_import.py`).

`data/reference/data_series.csv` lists every series with its publisher, request parameters, years, the dates on which we accessed it, and whether it is in the package. `scripts/download_data.py --list` prints the ones to be downloaded.

ENTSO-E and the operators revise values after publication, so a later download can differ from our data.

The sources:

| Source | Folder | Script | Credentials |
|---|---|---|---|
| ENTSO-E Transparency Platform | `data/raw/entsoe/` | `scripts/fill_entsoe_gaps.py` | `ENTSOE_API_KEY=...` in `.env` |
| ERA5 reanalysis (Copernicus CDS) | `data/raw/weather/` | `scripts/era5_download.py` | `CDSAPI_URL=...` and `CDSAPI_KEY=...` in `.env` |
| ECB euro reference rates | `data/reference/ecb_eur_rates.csv` (in the repo) | `scripts/get_fx_rates.py` | none |
| Baltic Transparency Dashboard (EE and LV targets and balancing prices) | `data/raw/baltic/` | `scripts/baltic_download.py` | none |
| EMS settlement data (RS targets) | `data/raw/ems/` | `scripts/ems_download.py` | none |
| APG (AT targets) | `data/raw/apg/` | `scripts/apg_download.py` | none |
| German TSOs, netztransparenz.de (DE targets) | `data/raw/netztransparenz/` | `scripts/netztransparenz_download.py` | none |
| OKTE (SK targets) | `data/raw/okte/` | `scripts/okte_download.py` | none |
| Borzen (SI volume) | `data/raw/borzen/` | `scripts/borzen_import.py` (imports files saved from the website) | none |
| Transelectrica and Swissgrid (RO prices from October 2023, CH prices from January 2023) | `data/raw/official_prices/` | `scripts/official_prices_download.py` (needs `pdftotext` from poppler-utils) | none |
| Elia (BE generation per type) | `data/raw/elia/` | `scripts/elia_download.py` | none |
| Swissgrid Energieübersicht (CH actual load) | `data/raw/swissgrid/` | `scripts/swissgrid_download.py` | none |

`.env` is gitignored; never commit it. The download scripts load it themselves, so no shell setup is needed. PIPELINE.md §2 describes how to extend and repair the stored data.

`scripts/build_data_package.py` writes the data package to `zenodo/` (gitignored). Which series it may contain is decided in `src/afrr_shap/data_series.py`.

## Layout

| Path | Content |
|---|---|
| `scripts/` | the pipeline (see PIPELINE.md §2) |
| `data/processed/` | feature and target matrices per country (generated, gitignored) |
| `models/{CC}/` | trained models, scalers and `manifest.json` with the feature layout (generated, gitignored) |
| `results/` | `{dev,test}/metrics_{CC}.csv` per model and target, `{dev,test}/summary.txt`, and every model's forecasts in `predictions/` (generated, gitignored: large, and the actual values of some operators may not be passed on) |
| `figures/` | SHAP tables (`shap_mean_abs_*`, `shap_category_*`, `shap_stability_*`) and summary plots; `figures/performance/` has the metric charts from `plot_results.py` |
| `samples/` | 3-day plots of every model's forecasts against actuals, per split |
| `entsoe_availability.md` | the input series each country ends up with (generated by `scripts/get_entsoe_info.py`) |
| `legacy/` | superseded scripts and notebooks, kept for reference (gitignored) |
| `archive/` | outputs of earlier runs (gitignored) |

## Reproducibility

- Package versions are pinned in `requirements.txt`.
- Seeds are fixed (training seeds 0–99, SHAP sample seed 42), but PyTorch does not run deterministically on the GPU, so metrics reproduce to within a small tolerance rather than bit for bit (PIPELINE.md §6).
- The data is revised after publication, so results from a fresh download can differ from ours (PIPELINE.md §3.1).

## Attribution

- Electricity market data: ENTSO-E Transparency Platform (transparency.entsoe.eu), used under its terms and conditions. Imbalance prices and volumes, prices of activated balancing energy, load forecasts and cross-border flows are on its list of data for free re-use ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We corrected errors in them (PIPELINE.md §4 and §9).
- Imbalance data of EE and LV: Baltic Transparency Dashboard of Elering, AST and Litgrid (CC BY 4.0).
- Other data from the operators: APG, the German TSOs, OKTE, EMS, Borzen, Transelectrica, Swissgrid and Elia (see the table above), each under its own terms.
- Weather: generated using Copernicus Climate Change Service information; ERA5 hourly data on single levels (Hersbach et al., 2020, doi:10.1002/qj.3803). Neither the European Commission nor ECMWF is responsible for any use of this information.
- Exchange rates: European Central Bank, euro foreign exchange reference rates.
