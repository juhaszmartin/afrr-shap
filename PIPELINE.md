# aFRR imbalance forecasting with SHAP: what the pipeline does

This document describes the current state of the code: what data goes in, how it is processed, how the model is trained and evaluated, which assumptions are built in, and which issues are known but not yet fixed. File and constant names refer to the code, so it can be checked against it.

## 1. Goal

For each European country in the data, forecast the imbalance price (long and short) and the imbalance volume a short time ahead, then use SHAP to explain which inputs drive the forecast. The countries are later compared in groups of similar market design, not one against another.

**Targets and their names.** The three target series are called the same everywhere (features, targets, results, figures):

| Name | ENTSO-E column | Meaning |
|---|---|---|
| `imbalance_price_long` | imbalance prices, "Long" | price for a balance responsible party that is long (surplus) |
| `imbalance_price_short` | imbalance prices, "Short" | price for a balance responsible party that is short (deficit) |
| `imbalance_volume` | imbalance volumes, "value" | net imbalance volume, MWh per settlement period; **positive = system long (surplus), negative = short (deficit)** in every country (§4 step 1) |

Under dual pricing the short price is at least the long price; under single pricing the two are equal. A forecast target is the name plus the horizon, e.g. `imbalance_price_long_t+15min`; history columns are e.g. `imbalance_price_long_t-30min`.

**Splits.** Train: everything before 2025. Dev: 2025, used for early stopping and for picking hyperparameters. Test: 1 January to 31 October 2026, used only for the final metrics. The dates are `data.dev_start`, `data.test_start` and `data.test_end` in `configs/default.yaml` (UTC). The test year stops at the end of October because the operators had settled their data up to there when it was last downloaded, on 25 December 2026; the exceptions are in §3.1.

| Resolution | Countries | Horizons |
|---|---|---|
| 15 min | AT, BE, CH, CZ, DE, ES, FI, GR, HR, HU, NL, PL, RO, SI, SK | t+15, +30, +45, +60, +75 min |
| 1 h | EE, FR, LV, PT, RS | t+1 h, t+2 h |

- The hourly countries settled imbalances hourly (FR every 30 min) **until 2024**. Their 15-min inputs are averaged to the hour, except imbalance volumes, which are summed (§4 step 4).
- **The hourly countries have 15-min prices since January 2025 (FR, LV, RS) or April 2025 (EE, PT)**, so for them the dev and test years are no longer hourly. The pipeline keeps modelling them hourly: their 2025–2026 price target is the mean of four quarter-hour settlement prices, which is smoother than the hourly prices they were trained on (§9.4). The paper says so (Sections 3.1 and 8).
- **The prices of ES and FI were set per hour in most of the training data:** in ES until 30 November 2024, in FI until 18 March 2025. The four quarter-hours of an hour have the same price there, although the volume is measured per quarter-hour (§9.4).
- **LT is not modelled.** ENTSO-E has no LT imbalance prices or volumes after 2024-09-30, so it has no dev or test year.
- **BA is not modelled** (`EXCLUDED_COUNTRIES`, §9.7). Checked against the TSO's (NOSBiH) and the regulator's (SERC) own data, the ENTSO-E BA imbalance volume is not the system imbalance; the prices are administered and published in BAM; and ENTSO-E has no BA data after 2025-12-08, so there is no test year.
- **DE** has had a volume target since its volumes were filled from the API (§3.1), so it now has 15 targets like the other 15-min countries (ES and NL have 10).
- **ES and NL have no volume target** (`UNUSABLE_VOLUME`): their volumes on ENTSO-E are not the system imbalance (§9.4). They have the long and the short price only, and the volume is not an input either.
- **NL was added on 2026-12-24** (15 min, dual-priced, Core region, on PICASSO since 17 October 2024). Its sample starts on 17 February 2020, when ENTSO-E began to publish the settlement prices, with a gap from 21 May to 11 July 2020 (§9.5).
- **CZ, SI and EE were added on 2026-11-18** (data: §2 and §3; corrections: §4 steps 1 and 3).
  - **CZ** is modelled from July 2024 only, when OTE moved to 15-min settlement and a single imbalance price (§4 step 3).
  - **SI** is modelled from 2021, its first 15-min year (dual-priced 2021–22, single-priced from 2023).
  - **EE is hourly** (15-min settlement only from April 2025). Its imbalance prices, volumes and balancing prices come from the Baltic TSOs' own dashboard, not ENTSO-E (§3.2). ENTSO-E has no EE volumes from 2024-10-10 to 2025-05-27, an inverted sign in 2025 and preliminary prices from August 2025.

## 2. How to run

Run everything from the repository root with the project venv.

**Getting the data.** Unpack `raw_data.zip` of the data package in the repository folder, then run `scripts/download_data.py`. It downloads the series that the package leaves out because their publishers do not allow passing them on. Both follow `data/reference/data_series.csv`: one row per country and series with the publisher, request parameters, years and dates of access. `preprocess_all.py` stops if one of these series is missing. `scripts/build_data_package.py` writes the table (`table`) and the package (`zenodo/`); what may be passed on is decided in `src/afrr_shap/data_series.py`, with the reasons in `paper/REVIEW.md`.

**Single data steps.** `download_data.py` calls these scripts. On their own they are only needed to extend or repair the data.
1. `scripts/get_fx_rates.py` downloads ECB daily euro reference rates into `data/reference/ecb_eur_rates.csv`.
2. `scripts/fill_entsoe_gaps.py` (needs `ENTSOE_API_KEY` in `.env`), see §3.1:
   - `fill` downloads every gap in the raw ENTSO-E data from the API;
   - `update` refreshes a recent rolling window through the last UTC midnight that is at least one day old;
   - `verify` compares 3 random stored days per series against the API;
   - `refresh --country CC --category CATEGORY --year YEAR` replaces one stored year with the current API version;
   - `download --countries CC,..` downloads every category of a new country, 2019 to the present, as one `data.parquet` per year (used for CZ, SI, EE; log in `data/raw/entsoe/download_log.json`).

   `fill`, `update`, `verify` and `download` accept optional `--countries CC,..` and
   `--categories category,..` filters (`download` requires `--countries`). For example:

   ```bash
   python scripts/fill_entsoe_gaps.py fill --countries HU,DE --categories prices,import
   python scripts/fill_entsoe_gaps.py update --countries DE,FR --categories load,prices
   python scripts/fill_entsoe_gaps.py verify --countries DE --categories load,prices --days 5
   python scripts/fill_entsoe_gaps.py refresh --country BA --category load --year 2025
   python scripts/fill_entsoe_gaps.py download --countries CZ,SI,EE
   ```
3. `scripts/era5_download.py` (needs `CDSAPI_URL` and `CDSAPI_KEY` in `.env`) downloads ERA5 and writes `data/raw/weather/` (§3). Without arguments it handles every country whose CSVs are missing; `era5_download.py germany,france` rebuilds the named countries, and `era5_download.py --append 2026-11-01` extends the existing files from that day to the latest hour available. It fetches one grid point at a time from the ERA5 point-timeseries dataset; `--grid` uses the gridded per-region requests instead (§3).
4. `scripts/baltic_download.py` downloads the Baltic Transparency Dashboard reports used for EE and LV (§3.2) to `data/raw/baltic/{report}/year=YYYY/data.parquet`. No key is needed; what is already on disk is skipped, except the last two months, which may still be revised.
5. `scripts/ems_download.py` downloads EMS's settlement data used for the RS imbalance price and volume (§3.3) to `data/raw/ems/year=YYYY/data.parquet`. No key is needed; days already on disk are skipped, and `ems_download.py 2026-11-01` re-downloads from that day on (EMS publishes final values from about D+8).
6. `scripts/swissgrid_download.py` downloads Swissgrid's Energieübersicht used for the CH actual load (§3.3) to `data/raw/swissgrid/year=YYYY/data.parquet`. Years already on disk are skipped, and `swissgrid_download.py 2026` re-downloads a year.
7. `scripts/apg_download.py` (AT), `scripts/netztransparenz_download.py` (DE) and `scripts/okte_download.py` (SK) download the settled imbalance prices and volumes (§3.3) to `data/raw/{apg,netztransparenz,okte}/year=YYYY/data.parquet`. No keys are needed; a date, year or month as argument re-downloads from there on. `scripts/elia_download.py` does the same for the BE generation per type (`data/raw/elia`, 2020 to the end of the test year, half a minute).
8. `scripts/borzen_import.py FOLDER` reads the SI volumes (§3.3) from files saved from Borzen's page into `data/raw/borzen/`. **By hand:** since 2026-12-24 Borzen's data service refuses scripted requests, so each new month has to be saved in the browser (the docstring says which data).
9. `scripts/official_prices_download.py` downloads the settlement prices of Swissgrid (CH) and Transelectrica (RO) (§3.3) to `data/raw/official_prices/{CH,RO}.parquet`. It needs `pdftotext` (poppler-utils). The published files are kept next to them.

Package versions are pinned in `requirements.txt` (final run: Python 3.14.10). `uv.lock` has newer versions, with which the unit tests pass too; the models were not trained with them. `AFRR_CONFIG` selects another settings file, for example `configs/experiments/baseline.yaml` (the network alone); what such a file leaves out comes from `configs/default.yaml`. Superseded scripts are in `legacy/`, the outputs of earlier runs in `archive/` (both gitignored, local only).

**Pipeline.** [run_pipeline.sh](run_pipeline.sh) runs these steps in order. Steps 1, 2 and 3 accept an optional country list, for example `DE,FR`.
1. `scripts/preprocess_all.py` writes `data/processed/X_{CC}.parquet`, `data/processed/y_{CC}.parquet` and `data/processed/gaps_{CC}.csv`. `scripts/get_entsoe_info.py` then writes [entsoe_availability.md](entsoe_availability.md), the input series each country ends up with.
2. `scripts/train_models.py` trains and evaluates every model (§6) and writes:
   - `results/{dev,test}/metrics_{CC}.csv`: one row per model and target (MAE, RMSE, R², SMAPE; the network also with the std over seeds);
   - `results/{dev,test}/summary.txt`: averages over horizons per target group, with the MAE skill against naive, for all countries;
   - `results/predictions/{CC}.parquet`: actuals and every model's forecast on dev and test (gitignored since 2026-12-26: 392 MB, and the actuals of some operators may not be passed on);
   - `models/{CC}/`: `manifest.json` (feature and target names in model order, rows per split, chosen hyperparameters), the scalers, network seeds 0–4, ridge weights and LightGBM boosters. The directory is emptied before a country is trained, so it never mixes runs.
3. `scripts/run_shap_all.py` writes the SHAP outputs to `figures/` (§7).
4. `scripts/plot_shap_results.py` writes the SHAP summary plots to `figures/`, `scripts/plot_sample_days.py` writes 3-day plots of every model against the actuals to `samples/{dev,test}/` (from the saved predictions), and `plot_results.py` (repository root) writes charts comparing the models per country and horizon to `figures/performance/{dev,test}/`.

The unit tests run with `PYTHONPATH=src .venv/bin/python -m pytest tests`.

## 3. Data sources

**ENTSO-E Transparency Platform.** The raw files are stored as `data/raw/entsoe/{category}/country={CC}/year={YYYY}/data.parquet`. Gap fills sit next to them as `fill.parquet` (§3.1). The categories are:

| Category | Content | Role |
|---|---|---|
| `imbalance_prices` | long / short imbalance price ("Long", "Short") | **target** and target history |
| `imbalance_volumes` | net imbalance volume, MWh per settlement period | **target** and target history |
| `activated_balancing_energy_prices` | price per product and direction (aFRR, mFRR, RR, FCR × Up/Down) | feature |
| `contracted_reserve_amount`, `contracted_reserve_prices` (FI, PL), `procured_balancing_capacity` (HU) | reserve capacity | feature (none survives the filters) |
| `prices` | day-ahead price | feature (known in advance) |
| `load`, `load_forecast` | actual and day-ahead load | feature |
| `generation` | actual generation per production type | feature |
| `generation_forecast`, `wind_and_solar_forecast`, `intraday_wind_and_solar_forecast` | forecasts | feature (known in advance) |
| `import` | physical flow per border | feature; the total is rebuilt (§4 step 12) |
| `net_position` | day-ahead net position | feature (known in advance) |
| `generation_import` | a copy of `generation` and `import` | **not used** (`SKIP_CATEGORIES`) |

For DE, the ENTSO-E areas differ by category:
- imbalance prices use `DE`;
- day-ahead prices, imports and net position use `DE_LU`;
- imbalance volume is the sum over the four control areas (50Hertz, Amprion, TenneT, TransnetBW);
- balancing-energy prices are the mean over the control areas that publish them (Amprion publishes none).

**ERA5 weather.** The files are `data/raw/weather/{country}_hourly_*.csv`. Each one is an hourly mean and standard deviation over a lat/lon box around the country, for 2 m temperature, solar radiation (ssrd), and wind speed at 10 m and 100 m. That gives 8 variables. The file names end in `2019_2025`, but the files have been extended since (to December 2026).
- The boxes are in `REGIONS` in `era5_download.py`. Neighbouring countries share a download region (DE/FR/BE/CH, central Europe, RO/GR, Iberia, the north, UA). There is one CDS request per region and 4 months, over a box covering the whole region, and each country is cropped from it locally.
- The CDS limits each request to 121,000 fields (variables × days × hours) and also limits how many requests can wait in its queue (each took 2.5–4.5 h in the queue).
- DE and FR were downloaded with this script. The other countries were downloaded earlier, one request per country and month, by the notebook `legacy/notebooks/era5_eu.ipynb` (removed on 2026-11-09, still in the git history). The script reproduces those CSVs to float32 precision (checked on the BE and CH boxes, which lie inside the DE/FR region: the largest difference is 0.0003 °C). So `data/raw/weather/` can be rebuilt with the script alone.
- **NL** (box 50.7–53.6° N, 3.3–7.3° E) lies inside the DE/FR region and was cropped from the grids on disk.
- **CZ, SI and EE** were downloaded point by point, now the default. The gridded dataset's queue had grown to about 10 h per request, so the script fetched every 0.25° grid point inside the box (CZ 297, SI 78, EE 171) from the ERA5 point-timeseries dataset (`reanalysis-era5-single-levels-timeseries`, about 35 s per point for 2019–2026). It then takes the same box mean and std. The point values equal the gridded ones (largest difference 0.0003 K for temperature, 0 for ssrd, 2·10⁻⁵ m/s for wind; checked on the AT box, whose 341 points match the gridded crop).

**Currency.** ENTSO-E passes prices through in the currency the TSO reports in. `LOCAL_CURRENCY` in `preprocess_all.py` converts the following to EUR, using the most recent ECB rate on or before each timestamp. Every other country already reports in EUR.

| Country | Series | Currency | Until |
|---|---|---|---|
| HU | imbalance and balancing-energy prices | HUF | 2026-09-30 22:00 UTC (EUR from local midnight 1 Oct 2026, MAVIR's PICASSO accession) |
| HU | procured capacity price | HUF | whole period |
| PL | imbalance and balancing-energy prices; day-ahead price | PLN | whole period; day-ahead until 2019-11-19 23:00 UTC |
| RO | imbalance and balancing-energy prices; day-ahead price | RON | whole period; day-ahead until 2021-06-17 22:00 UTC |
| HR | imbalance prices | HRK | until 2022-12-31 23:00 UTC |
| CZ | imbalance prices | CZK | whole period (aFRR and mFRR prices were CZK until March 2022, before the CZ training window) |

The currency field of the ENTSO-E XML was checked for every country and for imbalance, balancing-energy and day-ahead prices (2025-06-15): every other series is in EUR, except BA (BAM), which is excluded.

Prices are in EUR/MWh and volumes in MWh.

### 3.1 Gap fill and spot check against the API

The original bulk download of `data/raw/entsoe/` (April 2026) was made by a script that is not in the repository. `fill_entsoe_gaps.py download` and `scripts/download_data.py` make the same requests. ENTSO-E data is revised after publication (see BA load below), so a fresh download can differ from the stored files. Requests that fail because the platform is overloaded are repeated for a few minutes (`scripts/entsoe_client.py`).

**Fill (`fill_entsoe_gaps.py fill`).**
- It looks for every gap longer than 2 h in each stored series, from 2019 (or the 15-min cutoff year) to the end of 2025, and downloads it.
- Only timestamps that are missing are added. They go into `fill.parquet`; the original `data.parquet` is never changed. The loader reads both.
- The log is `data/raw/entsoe/fill_log.json`.

**Update (`fill_entsoe_gaps.py update`).**
- It refreshes the last `UPDATE_LOOKBACK_DAYS` days before the delayed UTC cutoff in `scripts/fill_entsoe_gaps.py`.
- The cutoff is the UTC midnight at least one day old, so the latest incomplete or still-changing day is not used.
- New and revised rows are merged directly into `data.parquet`; historical `fill.parquet` files remain separate.
- The behavior for rows inside the rolling window is controlled by `UPDATE_LOOKBACK_POLICY` in `scripts/fill_entsoe_gaps.py`: `override` replaces stored values and `keep` preserves them.
- Series more than `UPDATE_MAX_CATCHUP_YEARS` calendar year behind the cutoff are skipped without an API request and recorded in the update log.
- The log is `data/raw/entsoe/update_log.json`.

What it filled:
- **Dec 31 in every year, all countries and categories.** The original downloader treated the end date as exclusive, so every yearly file stopped at Dec 30 23:45 UTC.
- **DE:** imbalance volumes, balancing-energy prices, imports and net position were missing entirely and are now complete (about 68k–213k rows each). About 10k rows of imbalance prices were also added.
- **GR:** imbalance prices and volumes from 2023 (35k rows). The 734-day target hole is gone; GR now trains on 2022-12 to 2024.
- **FI and PL:** balancing-energy prices for 2025 (about 170k rows each).
- **Smaller holes everywhere** (BA, FR, LT, LV, PT, RS, SK, …).

Not available from ENTSO-E (the API returns nothing):
- BA day-ahead price and net position;
- CH and RS net position;
- GR imbalance volumes 2019–2022;
- most of BA's balancing-price holes;
- **LT imbalance prices and volumes after 2024-09-30**;
- 26 one- or two-day generation-forecast holes, which fail because of an entsoe-py parsing error.

**Spot check (`verify`).** For 3 random days per country and category, every stored cell is compared with the API.
- **Overall, 97.8% of 100,541 cells are identical.**
- Real differences:
  - **BA load 2025 was wrong.** The stored year averaged 949 MW. The API now gives 1,190 MW, which is in line with 2019–2024 (1,100–1,360 MW); every earlier year matches exactly. The stored file was an early version that the TSO later corrected. It was replaced with `refresh BA load 2025`, and the original is kept as `data.parquet.bak` (the loader ignores `.bak`).
  - **BE generation** is split differently between production types, but the totals are unchanged (median change 0.0–0.3%). Not changed.
  - **BE wind/solar forecast 2025:** 8.4% of cells are revised slightly (mean 848.6 vs 848.8 MW). Not changed.
- Mismatches that come from the comparison itself, not from the data:
  - FR and SK balancing prices: several products share one timestamp, type and direction key, so the comparison pairs the wrong rows;
  - PL generation: two header layouts (preprocessing merges them);
  - BA volumes 2019–21: the old column name (preprocessing maps it).

Rerunning `fill` for CZ, SI and EE (2026-11-18) found nothing new. Their remaining ENTSO-E holes (EE volumes, the SI solar forecasts) are not on the platform.

**Refresh of revised values (2026-12-05).** The 2026 files were appended month by month as ENTSO-E published them, so they held the TSOs' first publications. Compared with the API on 2026-12-05, many had been revised since (monthly final settlement): in Aug–Nov 2026, HR prices changed in 57% of quarter-hours and volumes in 69%; SI and LV prices and AT volumes in all of October; DE prices in October and volumes in August and October; RO in September; CZ and HU in August. Before that, PT volumes (41% of Sep 2025 – Jul 2026), RS prices (Sep–Dec 2025) and RO prices (Sep 2025) had changed too. Up to 772 previously missing quarter-hours were now available (GR, SK, PT). Imbalance prices and volumes of all countries except EE were therefore replaced with the current API values for 2025-09-01 to 2026-11-10, and CH actual load for 2025, which Swissgrid had revised in every hour (median 5.5%). The originals are kept as `data.parquet.bak-20261205`. Earlier periods matched the API in the spot check (§3.4).

**Refresh for the final run (2026-12-25).** Every category that the models use was downloaded again for 1 January to 31 October 2026 in all countries and compared with the stored files; the changed values were taken over (originals: `data.parquet.bak-20261225`; downloads, scripts and one report per category: `data/interim/entsoe_fresh_20261225/`, `data/interim/refresh_20261225_scripts/`).
- **Targets:** the HR volume of September and the RO volume of October had been settled since 16 December (HR: mean change 5.7 of 12.5 MWh, r 0.85; RO: 31% smaller, r 0.96), PT, GR, FR and HU changed little, day-ahead prices not at all.
- **Inputs:** LV generation of 2026 and the HU net position of January to April are now published per quarter-hour (hourly means unchanged). Small revisions: DE load (July–September, 2.8%), AT and CH solar (August–September), EE solar (July–August), SI generation (August–October), border flows of AT, CH, DE, ES, FR and PT in single months.
- **GR generation and generation forecast of 2026** were missing on disk only because the monthly extension updates files that exist and never creates one for a new year. They are on ENTSO-E and are complete now, so GR has its generation series and the generation forecast (six of the seven series are used; oil is constant and dropped).
- **Balancing-energy prices** (`balancing_check.py`, 12 countries) were identical in 9 countries. In GR, FR and PL 29 values had changed and 29 were withdrawn (up to 33 per country), nearly all in September and October; they were taken over before any model used these countries (originals: `data/interim/balancing_before_20261225/`). CZ publishes two mFRR upward series, the second almost always zero; the first is used, as before.
- **Still provisional:** the HR volume of October 2026. SK is on OKTE's monthly settlement for October and for 8 quarter-hours of September; in August the monthly and the final values were identical.

### 3.2 Baltic Transparency Dashboard (EE, LV)

Elering, AST and Litgrid publish their balancing data on the Baltic Transparency Dashboard (baltic.transparency-dashboard.eu; public API, CC BY 4.0). For **EE** and, since 2026-12-24, **LV**, three categories are read from there instead of ENTSO-E (`BALTIC_SOURCES` in `preprocess_all.py`). For EE, compared with ENTSO-E for 2019–2026:

| Category | Dashboard report | Against ENTSO-E |
|---|---|---|
| imbalance volume | `imbalance_volumes_v2` (Estonia) | Identical from 2020 to October 2024; in ten months of 2019 ENTSO-E differs (mean gap 1–7 MWh of about 30). ENTSO-E then has nothing until 2025-05-27 and is patchy until December. In 2025 ENTSO-E holds −1 × the dashboard value (r −0.87 to −0.98 in May–Oct). In 2026 the values are close (median ratio 1.00) but not identical (r 0.50–0.93), and the dashboard volume tracks the imbalance price more closely in every month (r −0.45 to −0.67 against −0.14 to −0.51). |
| imbalance price | `imbalance_prices`, final (preliminary only where no final exists yet) | Identical until June 2025. From August 2025 ENTSO-E holds Elering's preliminary price, which differs from the final in 20–60% of periods; July 2025 matches neither. EE is single-priced, so long = short. |
| balancing-energy price | `balancing_energy_prices` (reference price, up and down) | ENTSO-E EE mFRR prices end in October 2024 and are blank in hours without activation. Where they exist they equal the reference price (99.6–100%); the reference price is complete for 2019–2026. The columns are named `activated_balancing_energy_prices - reference_Up/Down`. |

- **Resolution:** until 2024 the dashboard is hourly. In January–March 2025 it repeats each hourly value in all four quarter-hours of the hour, and real quarter-hour values start at local midnight on 1 April 2025 (`BALTIC_HOURLY_UNTIL`). Repeated volumes are divided by 4, so the hourly sum equals the hourly value (checked: all 68,069 hourly EE volumes equal the dashboard's).
- With the dashboard sign, the EE volume falls with the imbalance price in every month from 2019 to 2026, so the 2025 sign flip used before is no longer needed.
- **LV:** the prices are the same on both (99.9% of the periods). ENTSO-E's volume differs in ten months of 2019 (mean gap 0.4–6 MWh) and is 0 on 31 Dec 2024, and ENTSO-E has no LV balancing prices after 2024-10-08, so all three categories come from the dashboard.
- The dashboard also has **LT** imbalance prices and volumes after 2024-09-30, which ENTSO-E lacks (§1). LT is not modelled yet.

### 3.3 TSO data used instead of ENTSO-E

| Country | Series | Source | Directory | Constant in `preprocess_all.py` |
|---|---|---|---|---|
| AT | imbalance price and volume | APG | `data/raw/apg` | `SETTLEMENT_SOURCES` |
| DE | imbalance price and volume | the four TSOs (netztransparenz.de) | `data/raw/netztransparenz` | `SETTLEMENT_SOURCES`, `SETTLEMENT_START` |
| SI | imbalance volume | Borzen (by hand, §2) | `data/raw/borzen` | `SETTLEMENT_SOURCES`, `BAD_DATA` |
| SK | imbalance price and volume | OKTE | `data/raw/okte` | `OKTE_SOURCES` |
| EE, LV | imbalance price and volume, balancing-energy reference price | Baltic dashboard (§3.2) | `data/raw/baltic` | `BALTIC_SOURCES` |
| RS | imbalance price and volume | EMS | `data/raw/ems` | `EMS_SOURCES`, `EMS_BROKEN` |
| RO, CH | imbalance price, RO from October 2023, CH from January 2023 | Transelectrica, Swissgrid | `data/raw/official_prices` | `OFFICIAL_PRICE_COUNTRIES` |
| CH | actual load | Swissgrid | `data/raw/swissgrid` | `SWISSGRID_SOURCES` |
| BE | generation per type | Elia | `data/raw/elia` | `ELIA_SOURCES` |

All of AT, DE, SK, SI, LV, RO and the CH price, and the RS volume, were added on 2026-12-24, the BE generation on 2026-12-25; the run of 2026-12-06 has none of them. What ENTSO-E holds instead is described in the docstring of each script, in the comments of the constants, and in `paper/sections/appendix_data.tex`. In short:
- **AT:** the first published values were kept where APG later settled others (price in 16 of 94 months, volume in 17).
- **DE:** the price is the first value in June and July of 2022 and 2025; the volume is the operational balance until October 2025.
- **SK:** from May 2023 the ENTSO-E price is not the settlement price (`isp`) but the marginal price of balancing energy and, from July 2024, OKTE's system imbalance price (`sipr`), an input to the settlement. The volume is another quantity from April 2021 to June 2024.
- **SI:** the ENTSO-E volume includes imbalance netting in some years and not in others, and changed again on the day of the PICASSO accession.
- **RS:** the ENTSO-E volume is not the system imbalance at all (§9.4).
- **RO:** ENTSO-E's settled prices are one hour late on 31 October 2023, 28–31 October 2024 and 2025 and 26–31 October 2026, and hold values from before the settlement in June 2024 and March 2026.
- **CH:** one price instead of two on 2–5 January 2025; 125 other quarter-hours since December 2024 were corrected later.

Until 2026-12-25 the RO and CH file listed only the periods in which ENTSO-E differed. When the refresh of that day replaced ENTSO-E's prices of October 2026, 357 quarter-hours of 26–31 October were left with ENTSO-E's late values. The files therefore hold the operators' own series now.

The files of the final run were put together before `scripts/official_prices_download.py` existed. Compared with its output (26 December 2026):
- **CH:** all 133,990 values are equal. 414 quarter-hours were missing in our file, so ENTSO-E's prices were used there.
- **RO:** an older version by Transelectrica was used for parts of November 2023 (mean difference 1.0 EUR/MWh), July 2024 (1.0) and the long price of June 2026 (7.9; 172 quarter-hours). With the newest version the MAE of the test year changes from 118.243 to 118.227 for the average model and from 150.078 to 150.052 for naive (long price), and the skill stays 0.212. The run was therefore not repeated.

**Swissgrid (CH actual load).** The CH actual load is Swissgrid's measured consumption of the control block, from its Energieübersicht (`scripts/swissgrid_download.py` → `data/raw/swissgrid/`; `SWISSGRID_SOURCES`).
- Where ENTSO-E's CH load is a measurement, the two are equal in profile (r = 1.000; level within 2%). ENTSO-E is wrong elsewhere (§9.8).

**Elia (BE generation).** Elia publishes the generation per fuel type for every quarter-hour since 2020 (opendata.elia.be, dataset ods201; `scripts/elia_download.py`). The loader takes Elia's hourly mean for every type that both sources have and keeps ENTSO-E for 2019. ENTSO-E equals Elia in 2020 and in 2026. Between 1 January 2021 and 30 December 2025 it held an old classification, with 250–410 MW of gas, 165–175 MW of biomass and 25–65 MW of oil-fired plants under "Other"; the sum of the thermal types was 230–580 MW too low in April, May, July and August 2023 (partly also in June and September 2023 and June 2025) and 230 MW too high in July 2025, onshore wind 195 MW too high from 26 November to 30 December 2025, and pumped storage up to 300 MW too low in 2023.

**EMS settlement data (RS)**

The **RS imbalance price** is read from EMS's own settlement data (transparency.ems.rs, public, no key; `scripts/ems_download.py` → `data/raw/ems/`; `EMS_SOURCES` in `preprocess_all.py`). ENTSO-E equals EMS's final settlement price in most months (median 99.9% of periods identical), but serves preliminary or other values in 17 of 71 months from 2021 to November 2026, among them Apr 2023, Mar, Jul and Sep–Nov 2025, and every month from July 2026 (mean gap 15–51 €/MWh). From 2 January to 1 February 2023 it is EMS's own file that is wrong (it holds the netting energy in the price field), and ENTSO-E's price is used (`EMS_BROKEN`). RS is single-priced, so long = short.
- EMS numbers quarter-hours (from 2025) in elapsed time from local midnight, but hours (before) by the wall clock, skipping hour 3 on the spring DST day and repeating it in autumn; hourly rows are therefore placed by their position in the day.
- 15 days have no final version on EMS (2022-07-06, 2022-08-01, 2023-03-01, 2023-06-01, 2023-07-01, 2025-01-01, 2025-03-01 and 2026-11-02 to 11-09); their preliminary values are used (`final` = 0).
- The **RS imbalance volume** is minus the balancing energy EMS activated, including the netting exchange: −(aFRR + mFRR + emergency + IGCC import − IGCC export). EMS does not publish the system imbalance itself; the check is in §9.4. The data start on 1 January 2021.

### 3.4 Data check of 2026-12-05

The scripts and their outputs are in `experiments/data_check/` (not versioned).

**Processed data against the raw files.**
- `check_structure.py`: in every country, all lag, lead and target columns equal their base column shifted by exactly that many steps (about 10,000 columns checked at every timestamp where the shifted row exists). Timestamps are unique, sorted, UTC and on the grid. Calendar features equal an independent computation from the local clock.
- `rebuild_targets.py`: the three targets rebuilt from the raw files with independent pandas code, re-coding the corrections of §4 from this document. Every value in every country matches. Negative controls (HU without the October 2026 EUR switch, AT without the sign flip) fail as they should.

**Against the TSOs' own data:**

| Country | Source | Result |
|---|---|---|
| AT | APG transparency API (`AE` price, `DRZ` imbalance), 24 random days 2023–2026 | price identical except 2 days of Feb 2025 (revised); volume = DRZ/4, r ≥ 0.996, median difference 0.02 MWh |
| BE | Elia open data (ods047, ods134), 8 months 2019–2026 | prices and volume (= system imbalance / 4) identical; Oct 2026 prices within ±1% (Elia's validated revision of the preliminary values on ENTSO-E) |
| FI | eSett open data (EXP14, EXP13), 6 months 2023–2026 | prices identical; volume was 4 × eSett (MW), fixed (§4 step 1) |
| PL | PSE API (`crb-rozl`, `cen_cost`), 12 random days 2024–2026 | identical after the ECB conversion |
| SK | OKTE final settlement (iszo.okte.sk), 11 months 2023–2026 | volume = OKTE system imbalance except the zero days (§9.5); prices wrong where SK publishes them in the Short field, fixed (§4 step 5); before July 2024 the price is OKTE's marginal regulation-energy price, after it OKTE's system imbalance price (§9.6) |
| RS | EMS (transparency.ems.rs), every day 2021–2026 | ENTSO-E price differs from EMS's final price in 17 of 71 months, so the price is read from EMS (§3.3); the volume is another quantity, so it is read from EMS too (§9.4) |
| CH | Swissgrid Energieübersicht 2019–2026 | volume tracks activated control energy at lag 0 with the right sign; ENTSO-E actual load is 1 h late or not a measurement in large parts of 2019–2026, so it is now read from Swissgrid (§3.3, §9.8) |
| FR | RTE éCO2mix (ODRE), Jun 2023 – May 2024 | load 1 h late in Jul–Oct 2023 and Feb–Mar 2024, corrected (§9.8) |
| EE, LV | Baltic dashboard, fresh download of Sep–Nov 2025 and Aug–Nov 2026 | EE prices identical to the processed data; stored dashboard files unchanged; LV ENTSO-E = dashboard (r 1.000 prices, 0.9997 volumes) |

**ENTSO-E API spot check** (`api_spotcheck.py`, 3 new random days per country and category): 98.2% of 107,746 cells identical for the 19 countries of the frozen run, and all 13,560 sampled NL cells (2026-12-24; 11,832 on random days, 1,728 on extra days of 2026 for the targets), together 98.4% of 119,578 cells on random days. The differences are revisions of recent months (refreshed, §3.1), CH load 2025 (refreshed), and the known comparison artefacts of §3.1 (BE generation split, multi-product keys, PL headers). A full comparison of the targets from Sep 2025 to Nov 2026 is in `recent_revisions.py`.

**Other sources.** ECB rates in `ecb_eur_rates.csv` are identical to the ECB data API (5 currencies, 3 periods). ERA5 box means equal Open-Meteo's ERA5 at lag 0 (r 0.998–1.000; SI temperature 0.4 °C apart, from Open-Meteo's elevation adjustment). The currency field of the balancing-price XML confirms RON (RO), PLN (PL), EUR (CZ), HUF (HU until Sep 2026) and EUR (HU from Oct 2026).

### 3.5 Comparison with the operators, every settlement period (2026-12-16 to 2026-12-24)

`experiments/data_check/targets_vs_operators.py` (7 s, from files on disk) compares the targets as published on ENTSO-E with the operators' data over the whole period, for 14 countries. ES, FR, HR, HU, NL and PT have no freely accessible settlement data (TenneT's needs a personal API key).
- `targets_vs_operators.csv` and `targets_vs_operators_months.csv`: share of equal periods and mean gap, in total and per month. These are the numbers of the paper's Table `tab:crosscheck` and most of `tab:corrections`.
- `processed_vs_operators.py` compares the prices in `X_{CC}.parquet` with the operators' directly, which also finds a source that has gone out of date (as above for RO). On the final data 13 of the 14 countries agree in at least 99.9% of the periods, and SI in 97.6% (mean gap about 1 €/MWh in October 2021 and June 2022).
- `volume_price_fit.csv`: a check of the volume that needs no operator data. The imbalance price should lie above the day-ahead price when the system is short and below it when it is long. 17 countries fit in 65% (LV) to 93% (HR) of the hours (rank correlation −0.32 to −0.80), ES and RS on ENTSO-E in only 55–56% (−0.14 and −0.07). NL's published volume passes this test (72%, −0.58) although it is another quantity; only the next file shows that.
- `es_volume_monthly.csv`: the ES volume against REE's monthly balancing energy (apidatos.ree.es, `data/raw/ree/balancing_energy_monthly.csv`).
- `volume_vs_control_error.csv` (from `volume_vs_control_error.py`): every published volume against the control error that remains after balancing (FRCE), of which ENTSO-E's LFC annual report 2025 gives monthly statistics per control block for 2024 and 2025 (`data/raw/lfc_report/`). The NL volume is this control error; in the other countries the standard deviation of the volume is 1.7 to 33 times as large. FI cannot be compared (the report gives the Nordic control error in mHz).

**What is known at the forecast time** (`experiments/availability/`, LightGBM):
- The intraday wind and solar forecasts for the hours before 08:00 Brussels time are close to the actuals on ENTSO-E, so they hold information from after the forecast. The pipeline no longer uses them for these hours (§4 step 13). In the run of 2026-12-06, which still did, leaving them out changed the MAE per group by −0.5% to +1.4% (nine countries).
- With every actual value one hour late, LightGBM's MAE rises by 15% in the median group of the final run and that of the naive forecast by 30%. The median skill of LightGBM therefore grows from 0.089 to 0.199, and it beats the naive forecast in 42 groups instead of 40. The attribution moves from the last price to the day-ahead price (`experiments/availability/FINDINGS.md`).

## 4. Preprocessing (`scripts/preprocess_all.py`, `process_country`)

The steps run in this order:

1. **Load ENTSO-E.**
   - Years before `CUTOFF_YEARS` are skipped for 15-min countries, so only the years with quarter-hourly targets on ENTSO-E are read: ES from 2022, RO 2021, FI 2023, HR 2024, PL 2024, SI 2021, CZ 2024. Hourly months at the start of such a year (ES until May 2022, RO January 2021, FI until May 2023) fall out in step 14. The prices of ES and FI were still set per hour for some time after that (§9.4).
   - Prices are converted to EUR.
   - **Publication errors are removed:**
     - balancing-energy prices beyond ±15,000 €/MWh (`BALANCING_PRICE_LIMIT`, the harmonised PICASSO/MARI limit) are blanked. This removes the SK aFRR Up prices of −529,189 and −146,147 €/MWh on 2025-09-21;
     - the periods in `BAD_DATA` are blanked (§9.5).
   - **HU Long and Short are swapped back until 2021-04-30 22:00 UTC** (local midnight of 1 May 2021, `SWAPPED_LONG_SHORT`). In the published data "Long" is above "Short" in every quarter-hour of 2019–2020, which dual pricing rules out (the long price is at most the short price); from 1 May 2021 HU is single-priced and the two are equal. After the swap, HU 2019–2020 has short ≥ long like every other dual-priced country.
   - **Imbalance volumes get one sign convention: positive = system long (surplus)** (`VOLUME_SIGN_FLIP`), the EB GL 'imbalance' definition and the convention of most TSOs. Both corrections were checked against the TSO's own data:
     - **AT** is read from APG (§3.3), whose sign is right; the flip only matters for quarter-hours APG does not cover. **Before 2024-12-01 except May 2020, Nov 2022, Jan 2023 and Jul 2024: × −1.** APG publishes the control-area imbalance in MW with positive = surplus (transparency.apg.at API from 2023, Deltaregelzone archive before). ENTSO-E AT equals −APG/4 (MWh per quarter-hour) in exactly those months and +APG/4 in the others, switching on month boundaries. In May 2020 and Nov 2022 ENTSO-E carries APG's operational rather than settlement values, so the inverted months are probably APG's final-settlement uploads. After the flip, ENTSO-E AT correlates positively with APG in every month 2019–2026 (≥ 0.65; below 0.9 only where APG revised settlement values).
     - **HU, whole period: × −1.** MAVIR publishes 'KE' (imbalance energy), whose sign is opposite to the EB GL imbalance (MAVIR BRP working group, 14 Aug 2025); the HU volume rises with the imbalance price in every month from April 2019, while every other country's falls. HU Jan–Mar 2019 volumes carry no sign at all and are blanked (§9.5). Oct 2026 shows a weaker, mixed relation to the price, probably MAVIR's new settlement (PICASSO/MARI accession); not changed.
     - **EE** needs no flip: its volume comes from the Baltic dashboard (§3.2), whose sign is surplus-positive throughout. ENTSO-E holds the inverted value in 2025.
   - **FI volumes are MW, not MWh per quarter-hour, and are divided by 4** (`VOLUME_MW_TO_MWH`). ENTSO-E FI equals 4 × eSett's imbalance (MWh) in every month checked 2023–2026 (median ratio 3.83–4.02).
   - **RS volumes come from EMS, and the ES and NL volumes are not used** (§3.3, §9.4). The earlier corrections of the ENTSO-E RS volume (`fix_rs_volume`: time shift and MW from 2025) are gone, because that series is another quantity.
   - The target columns get their final names (§1).
   - Balancing-energy prices are pivoted to one column per product and direction.
   - Header changes between years are merged: PL generation is "Biomass" until 2024 and "Biomass - Actual Aggregated" from 2025.
   - **BE gas, biomass, oil and "other" generation are added into one series** (`MERGE_COLUMNS`). Elia itself moved about 400 MW of gas, 165 MW of biomass and 26 MW of oil out of "Other" on 1 January 2021, so the four series change their definition within the training years, and only their sum does not.
   - HU procured balancing capacity comes as one (direction, tender id, Price/Volume) column triple per tender, with different tender ids every year. It is aggregated per direction into the total procured volume and its volume-weighted price (`procured_capacity`).
   - A file that cannot be read stops the run with its path, instead of being skipped silently.
2. **Join ERA5** on timestamp.
3. **Training window.** `TRAIN_START` cuts countries whose market changed so much that older data describes a different system:
   - **PL from 2024-06-14 00:00 local time.** PSE's balancing market reform introduced 15-min settlement and new imbalance pricing that day. Before it, the volume averaged +227 MWh, after it −76. PL now runs in 15-min mode, with about 19k training rows (2024-06-14 → 2024-12-31).
   - **RS from 2022-03-22** (local midnight). EMS's settlement data start on 1 January 2021, but wind generation and the day-ahead wind and solar forecasts only on 22 March 2022; with the earlier start all of them would be more than 10% missing and be dropped. Tested on 2025, the later start costs no accuracy (§9.9).
   - **DE from 2022-06-22** (`SETTLEMENT_START`). On that day the price formula changed from the net cost of balancing energy to the prices of the European platforms. The settlement data go back to 2019, but the older price is another definition; ENTSO-E's German prices start on the same day.
   - **CZ from 2024-07-01 00:00 local time.** OTE settles every 15 min with a single imbalance price from that day. Before it, CZ was hourly, and ENTSO-E "Long" held the price in the system's direction and "Short" the counter-imbalance price, which is a different target. CZ has about 17.7k training rows (2024-07-01 → 2024-12-31).
   - **AT from March 2020, CH from 2020, EE from February 2020** (local midnight): features broken at the start of the data (§9.8). Before these dates, the AT day-ahead solar forecast is a copy of the actual, and CH and EE solar cover only part of the fleet.
   - CZ prices are 0 or negative in 42–59% of surplus quarter-hours (per year). This looks like OTE's price rule for the surplus direction, not an error, and is kept.
4. **Resample** to the country's resolution: truncate to 15 min or 1 h, then take the mean. **Imbalance volumes in hourly countries are summed instead** (`hourly_energy`). They are MWh per settlement period, so an hour is the sum of its periods: the hourly value is mean × 60 / period length. That equals the sum for complete hours and scales up hours that are missing a quarter.
5. **SK single price.** Long and Short are both OKTE's imbalance settlement price (`isp`, §3.3). The run of 2026-12-06 still used ENTSO-E's values with the sign repaired (`fix_sk_one_sided_price`, removed): SK publishes one price per quarter-hour, in the Long or the Short field with 0 in the other, and from 1 July 2024 the Short field has the opposite sign.
6. **Regular time grid.** A complete 15-min or 1-h timeline is built from the first to the last timestamp that has targets. The data is left-joined onto it, so one row is always exactly one time step and missing periods become empty rows.
   - A country without targets both before and in 2025 is skipped. Currently that is LT. Countries in `EXCLUDED_COUNTRIES` (BA) are not processed at all.
7. **Gap report.** Every target gap is written to `data/processed/gaps_{CC}.csv`. Gaps longer than `GAP_FLAG` (1 day) print a warning saying whether they fall in train or test.
8. **Calendar features**, see §5.
9. **Hourly actuals are delayed to the end of their hour** (15-min countries only, `delay_hourly_actuals`). An hourly value labelled hh:00 covers hh:00–hh+1:00. Used from the hh:00 row, it would carry up to 45 minutes of the future, overlapping the t+15 to t+45 targets.
   - It applies to **actual** columns only: generation, load, border flows, balancing prices. Known-in-advance columns (forecasts, day-ahead price, net position) and weather are not delayed. ERA5 temperature and wind are instantaneous, and ssrd accumulates over the preceding hour.
   - A series is hourly on a given UTC day if it reports only on the full hour that day. Its value then appears from the hh:45 row (the hour's last quarter, consistent with the convention in §5) and is carried over hh+1:00–hh+1:30. Days with 15-min values are left as they are, so series that switch resolution (e.g. AT–CZ flows from 2024-07) are handled per day.
   - Number of actual columns with hourly values on at least some days (counted before the column filters): AT 6, BE 14, CH 10, CZ 3, DE 7, ES 27, FI 28, GR 12, HR 2, HU 12, NL 5, PL 3, RO 19, SI 23, SK 20. Which series they are is listed in §10.
10. **Blank means zero.** ENTSO-E leaves a value blank when nothing happened: a production type that produced nothing, or a balancing product that was not activated. In `generation` and `activated_balancing_energy_prices`, a blank is set to 0 when at least one other column of the same category reports at that timestamp **and the blank lasts at most 7 days** (`blanks_to_zero`, `MAX_ZERO_RUN`). In a longer blank the series was not published, and it stays missing. The limit was added on 2026-12-24; before, including the run of 2026-12-06, series that had ended were continued with zeros (§9.9). Step 9 runs first, so an hourly series in a category whose other columns are 15-min (e.g. AT biomass generation, AT and SK mFRR prices) is carried through its hour rather than set to 0 at :15, :30 and :45.
11. **Bounded forward fill.** Features are forward-filled for at most one hour: 3 steps at 15-min resolution, 1 step at hourly (`FFILL_LIMIT`).
12. **Column filters**, checked separately on the train part (before 2025) and the dev part (2025), and only on rows that have targets. A column is dropped if either part has:
    - more than 10% missing (`MAX_NULL_RATIO`);
    - one value covering more than 99% of rows (`MAX_DOMINANT_SHARE`).

    Since 2026-12-24 a column is also dropped if its **mean in 2025 lies more than 3 training standard deviations from its training mean** (`MAX_MEAN_SHIFT`). Such a jump is a change of coverage: the models would see only values they were not trained on (§9.9). The test values are not looked at.

    A column is also dropped if it is **more than 10% missing in the test part (2026), or ends more than 7 days before the test part does** (the second condition since 2026-12-25). Only availability is checked there, never the values. Without this check, a series the TSO stopped publishing would remove the test rows without it in step 14. Dropped this way in the final run: AT aFRR prices, CH and ES RR prices, CZ aFRR prices, SI aFRR and RR prices, and the EE net position, which ends on 8 October 2026.

    **Import total.** The raw `import - sum` is discarded, because it only added the borders reporting at that timestamp (§9.1). It is rebuilt after the filters as the sum of the kept border columns, only where every border has a value.
13. **Lags and leads**, built by row shift. Because of the regular grid, this is a shift in time. See §5.
    - Then `latest_published_forecast` keeps an **intraday wind or solar forecast** only if it was due on ENTSO-E at the forecast time, which is 08:00 Brussels time on the delivery day (Reg. (EU) 543/2013, Art. 14). Otherwise the day-ahead value of the same type and period takes its place, and an intraday column without a day-ahead counterpart is dropped. Added on 2026-12-16; the run of 2026-12-06 does not have it (§3.5).
14. **Drop incomplete samples.** Any sample with an empty feature or target is removed. The run prints, per split, how many samples are kept out of those with targets, and warns if more than 20% are lost.
15. **Column order.** The feature columns of `X_{CC}.parquet` are written in sorted order. They used to come from Python sets, whose order changes between processes (string hashing is randomised), so every preprocessing run had a different layout and saved models no longer matched the data.

## 5. Features and targets

Feature groups:
- **weather:** the ERA5 columns;
- **known in advance:** any column whose name contains "forecast" or "scheduled", plus the day-ahead price (`prices - value`) and the day-ahead net position;
- **actual:** everything else, including balancing prices, generation, load and imports;
- **target history:** `imbalance_price_long`, `imbalance_price_short` and `imbalance_volume`.

| | 15-min countries | Hourly countries |
|---|---|---|
| Value at t of every weather, known-in-advance and actual column | ✓ | ✓ |
| Target history | t, t−15 … t−285 min (20 values) | t, t−1 … t−4 h (5 values) |
| Weather, known-in-advance and actual history | t−15 … t−150 min (10) | t−1 … t−3 h (3) |
| Weather and known-in-advance future values | t+15 … t+150 min (10) | t+1 … t+3 h (3) |
| **Targets** | t+15 … t+75 min (5 horizons × 3 series = 15) | t+1 h, t+2 h (2 × 3 = 6) |

The value of each target at t is a feature (`…_t+0min` or `…_t+0h`). For balancing energy we forecast from t+15, so the price and volume at t are assumed known.

**Time convention.** All timestamps are UTC and mark the **start** of a period: the row labelled t holds the values of the period [t, t+15 min), or [t, t+1 h) in hourly countries.
- "Known at t" therefore means known once that period has ended, at t+15 min (t+1 h). That is the moment the forecast is made.
- So the first horizon, t+15 min (t+1 h), is the period that starts at that moment; t+75 min (t+2 h) is the period starting an hour later.
- This assumes the values of the period just ended are available immediately. In practice, TSOs publish imbalance prices and volumes, and ENTSO-E publishes actuals, with a delay of minutes to hours (§8).
- Hourly series in 15-min countries follow the same rule: an hour's value is used only from the row of its last quarter on (§4 step 9).

**Calendar features** (`TIME_FEATURES`) use the country's **local** clock (`LOCAL_TZ`). The cyclic ones are encoded as sin/cos, so 23:45 sits next to 00:00 and 31 Dec next to 1 Jan:
- `qh_of_day_sin/cos`: quarter-hour of the day (96 per day);
- `qh_of_hour_sin/cos`: position within the hour, since schedules change on the full hour. 15-min countries only;
- `dayofweek_sin/cos` and `is_weekend`;
- `day_of_year_sin/cos`;
- `is_holiday`: from the `holidays` package, using the local date.

**Column naming:**
- Target history: `imbalance_price_long_t-15min`, `imbalance_volume_t+0min`, …; forecast targets: `imbalance_price_short_t+30min`, … (§1).
- Other lagged columns have the spaces removed and a suffix: `generation-Solar-ActualAggregated_t-15min`.
- The values at t of the other features keep their original names: `generation - Solar - Actual Aggregated`.

**Data per country** (rows after all steps; train before 2025, dev 2025, test 2026; "Columns" counts the inputs of `X_{CC}.parquet` with all lags and leads, and `timestamp`):

| Country | Columns | Train rows | Train from | Dev rows (2025) | Test rows (2026) | Test to |
|---|---|---|---|---|---|---|
| AT | 562 | 168,700 | 2020-03-01 | 34,937 | 29,164 | 2026-10-31 |
| BE | 614 | 210,217 | 2019-01-01 | 35,030 | 28,530 | 2026-10-31 |
| CH | 424 | 175,161 | 2020-01-01 | 34,921 | 28,999 | 2026-10-31 |
| CZ | 618 | 17,653 | 2024-07-01 | 34,968 | 29,174 | 2026-10-31 |
| DE | 790 | 88,589 | 2022-06-22 | 34,800 | 29,029 | 2026-10-31 |
| EE | 168 | 42,663 | 2020-02-01 | 8,582 | 7,167 | 2026-10-31 |
| ES | 595 | 90,743 | 2022-05-23 | 34,643 | 27,790 | 2026-10-31 |
| FI | 660 | 56,583 | 2023-05-21 | 34,684 | 29,164 | 2026-10-31 |
| FR | 214 | 50,214 | 2019-01-01 | 8,266 | 7,229 | 2026-10-31 |
| GR | 540 | 35,358 | 2022-12-22 | 34,709 | 28,876 | 2026-10-31 |
| HR | 659 | 35,117 | 2024-01-01 | 35,040 | 28,949 | 2026-10-31 |
| HU | 660 | 177,811 | 2019-09-23 | 34,056 | 28,572 | 2026-10-31 |
| LV | 162 | 52,305 | 2019-01-01 | 8,751 | 7,293 | 2026-10-31 |
| NL | 682 | 165,639 | 2020-02-17 | 35,040 | 28,703 | 2026-10-31 |
| PL | 704 | 19,192 | 2024-06-14 | 34,937 | 29,164 | 2026-10-31 |
| PT | 203 | 51,107 | 2019-01-19 | 8,114 | 7,149 | 2026-10-31 |
| RO | 594 | 130,208 | 2021-02-01 | 34,845 | 29,174 | 2026-10-31 |
| RS | 191 | 23,878 | 2022-03-23 | 8,641 | 7,221 | 2026-10-31 |
| SI | 477 | 135,942 | 2021-01-01 | 33,551 | 28,694 | 2026-10-31 |
| SK | 618 | 195,684 | 2019-01-01 | 34,895 | 28,904 | 2026-10-31 |

These are the samples of the final run (preprocessed on 2026-12-25). Step 14 removes up to 7% of the rows with targets for a missing input (PT 2025 6.9%, FR 2025 5.6%, ES 2026 4.8%; SK 7.0%, RO 5.1% of the training rows), except in HU, which loses 11.9% of its training rows because its solar generation was not published before 23 September 2019.

## 6. Models and training (`scripts/train_models.py`)

- **Split.** By timestamp (§1): train before 2025-01-01 UTC, dev 2025, test from 1 January to 31 October 2026. Every model is fitted on train only. Dev is used for early stopping and hyperparameters; test is only used for the final metrics.
- **Scaling.** `StandardScaler` on X and y, fit on train only (LightGBM gets unscaled inputs but the same standardised targets).
- **Models** (`models` in `configs/default.yaml`), all trained per country:

| Model | What it is | Tuned on dev |
|---|---|---|
| `naive` | the value at t, carried forward to every horizon | – |
| `ridge` | linear regression with an L2 penalty, closed form on the standardised data | one penalty per target from a log grid (`ridge.alphas`); the run warns when the choice is at the edge of the grid |
| `lightgbm` | gradient-boosted trees, one model per target, Huber loss (δ = 1) on the standardised target like the network | number of trees (early stopping on dev MAE, patience 100, at most 2,000); fixed parameters in `lightgbm.params` |
| `nn` | `MultiOutputNN`: Linear(n_features → 256) → ReLU → Linear(256 → 256) → ReLU → Linear(256 → n_targets), one model for all targets; Adam, learning rate 1e-4, batch 1024, Huber loss (δ = 1) on the standardised targets, at most 100 epochs | epochs (early stopping on dev loss, patience 5) |
| `nn_ensemble` | the average prediction of all network seeds | – |

- **Network seeds.** Seeds 0–99 are trained. `nn` reports the mean and standard deviation of each metric over the seeds (the expected quality of one network and its training noise); `nn_ensemble` scores the seed average. Seeds 0–4 are saved for SHAP.
- **Determinism.** `training.deterministic: true` sets `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, so reruns on the same hardware give the same networks. LightGBM runs with `deterministic: true`; ridge is closed form.
- **Metrics per target:** MAE, RMSE, R² and SMAPE, in original units, on dev and on test.
- **Summaries.** Averages over horizons are reported **per target group**: long price, short price and volume, with the MAE skill against naive (1 − MAE / MAE naive). Where the short price equals the long price in at least 99% of a split's rows (single pricing), it is labelled "short price = long price (single pricing)" and left out of the summary. This is decided per split: CH is dual-priced in dev and single-priced in test.
- **Model files.** `models/{CC}/` is emptied before a country is trained. Its `manifest.json` records the feature and target names in model order; `run_shap_all.py` refuses to run when the processed data does not match it. Forecasts are saved in `results/predictions/{CC}.parquet`, so the plots never reload a model.

## 7. SHAP (`scripts/run_shap_all.py`)

- **Setup.**
  - `deep_shap` explains the network seeds 0–4 of the current run (`models/{CC}/`), after checking that the processed data has the feature layout of `manifest.json`. It is the method of `shap.DeepExplainer` (DeepLIFT's rescale rule, averaged over the background), computed in batches on the GPU since 2026-12-25: 2 seconds per network instead of about 9 minutes, with the same values (largest difference 4e-7 on RS and CZ; `tests/unit/test_deep_shap.py` compares it with the library).
  - The background is 500 random training rows. **1,000 random test (2026) rows** are explained; a country without test data would fall back to dev (2025). The split used is in `shap_info_{CC}.json`.
  - The rows are the same for every seed (random seed 42).
  - The additivity of the SHAP values (their sum plus the expected value equals the model output) is checked for every seed and the largest relative error is written to `shap_info_{CC}.json`.
  - This script explains the network only. LightGBM, iTransformer, DLinear and the average of the first two are explained by `experiments/model_zoo/shap_zoo.py`, on the same rows and with the same groups.
- **Grouping over lags.** SHAP values are additive, so each feature's columns (value at t, lags and leads) are **summed into one group**: `imbalance_price_long_t-15min`, `_t-30min`, … all count as `imbalance_price_long`.
- **Calendar pairs.** The sin and cos of a cyclic calendar feature are summed into one group in the same way (`qh_of_day`, `qh_of_hour`, `dayofweek`, `day_of_year`), since only together do they describe the position in the cycle. In the summary plots, a pair is coloured by that position (0 = start of the day, week or year, 1 = its end).
- **Averaging over seeds.** The grouped values are averaged over the 5 seeds. Since SHAP is linear in the model output, this explains the seed ensemble.
- **Outputs in `figures/`:**
  - `shap_raw_{CC}_{target}.npy`: grouped, seed-mean SHAP values (samples × groups);
  - `shap_test_features_{CC}.npy`: the scaled value of each group's column nearest to t (for calendar pairs, the position in the cycle), for colouring the plots;
  - `shap_feature_names_{CC}.txt`;
  - `shap_mean_abs_{CC}.csv`: mean |SHAP| per group and target, with a category column (calendar, weather, target history, or the ENTSO-E category);
  - `shap_category_{CC}.csv`: the same, summed per category;
  - `shap_stability_{CC}.csv`: agreement between seeds, given as the mean pairwise Spearman correlation of the feature rankings and the mean overlap of the top-10 features;
  - `shap_info_{CC}.json`: split explained, seeds, feature layout and training time of the models, additivity error.

  Before writing, the country's previous SHAP files and summary plots are removed, so `figures/` never holds two generations.

## 8. Built-in assumptions

These are deliberate choices. Together they make the results an **upper estimate** of what a deployed forecaster would reach.

| Assumption | Effect |
|---|---|
| Early stopping and hyperparameters use dev (2025); test (2026) is only scored | Dev scores are optimistic; test scores are not, apart from the next row |
| The column filters (§4 step 12) look at the dev values, and at whether each input is published in the test year | Inputs are chosen with 2025 data; 2026 data only decides which inputs exist |
| Models are trained on data before 2025 only, and not retrained on 2025 before the 2026 test | Test scores include a full year of ageing; markets changed in 2025 (§11). One refit on 1 January 2026 lowers the MAE of the best forecast by 1.6% (§11.5) |
| The ±std over seeds only measures training noise | It is not uncertainty about out-of-sample performance |
| The 2026 test year ends on 31 October | Test scores miss November and December |
| ERA5 values at t and in the future stand in for a paid weather forecast of the same or better accuracy | Weather forecast error is ignored |
| Actual generation, load, flows and balancing prices of the period just ended are known at the forecast time (§5, time convention) | ENTSO-E publishes these with a delay; a market participant would see them later. Hourly actuals are only used once their hour is over (§4 step 9) |
| Imbalance price and volume, and balancing-energy prices, are known at t; the forecast starts from t+15 | The value at t is a feature and the basis of the naive baseline |
| Day-ahead price and net position are known for the whole day in advance | They get future values like forecasts |
| Countries are compared only within groups of similar design | Horizons, training windows and pricing rules differ between countries |

## 9. Known issues

### 9.1 Fixed since the previous version

**Fixed on 2026-12-24 by the comparison of §3.5. The forecasts, SHAP values and tests of the run of 2026-12-06 predate all of this; the PICASSO event study already uses it.**
- **Settled values** for the AT, DE and SK prices and volumes, the RO and CH prices and the LV volume (§3.3). The largest single error: SK on 19 Jan 2026 19:45 UTC, 25,907.54 €/MWh on ENTSO-E against a settled 244, which alone would be 86% of the squared error of the naive SK price forecast in the test period.
- **The RS volume** is read from EMS and **the ES volume is not used** (§9.4). Both had been "corrected" before (time shift, MW, implausible days), but the series are not the system imbalance.
- **The SI volume** is Borzen's activated balancing energy; ENTSO-E's series changes its definition several times.
- **LV balancing prices** come from the Baltic dashboard, so LV gets two more inputs.
- **Intraday forecasts** are used only from their publication time on (§4 step 13).
- Effect of the two bad volumes on the headline of the old run: without the ES and RS volume the median MAE skill of the LightGBM + iTransformer average is 0.116 instead of 0.119, and it still beats naive in 95% of the groups.

Fixed on 2026-12-16 (raw data extended to 2026-12-15; in use since the final run):
- **HU aFRR prices missing from October 2026.** entsoe-py 0.8.1 reads only the first `<Period>` of each balancing-price TimeSeries. Since October 2026 MAVIR publishes one Period per block of quarter-hours with activation, so the stored 2026 file had no aFRR prices after September; the column filter then dropped HU's aFRR price features as missing in test, so the results of 2026-12-06 have none. `scripts/entsoe_balancing.py` parses every Period and `fill_entsoe_gaps.py` uses it; the 2026 balancing prices of every country were re-parsed with it. From October HU publishes a price only in quarter-hours with activation in that direction (blank-means-zero applies). Check: HU aFRR Up vs HU imbalance price Oct–Dec 2026, r = 0.96.
- **Earlier years checked.** Two days per year 2019–2025 for every country, parsed both ways from the raw API XML. The stored aFRR prices hold every quarter-hour the corrected parse finds (they were downloaded before the parser problem mattered). The exception is GR, where the stored files have only mFRR although the API has aFRR from late 2023 to early 2025; GR has no aFRR in 2025–26, so the column would be dropped anyway.

Fixed on 2026-12-05 by the data check of §3.4 (every country except EE re-preprocessed and retrained):
- **SK prices in the Short field** (§4 step 5): the long-price target was 0 and the short price had the wrong sign in 2–17% of 2025–26 quarter-hours (up to 61% in Jul–Oct 2024).
- **RS imbalance prices** now come from EMS's final settlement (§3.3); ENTSO-E served preliminary values in 17 of 71 months, including every test month from July 2026.
- **Revised values**: the imbalance prices and volumes of Sep 2025 – Nov 2026 and CH load 2025 replaced with the current API values (§3.1).
- **FI volumes** were MW; now MWh per quarter-hour (§4 step 1).
- **Zeros published for missing data** blanked: SK volumes on 36 days, CZ volume and prices on the afternoon of 4 Jul 2025, LV volumes on 31 Dec 2024 (§9.5).
- **Feature series with wrong time labels or content** (§9.8):
  - FR generation and load were 1 h late in parts of 2023–24, the FR forecasts in summer 2021, SK generation in 2019, and SI solar in Sep–Oct 2025 (early) and Jan–Feb 2026 (late). All are shifted back.
  - CH actual load now comes from Swissgrid.
  - Forecasts that were copies of the actuals are removed: the CH load forecast and the AT solar forecasts.
  - Broken CH forecasts are dropped.
  - Partial-coverage solar starts are cut: AT trains from March 2020, CH from 2020, EE from February 2020.

Fixed earlier on 2026-12-05 (HU and EE retrained):
- **HU prices in EUR from October 2026.** MAVIR publishes imbalance and balancing-energy prices in EUR from local midnight on 1 October 2026: Sep 2026 imbalance median ~36,000 (HUF) against a day-ahead median of 192 €/MWh, then 209 against 246 in October. The pipeline divided them by the HUF rate for the whole period, so HU prices from October 2026 were about 390× too small (median 0.6 €/MWh), which corrupted the last five weeks of HU's test targets.
- **EE preprocessing failed.** The Baltic dashboard frames lacked the `_source_priority` column that `load_entsoe_data` sorts on, so EE could not be preprocessed after the polars migration.

Fixed on 2026-11-17 (the earlier outputs are in `archive/2026-11-17/`):
- **Feature order changed between preprocessing runs** (§4 step 15), so models, scalers and processed data from different runs did not match. Evaluation re-aligned columns by matching means and variances, which cannot tell apart columns that are identical in training (e.g. `qh_of_hour_sin/cos`, SK intraday and day-ahead solar forecasts), and SHAP did no re-alignment at all. Columns are now sorted, every model directory has a manifest of its feature layout, and SHAP refuses data that does not match it.
- **Stale models.** The "best" model was always seed 0 (the config had `seeds: 1`), while seeds 1–4 were from an earlier run with another column order (their 2025 MAE was 1.5–3.4× that of seed 0 for FR and PT). SHAP averaged them with seed 0. `models/{CC}/` is now emptied before every training run.
- **SHAP files of different runs.** CH to SK still had SHAP tables from a run whose models had been overwritten, and `figures/` held two generations of summary plots (`pricesLong` and `prices__Long`, BA at 15 min). SHAP now removes a country's old outputs before writing.
- **Training stopped after AT**, because it imported `scripts.evaluate_saved_models`, which is not importable when the script is run by the CLI. Dev and test are now scored inside `train_models.py`.
- **Test rows lost silently** in ES, GR and HU (§4 step 12).
- **HU Long and Short swapped until 1 May 2021** (§4 step 1).
- **Names.** The targets are `imbalance_price_long`, `imbalance_price_short` and `imbalance_volume` everywhere (§1).

Fixed later on 2026-11-17, after checking ENTSO-E against the TSOs' own data (the earlier AT, HU and RS results are in `archive/2026-11-17-pre-datafix/`, the BA outputs in `archive/2026-11-17-BA/`):
- **AT volume sign** was inverted in 67 of 72 training months, while dev and test used the other sign (§4 step 1).
- **HU volume sign** was opposite to every other country (§4 step 1); HU Jan–Mar 2019 volumes had no sign (§9.5).
- **RS 2025+ volumes** were 1–2 h early and in MW, so the hourly target was 4× too large and misaligned with the inputs (§4 step 1).
- **BA** is excluded (§9.7). Its prices were also treated as EUR although ENTSO-E publishes them in BAM (1.95583 BAM/EUR).

Fixed before that:
- **Import sum.** The raw `sum` only added the borders reporting at that timestamp. Hourly borders are blank at :15, :30 and :45, so the sum followed a sawtooth (wrong in 73% of RO rows, 63% BE, 58% HU, …). It is now rebuilt from the kept border columns (§4 step 12).
- **`generation_import`** repeated `generation` and `import` column for column, and is no longer loaded.
- **Calendar features** were in UTC, as raw integers, without a quarter-of-the-hour feature, and the holiday flag used the UTC date. All of this is fixed (§5).
- **Day-ahead price and net position** now get future values.
- **Hourly volume** was averaged instead of summed over the hour (§4 step 4).
- **Test split.** The test set was the last 20% of each country's rows, so test periods differed between countries. It then became calendar year 2025 for all of them, and 2026 when 2025 became the dev year (§1).
- **December 31** was missing for every year; it is now filled (§3.1).
- **SK aFRR price spike and the ES volume error** are removed (§4 step 1, §9.5).
- **Hourly actuals in 15-min countries leaked up to 45 minutes of the future.** An hourly value labelled hh:00 was forward-filled from the hh:00 row, so at t = hh:00 the model saw an average over the periods it was forecasting. Such values are now used only from hh:45 (§4 step 9).
- **Hourly series in mixed categories were set to 0 at :15, :30 and :45** by the blank-means-zero step (for example AT biomass generation, AT and SK mFRR prices), giving a sawtooth. They are now carried through the hour (§4 step 10).
- **HU procured balancing capacity was skipped silently**, because the loader did not recognise its three-level header and only printed a message. It is now aggregated (§4 step 1), and unreadable files stop the run.
- **Calendar sin/cos pairs** were two separate SHAP features; they are now one group (§7).

### 9.2 Duplicate and near-duplicate features

These pairs correlate at |r| > 0.99 in the data of the final run (values at t, all samples), so SHAP splits the credit for one piece of information between two columns:
- **Long and short price.** They are identical in the test year in 15 countries: all but ES, FR, NL, PT and RO (in HU in all but one quarter-hour, §9.5). Over all years r is also 0.997 in FR. LightGBM spreads the credit over both copies, because each tree sees a random half of the inputs: for the BE price they get 19% and 15%, against 27% for the day-ahead price. The model comparison (`load_mean_abs` in `experiments/model_zoo/shap_zoo.py`, since 2026-12-24) adds the attributions of the two; the files in `figures/`, the viewer and the table in §11.4 still show them separately.
- **Intraday and day-ahead wind and solar forecasts:**
  - solar (r 0.995–1.0): BE, CZ, DE, ES, FI, GR, HR, HU, NL, PL, PT, RO and SK (identical in SK);
  - onshore wind (r 0.991–0.999): BE, DE, ES, FI, GR, HR, LV, NL, PL, PT and RO;
  - offshore wind: NL (r 0.999).
- **Actual solar generation and its forecasts** (r 0.991–0.997): CZ, DE and HR.
- **Actual load and its forecast:** CZ (r 0.996), ES (0.990) and FR (0.994).
- **FR FCR prices:** up and down (r 0.9999), and both with the day-ahead price (0.998).
- **PT `import - ES` = `import - sum`**, since PT has only one border.

**Hourly series on the 15-min grid.** Their lags at t−15, t−30 and t−45 repeat the same value, so the lag columns are partly copies of each other. §10 lists these series per country. Summing SHAP over lags (§7) removes most of the credit splitting this causes.

### 9.3 Data gaps that remain

- **LT** is not modelled (no 2025 imbalance data); **BA** is excluded (§9.7).
- **CH, RS:** no net position. The EE net position ends on 8 October 2026 and is dropped.
- **RS prices** were EMS's preliminary values on ENTSO-E in several months; they are now read from EMS's final settlement (§3.3).
- **GR:** the targets are missing from 2022-12-28 to 2023-12-31 and there is no volume data for 2019–2022, so GR effectively trains on 2024 only (35k rows). GR net position ends on 2025-09-30, so it is dropped (25% missing in 2025).
- **HR, PL:** one year or less of training data (HR 2024; PL from 2024-06-14). These are the most likely to suffer from distribution shift.
- **PT:** a 2-day target gap starting 2025-04-27 (the Iberian blackout of 28 April). The generation forecast is missing 2025-01-13 → 02-01.
- **SK:** imbalance volume is missing 2021-01-20 → 04-11.
- **31 December in some years** (found on 2026-12-25, during the final run). entsoe-py's import query drops a border without any import in the requested window. The one-day requests of the fill step therefore lost idle borders, whose flow ENTSO-E publishes as zero, and the pipeline drops the day as incomplete. Since 2023 this affects AT and HU (2023 to 2025), FR (2023, 2024), SK (2023, 2025), PL (2024, 2025), LV and RS (2023), BE (2024), FI and GR (2025): one to five days per country in training and validation, and in the test period only the first 2.5 hours of 2026. No value in use is wrong, so the final run was not restarted. The query is corrected (`_import` in `scripts/fill_entsoe_gaps.py`); to recover the days, fetch 31 December again for the category `import` and run the preprocessing and all models anew.
- **Balancing-energy prices missing for all of 2025:** BE (ends 2024-11-30), dropped. LV ends on ENTSO-E on 2024-10-08 and is read from the Baltic dashboard (§3.2).
- **Balancing-energy prices that stop later:** NL aFRR and mFRR on 2025-09-26, CH, ES and PT RR in December 2025 (the European RR platform closed), AT aFRR on 2026-07-01, SI all products on 2026-06-30, CZ aFRR from 2 to 23 Sep 2026 and again from 2026-10-16. Checked on 2026-12-24 with raw API requests: nothing is published after these dates. AT, BE, ES, NL, PT and SI therefore have no balancing-energy prices, and CZ keeps only mFRR Up. HU's aFRR prices go on after the accession to PICASSO on 1 October 2026, in EUR.
- **Reserve capacity is not used.** Only three countries have such series on disk, and all of them are dropped as too incomplete: FI contracted reserves until 2025-08-14, PL from 2025-01-01 to 02-02, HU procured capacity for a small share of 2023–2025. For FI and PL, ENTSO-E holds more than these files (checked on 2026-12-25); the category was left out because it would exist in too few countries to compare them.
- **Wind/solar forecasts start late:** RS 2022-03-22 (kept, because RS trains from that day), CH intraday 2025-03-31 (dropped), SK intraday 2019-03-12 (kept).
- **Dropped as more than 10% missing** in training or 2025, per country (most are series that are blank for longer than 7 days, §4 step 10): HU 16, FR 15, SI 15, PL 12, DE 9, PT 9, BE 7, ES 7, FI 7, GR 7, LV 6, NL 6, CH 5, RO 5, EE 3, SK 3, CZ 2, HR 2, RS 1, AT 0. The kept series are listed in [entsoe_availability.md](entsoe_availability.md).
- **Weather** is a mean over a lat/lon box, not over the country's shape, and is not weighted by population, load or capacity.

### 9.4 Volume definitions

- Imbalance volumes are in MWh per settlement period; ENTSO-E declares MWH for every country. FI is published in MW and divided by 4 (§4 step 1).
- **The TSOs do not all publish the same quantity.** RS and SI use the balancing energy activated to cover the imbalance, with the sign reversed (RS including netting). DE is the balance of the grid control cooperation. The others are used as the system imbalance the TSO reports.
- **Three volumes on ENTSO-E are not the system imbalance** (found on 2026-12-24 with the checks of §3.5):
  - **ES, from January 2020.** In 2019 the monthly sums equal REE's net balancing energy (r 0.995). From January 2020 the series is about a tenth as large (3–16% of the balancing energy activated per year), and its monthly sums do not follow REE's balance. It fits the side of the price in 55% of the hours. No open quarter-hourly source was found (REE's e·sios needs a personal key; ENTSO-E no longer serves activated volumes over the API), so the ES volume is not used (`UNUSABLE_VOLUME`).
  - **RS, whole period.** 11–26 MW on average per year against 78–93 MW activated and netted by EMS, r 0.1–0.2 with it, 55% fit; with EMS's energies 89%.
  - **NL, whole period** (published for 2019 and from 23 May 2023). It is the control error that remains after balancing: 4 × the volume has the monthly mean, standard deviation and percentiles of the FRCE that ENTSO-E's LFC annual report gives for the Dutch block, in all 24 months of 2024 and 2025 (median difference 0.3 MW, r of the monthly standard deviation 1.00). It fits the side of the price in 72% of the hours (rank correlation −0.58), like a real system imbalance, because the error left after balancing usually has the sign of the imbalance. TenneT's own balance data need a personal API key, so the NL volume is not used (`UNUSABLE_VOLUME`).
- **NL has two prices** only when energy is activated in both directions without a clear trend (ACM decision of 2 March 2022, ACM/UIT/570957); otherwise long and short pay the same price. Two prices were rare until 2023 (8% of the quarter-hours) and are common now (26% in 2025, 40% in 2026). TenneT published the activated energy 5 instead of 2 minutes late from 3 December 2024 to early July 2025.
- **SI is MWh, not MW.** The jump at the switch to 15-min settlement in January 2021 (×2.5) is a change of definition; from then on ENTSO-E's values are the size of Borzen's energies.
- The sign is positive = system long (surplus) everywhere after the AT and HU corrections (§4 step 1). The data alone (the volume–price relation, which matched APG's own sign in every AT month) confirms it for BE, CH, CZ, DE, FI, FR, GR, HR, LV, PL, PT, RO, SI and SK, and for EE with the Baltic dashboard volume (§3.2; volume–price corr negative in every month 2019–2026). The ES and RS series on ENTSO-E hardly show this relation (see above); RS does with EMS's energies.
- The hourly countries' values are the sum over the hour (§4 step 4).
- **Hourly prices on the 15-min grid.** ES and FI publish quarter-hours from May 2022 and May 2023, but the price was still set per hour (found on 2026-12-26). In ES the four quarter-hours of an hour have the same price in every hour until 30 November 2024. Since 1 December 2024, when the 15-minute settlement period came into force, this is so in 0.2% of the hours. In FI the settlement period was 15 min already, but the price changes within the hour only since 19 March 2025. The values themselves are right (FI equals eSett). So the 15-min models of ES and FI learned from hourly prices: within an hour, the price at t is the exact answer for the quarter-hours that follow, which is no longer true in the test year. This may be one reason why a refit on the data up to 2025 helps the FI price more than most: the MAE of the average falls by 4.1% with one refit and by 4.9% with quarterly ones (ES long price: 2.3% and 4.4%; median of all groups: 1.6% and 2.2%, §11.5). In the other 15-min countries, equal prices within an hour come from the price rules (39% of the training hours in CH and HR, 34% in SK, at most 18% elsewhere).
- **Hourly countries with 15-min prices.** FR, LV and RS have them from 2025-01, EE and PT from 2025-04 (§1; checked on the raw prices, which change within the hour from then on). Their targets since then are hourly means (prices) or sums (volumes) of quarter-hour values, while training used native hourly (FR: 30-min) settlement. The price target is therefore smoother in the dev and test years than in training. The paper keeps the hourly aggregate and states it as the target definition; modelling them at 15 min becomes possible once enough 15-min history exists.

### 9.5 Removed publication errors

They are removed in the loader and documented in the constants `BALANCING_PRICE_LIMIT` and `BAD_DATA` in `preprocess_all.py`.

- **HU imbalance volume, Jan–Mar 2019:** every value is positive (absolute values without a sign); from 1 April 2019 the series is signed. Blanked. One-signed months also occur in PL 2019–20, RO 2020-04 and RS 2019–21, all before those countries' training windows.
- **SK imbalance volume, exactly 0 for whole local days:** 27 Oct 2024, 12 Feb – 9 Mar 2025, 30 Mar 2025, 1–7 Jun 2025 and 26 Oct 2025 (three are DST-change days). The API serves the same zeros; OKTE's final settlement has the real system imbalance on these days. 36 days, 35 of them in the 2025 dev year; the volume now comes from OKTE (§3.3).
- **NL imbalance prices, 1 Jan 2019 – 16 Feb 2020 and 21 May – 11 Jul 2020** (local days): "Long" holds the price of upward activation and "Short" that of downward activation, with 0 where nothing was activated, instead of the prices for long and short BRPs. The long price is above the short one in 60% of the quarter-hours of 2019, which the Dutch rules exclude. Blanked. From 14 June 2020 only the two-price periods are swapped, but no other source could confirm the rest. After 11 July 2020 the long price is above the short one in 16 quarter-hours (10 of them on 13–14 Feb 2021); these are kept.
- **NL generation and load, single quarter-hours:** 11 values of "Other" generation between 8 April and 27 August 2023 are about 17 GW too high (18–28 GW; the load is 10–13 GW), one value each of the waste and solar plants' own consumption is 3,658 and 200 MW between zeros, and 4 load values are 1.8–4.1 GW away from both neighbours. In the repeated hour of the autumn clock change of 2020, 2024 and 2026, part of the plants is missing. Blanked; the forward fill puts the value before in their place.
- **CZ imbalance volume and prices, 4 Jul 2025 10:00–22:00 UTC:** all exactly 0 on ENTSO-E (API too), between quarter-hours priced at 3,000–12,000 €/MWh. Blanked.
- **LV imbalance volume, local day 31 Dec 2024:** all 0 on ENTSO-E (API too), while the Baltic dashboard has real values; the volume now comes from the dashboard (§3.2).
- **HU imbalance prices, two quarter-hours (kept):** HU has had one price since May 2021, but ENTSO-E holds long 0 and short 421 €/MWh on 25 Jan 2023 07:00 UTC, and long −134 and short +134 on 27 Jan 2026 00:30 UTC. Which value is right is not known, because MAVIR's settlement data are not freely accessible.
- **SK aFRR Up price** of −529,189 and −146,147 €/MWh on 2025-09-21 at 21:30 and 21:45 UTC:
  - far outside the PICASSO price limits of ±15,000 €/MWh;
  - the wrong sign for an upward price;
  - while the imbalance price in the same quarter-hours was normal (45–75 €).
- **ES imbalance volume:** up to 1,809 MWh, flat for hours, on 9 and 18–24 February 2025. These days were blanked before; the whole series is no longer used (§9.4).
- **DE imbalance volume:** 8,372 MWh on 15 Feb 2024 10:30 UTC against 68 in the settled data; the volume now comes from the TSOs (§3.3).

### 9.6 Other open points

- **The SK price contains the day-ahead price by rule.** When the system is short, the settlement price was at least 1.5 × the day-ahead price from 17 Nov 2021 to 31 Aug 2025 and has been at least 1 × since (OKTE's operating rules; seen in the data). Part of the day-ahead price's importance in SK is therefore built in, and the rule differs between train, dev and test.
- **Countries left out because national data were not available on ENTSO-E:** DK, IE, IT, NO and SE have no imbalance price for the country as a whole. What ENTSO-E has instead (API, checked on 2026-12-26):
  - **DK:** prices per bidding zone; the volumes of DK1 and DK2 end on 2025-07-22.
  - **IE:** nothing under the codes of Ireland and Northern Ireland; the joint market (IE_SEM) has prices since June 2023 and volumes without long gaps since October 2023.
  - **IT:** prices per bidding zone, a volume for the whole country only.
  - **NO:** prices and volumes per bidding zone (NO1–NO5), for NO1 both since November 2021.
  - **SE:** prices per bidding zone; the volume is national and hourly until 2025-08-13, and per zone since 2025-06-04.
  - The series of NO and IE_SEM are longer than the training data of CZ, PL and HR, so a study at the level of zones could use them.
- **`experiments/` is git-ignored**, so the code of the model zoo, significance tests, SHAP for all models, PICASSO study and data checks is not versioned.
- **The network is untuned.** Huber loss aims at the median while R² and RMSE reward the mean. There is no regularisation, and training stops after a few epochs (100 seeds train in about 1 minute per country).
- **SMAPE** is reported but is not meaningful for series that cross zero, which includes both prices and volumes.

### 9.7 Why BA is excluded

Checked against NOSBiH's own publications (nosbih.ba: imbalance prices, hourly system deviation) and the SERC annual reports (derk.ba) on 2026-11-17:
- **The ENTSO-E volume is not the system imbalance.** 2019–2021 is never negative and 52–66% exactly zero. From 2022 the yearly total |volume| is 18–63× SERC's total BRP imbalance (2023: 5,758 GWh against 92 GWh; BiH transmits about 18,700 GWh a year), and it does not correlate with NOSBiH's hourly deviation at any time shift (|r| < 0.16; NOSBiH's averages 10–20 MW).
- **Prices are published in BAM, not EUR.** The XML says BAM, and the values equal NOSBiH's KM/MWh prices in 91–98% of hours (Oct 2024, Jun 2025). Converted at the fixed 1.95583, they are close to SERC's annual average imbalance prices.
- **Prices are administered.** They are pay-as-bid extremes of activated aFRR/mFRR energy times SERC-set coefficients, falling back to aFRR bid prices when nothing is activated, and to 0 for the long price when there are no bids (Energy Community, *State of balancing markets 2023*). That explains the long price of 0 in about 58% of 2020–21 hours and the few distinct, round prices.
- **No test year.** ENTSO-E has no BA data after 2025-12-04 (prices) and 2025-12-08 (volumes). NOSBiH itself still publishes 15-min prices and the hourly deviation, so BA could be rebuilt from those sources if needed.

### 9.8 Feature series corrected for wrong time labels and wrong content

Every feature series used in `X_{CC}` was checked on 2026-12-05 (scripts in `experiments/data_check/`):
- **Clock:** each series against references with a trusted clock:
  - ERA5 irradiance for solar (morning-ramp timing per day);
  - RTE éCO2mix (FR) and Swissgrid (CH) for load;
  - neighbours' day-ahead prices;
  - the reverse cross-border flow;
  - the verified imbalance price for balancing prices;
  - the series' own weekday profile in the same month of the other years (`profile_timing.py`, `feature_timing.py`).
- **Content and units:** level breaks, resolution switches, forecast/actual ratios and copies, published zeros, spikes (`numerics_check.py`).
- **Mechanics:** every base feature of `X` was rebuilt independently from the loader output (`rebuild_features.py`). All match.

The API serves the same values as the stored files, so these errors are in the published data. They are corrected in the loader:

| Country | Series | Period | Problem | Correction |
|---|---|---|---|---|
| FR | whole generation file | 29–31 Aug, 4–6 and 9–12 Sep 2023, 15 Sep 2023 – 1 Apr 2024 | 1 h late (ERA5 solar ramp +0.7 h; all production types shift together) | `TIME_SHIFTS` −1 h |
| FR | actual load | 21 Jul – 31 Oct 2023, 1 Feb – 31 Mar 2024 | 1 h late against RTE's consumption (ramp +0.6 h against a −0.5 h baseline) | −1 h |
| FR | day-ahead wind and solar forecast | summer time 2021 (28 Mar – 31 Oct) | 1 h late (CEST labelled as CET) | −1 h |
| SK | whole generation file | 1 Jan 2019 – 4 Feb 2020 | 1 h late (ERA5 solar ramp +1.0 h) | −1 h |
| SI | solar generation only | 1 Sep – 25 Oct 2025 / 1 Jan – 28 Feb 2026 | 1 h early / 1 h late; the other types keep their profile | +1 h / −1 h |
| NL | wind and solar forecasts, day-ahead and intraday | until 2 Dec 2021 / since then | hourly means written at the end of the hour and interpolated to quarter-hours, so 37.5 min late throughout; until 2 Dec 2021 the hours (already UTC) were also converted from local time to UTC, so in total 22.5 min early in winter and 82.5 min early in summer time (sunrise and sunset hours, ERA5 irradiance, actual wind and solar). Rechecked on 2026-12-25 to October 2026 (`experiments/data_check/nl_forecast_clock.py`): the solar lag is the same in every month since 2022 (within 6 min). In the winters of 2020 and 2021 the solar forecast is 20 min early at its centre, but its sunset and the wind forecasts have the right clock, so this is the shape of that forecast and not corrected | `TIME_SHIFTS` +0.5 h / +1.5 h / −0.5 h |
| CH | actual load | 2019 – Aug 2021 and Sep 2023 – Dec 2024: 1 h late; Sep 2021 – Dec 2022: a copy of the load forecast; 2026: not the measurement (r 0.76) | wrong clock and content | read from Swissgrid's measured consumption (§3.3; r = 1.000 where ENTSO-E is a measurement) |
| CH | load forecast | Sep 2021 – Dec 2022 | equal to the measured consumption 1 h late, so its future leads leaked actual load | blanked (`FAKE_VALUES`); the column is then more than 10% missing in training and dropped |
| CH | day-ahead solar and wind forecasts | 2020–2023 | solar forecast 0.07–0.14 × the actual (×25 jump in 2024); wind forecast exactly 0 | columns dropped (`DROP_COLUMNS`) |
| CH | solar generation | 2019 | covers only part of the fleet (peak ~300 MW against ~1,800 MW from 2020) | blanked; CH trains from 2020 |
| AT | day-ahead solar forecast | Jan 2019 – Feb 2020 | exactly 2 × the actual solar (r = 1.000) | blanked; AT trains from March 2020 |
| AT | intraday solar forecast | 32 of 36 months 2019–2021 | 2.0–2.2 × the actual solar (r = 1.000) | column dropped |
| EE | solar generation | 2019 – Jan 2020 | a constant 0.7 MW without a daily profile | blanked; EE trains from February 2020 |

- **Blanks survive the later steps.** `FAKE_VALUES` blanks are re-applied after blank-means-zero and the forward fill (§4 steps 10–11), so they cannot become zeros.
- **Training starts.** The new `TRAIN_START` for AT, CH and EE (§4 step 3) keeps those features for the remaining years. Without it, the column filter would drop them as more than 10% missing.

**Checked and left as they are:**
- **NL load and "Other" generation change their definition** at the turn of March and April 2023: in April to June, the load fell by 6–12 MW per W/m² of irradiance until 2022 and by 1–4 since, and "Other" rose by 4–7 MW per W/m² until 2022 and by 13–16 since. Both seem to include small-scale solar generation since then; "Solar" holds only about 60 MW of metered plants. The day-ahead load forecast keeps its midday dip, so it is a forecast of another quantity (r with the load 0.80 in 2022, 0.43–0.67 since).
- **FR forecasts are about 0.5 h ahead of the actuals in every year.** In Jul–Dec 2025 the hourly values look like the instant at hh rather than the mean over the hour. These are sub-hour definitional offsets, not label errors.
- **AT solar.** The actual and forecast levels jump ×2.5 in 2023 and again in 2024 relative to ERA5 irradiance. That is partly real fleet growth (about ×1.7 and ×1.3) and partly TSO coverage changes, which cannot be separated without capacity data.
- **Solar booms.** HR (2025) and LV (2026) solar and LV wind (2026) rise sharply, with the actuals and forecasts agreeing.
- **Flows.** Border flows are aligned with their reverse flows at lag 0. Months with only zeros are flow-direction swaps or outages (PL–SK, Apr–May 2024).
- **Published zeros.** Whole months of zeros are published zeros (Krško refuelling in Apr 2021, Oct 2022 and Apr 2024; RO nuclear in Sep and Oct 2026), not gaps turned into zeros. In RO both Cernavodă units were shut because of the low Danube, on 28 July and 13 August 2026 (Nuclearelectrica), and the gas-fired generation rises by about 400 MW in the same weeks.
- **SK load.** SK load leads its forecast by about 0.5 h until Jan 2022, a sub-hour offset.
- **HU and EE load.** HU load in Jun–Aug 2025 and EE load in summer show sub-hour or non-persistent offsets against the forecast that the profile test does not confirm.

### 9.9 Zeros after the end of a series, jumps in coverage and changes of definition (found on 2026-12-24, in the run of 2026-12-06)

All were found while adding NL. They are fixed in the pipeline (§4 steps 1, 10 and 12); this section describes what they did in the run of 2026-12-06.

**Series that end, continued with zeros.** "Blank means zero" also filled the time after a series had stopped, as long as another column of the category reported. In columns that the models used:

| Country | Series | False zeros |
|---|---|---|
| AT | aFRR prices | since 1 Jul 2026 (4 of the 10 test months) |
| CZ | aFRR prices | 2–23 Sep 2026 and since 16 Oct 2026 |
| FI | FCR Up price | 30 Apr – 31 Aug 2025 |
| PT | aFRR prices | 13 Mar 2024 – 17 Nov 2025 |
| CH, PT | RR prices | since the European platform closed in December 2025 |
| HU | solar generation | 1 Apr – 22 Sep 2019 |
| RS | wind generation | until 21 Mar 2022 |
| LV | solar generation | until 2023 |
| DE | coal-derived gas generation | until Dec 2022 |
| ES | pumped-storage generation | until 11 Dec 2022, except three days in August |
| HU | hard-coal and geothermal generation | until 12 Sep 2020 |

**Jumps in coverage.** Four series have a 2025 level far outside their training range (distance of the means in training standard deviations): CH run-of-river generation (15.9; 0.16 → 0.92 GW on 1 January 2025; until 2024 it covered 12% of the plants, 2.1 of 17.5 TWh in 2023 according to the Swiss Federal Office of Energy), NL biomass (8.4), RS biomass (3.9) and FR waste (3.1). The linear models and the MLP extrapolate from them, so their attribution is an artefact:

| Share of the attribution | MLP | DLinear | LightGBM | iTransformer |
|---|---|---|---|---|
| CH run-of-river, long price | 18.2% (rank 1) | 21.9% (rank 2) | 0.6% | 0.4% |
| CH run-of-river, volume | 17.5% (rank 2) | 2.6% | 2.8% | 1.3% |
| RS biomass, volume | 30.7% (rank 1) | 17.3% (rank 2) | 2.3% | 0.9% |

In these three cases the two models that the paper explains are hardly affected. LV solar generation (false zeros until 2023, table above) is different: it takes 18.8% of the MLP's attribution of the LV price (rank 2, level with the price itself), and in the average of LightGBM and iTransformer 3.4% of the price (rank 3) and 5.9% of the volume (rank 2). It is gone in the final run.

**Changes of definition that this rule misses.** The rule compares the mean of 2025 with the training mean, so it finds neither a change inside the training years nor one in the test year. A search through all generation, load and forecast series (one step larger than any other within three weeks, still there four weeks later) found two more that matter:

- **BE thermal generation, 31 December 2025.** Within one hour "Other" fell from about 1,100 to 300 MW, biomass rose from 80 to 250 MW and oil from 0 to 75 MW. Elia's own data (opendata.elia.be, ods201, daily means 2020–2026) show why. Until 30 December ENTSO-E held an old classification, with 40–550 MW of gas, 150–180 MW of biomass and 50–85 MW of oil-fired plants under "Other" (monthly means since June 2024). From 31 December 2025 all four series equal Elia's. Their sum agreed before the change too (mean gap 40 of 2,210 MW from June 2024 to December 2025, r = 0.995), so the pipeline adds the four into one series (`MERGE_COLUMNS`). On 2025 this costs nothing: the MAE changes by −0.3 to +0.2% for LightGBM and by −0.7 to −0.1% for ridge. In the run of 2026-12-06, oil generation, which was above 1 MW on 2–14% of the training days and on 99% of the days of 2026, takes 5.6% of the BE price attribution in the MLP and 7.7% in DLinear, but 0.1% in LightGBM and 0.9% in iTransformer.
  - In April, May, July and August 2023 the sum on ENTSO-E was 230–580 MW below Elia's, whose values fit the load and the imports better. Since 2026-12-25 the BE generation is read from Elia (§3.3), which also removes the errors in wind and pumped storage.
- **NL "Other – Actual Consumption", 1 April 2023.** It fell from 1,106 to 570 MW at local midnight, together with the change in the load and in "Other" generation described in §9.8. A model can use it to tell the years before and after apart. It takes 6.8% of the NL price attribution in the MLP (rank 2), 3.7% in LightGBM (rank 4), 3.0% in DLinear and 0.5% in iTransformer. Its attribution in the MLP is almost the same negative offset in every test row (rank 2 by size, 26 by spread; `shap_spread.py`), so it should not be reported as a driver. It stays in: leaving it out raises the MAE of 2025 by 0.2 to 0.4% in LightGBM and by 0.6 to 0.8% in ridge, and since April 2023 its meaning is constant.

**What this does to the scores of 2026.** The saved models, scored again with only the affected series set to their training mean (MAE skill, current → without the artefact; MLP with 5 seeds):

| Group | Series | Ridge | MLP | LightGBM |
|---|---|---|---|---|
| BE long price | oil | −0.07 → +0.04 | −0.29 → −0.18 | 0.07 → 0.07 |
| CH long price | run-of-river | −0.37 → −0.16 | −0.26 → −0.07 | 0.02 → 0.02 |
| LV long price | solar | −0.02 → +0.04 | −0.30 → +0.07 | 0.09 → 0.08 |
| BE volume | as above | 0.10 → 0.12 | 0.07 → 0.10 | no change |
| CH volume | as above | 0.09 → 0.09 | 0.03 → 0.10 | no change |
| LV volume | as above | 0.07 → 0.09 | 0.04 → 0.09 | no change |

So part of the weak results of ridge and the MLP in BE, CH and LV (§11.1, §11.2) comes from the data. LightGBM does not react, because a tree cannot follow an input beyond its training range.

**Inputs of the final run against the run of 2026-12-06** (series, lags not counted):
- **Gone:** AT, CZ and PT aFRR prices, CH and PT RR prices, FI FCR Up price, PL mFRR Up price; CH run-of-river, FR waste, NL and RS biomass, RS other, LV solar, DE coal-derived gas, ES pumped storage, HU hard coal and geothermal, FR hard coal and offshore wind, PT offshore wind, the own consumption of the BE offshore wind farms; BE gas, biomass, oil and other become one series.
- **New:** GR six generation series and the generation forecast, HU aFRR prices, LV balancing-energy prices, RS wind forecasts (day-ahead and intraday).
- **Targets:** ES is without its volume.
- **Rows:** RS has 28% fewer training rows (later start), HU 11% fewer (before its solar generation was published) and FR 5% fewer in 2025; SK has 5% more training rows and 11% more in 2025, PT 15% more in 2025.

**RS training start.** With training from January 2021, RS would lose its wind generation, which is blank in 31% of that period. Starting on 22 March 2022 keeps it and adds the wind forecasts, at the cost of 15 of 48 training months. Tested on 2025 with LightGBM and ridge (fitted on the odd weeks, scored on the even weeks, and the reverse): the MAE changes by 0.0 to +0.3% for LightGBM and by −0.8 to −0.2% for ridge. The later start therefore costs nothing and keeps the wind inputs for the SHAP analysis; decided on 2026-12-25 (`TRAIN_START`).

## 10. Hourly-resolution features in 15-min countries (summary)

Counted on the processed data of the final run. A series is hourly in a month if at least 90% of its steps inside the hour repeat the previous value; months in which it hardly changes at all are not counted. The check also flags series that change rarely although they are published every quarter-hour, such as mFRR prices, biomass and oil.

The **actual** series below (generation, load, flows, balancing prices) are delayed to the end of their hour on the days on which only the full hour is published (§4 step 9). The known-in-advance series and weather are not.

The following hold for all 15-min countries:
- the 8 weather variables are hourly throughout;
- the day-ahead price and the net position are hourly until September 2025. The exceptions are the CH price (hourly throughout) and the HU net position (until December 2025).

Per country, besides these (a month is the last hourly one; "partly" means some of the months, without one date of change):

| Country | Hourly throughout | Hourly until | Partly |
|---|---|---|---|
| AT | flows CH, IT_NORD | DE_LU flow Jul 2021, CZ flow Jun 2024, generation forecast Oct 2025 | biomass (most months), flows HU and SI |
| BE | all generation, the generation forecast, all wind and solar forecasts | FR flow Mar 2023, NL flow Jun 2026 | GB flow |
| CH | all generation, the generation forecast, flows AT, FR and IT_NORD | DE_LU flow Jul 2021, aFRR prices May 2022 | – |
| CZ | – | mFRR Up price Jun 2026 | AT flow (most months), SK flow, coal-derived gas, oil |
| DE | – | CZ flow Jun 2024, generation forecast Dec 2024, FR flow Mar 2025, SE_4 flow Sep 2025 | PL flow |
| ES | – | generation forecasts Sep 2025 | PT flow (most months), FR flow, hard coal, oil |
| FI | – | aFRR prices May 2024, NO_4 flow Jun 2024, FCR and mFRR prices Feb 2025, SE_1 and SE_3 flows Sep 2025 | EE flow (most months), oil, other renewable |
| GR | all flows | the forecasts of generation, wind and solar Sep 2025, load and its forecast Oct 2025, all generation Apr 2026 | – |
| HR | mFRR Down price, flows BA and RS | wind and solar forecasts Mar 2024, biomass Feb 2026, other renewable Aug 2026 | mFRR Up price, waste and the consumption forecast (most months), aFRR prices (2024), pumped storage |
| HU | flows RS and UA, oil | AT flow Nov 2020, SK flow Dec 2025 | HR flow (most months), RO flow |
| NL | – | DE_LU flow Jul 2021, generation forecast Dec 2021, NO_2 flow Mar 2024, DK_1 flow Mar 2025, BE flow 29 Jun 2026 | GB flow (until Apr 2023) |
| PL | – | – | flows CZ, LT, SE_4, SK and UA |
| RO | flows BG, RS and UA | aFRR prices Jun 2024 | hard coal |
| SI | brown coal | HR flow Nov 2023, all other generation, the generation forecast, load and its forecast Apr 2026 | IT_NORD flow (most months) |
| SK | brown coal, load, the generation forecast, UA flow, mFRR Down price | aFRR prices Jan 2021, PL flow Mar 2024, CZ flow and load forecast Jun 2024, all other generation and the solar forecasts Apr 2026 | mFRR Up price and HU flow (most months) |

## 11. Current results

> Results of the final run of 2026-12-25 (§12). Those of the run of 2026-12-06, on the data before the corrections of §9.1 and §9.9, are in `archive/2026-12-25-before-final/`.

Models are trained on data before 2025, tuned on 2025 (dev) and scored on 1 January to 31 October 2026 (test). The full tables are in `results/{dev,test}/summary.txt` and the charts in `figures/performance/{dev,test}/`. This section covers the three models of the pipeline. The other models (XGBoost, LASSO, AR, ARIMAX, ten sequence networks and averages) are in `experiments/model_zoo/FINDINGS.md`; the best forecast is the average of LightGBM and iTransformer.

### 11.1 Which model to use

MAE skill = 1 − MAE / MAE of the naive forecast, with the MAE averaged over horizons, per country and target group. That is 20 countries: 44 groups on dev and 43 on test, with single-priced short prices left out (CH has a short price of its own on dev only). ES and NL have no volume (§9.4).

| | ridge | LightGBM | NN (one seed) | NN ensemble (100 seeds) |
|---|---|---|---|---|
| Median MAE skill, dev 2025 | 0.139 | **0.163** | 0.113 | 0.131 |
| Median MAE skill, test 2026 | 0.082 | **0.089** | 0.052 | 0.077 |
| Groups better than naive, dev | 93% | **100%** | 91% | 95% |
| Groups better than naive, test | 74% | **93%** | 60% | 79% |
| Lowest MAE of all models, test (of 43) | 4 | **30** | – | 6 |

- **LightGBM is the best of these models** on dev and on test, for prices and volumes.
  - Naive is best in 3 test groups: both GR groups and the PT short price.
  - Ridge is best in 4: FR and SK volume, HR and RS long price.
  - The NN ensemble is best in 6: EE and LV (price and volume), CH long price, PT volume.
- **The corrected inputs help ridge and the network, not LightGBM.** Median test skill, run of 2026-12-06 → final run: ridge 0.070 → 0.082, one network 0.021 → 0.052, the ensemble 0.053 → 0.077, LightGBM 0.091 → 0.089. The largest changes are where §9.9 found faulty inputs: the CH long price (ridge −0.37 → −0.07, ensemble −0.39 → +0.05), the LV long price (ensemble −0.21 → +0.09) and the BE long price (ridge −0.07 → +0.04).
- **The network is the weakest learned model.** One network beats naive in only 60% of the test groups. Averaging 100 seeds brings it close to ridge.
- **Every model gains on naive as the horizon grows.** Median price skill in the 15-min countries at t+15 min: LightGBM −0.01, ridge −0.08, the ensemble −0.15, one network −0.22. At t+75 min: 0.21, 0.17, 0.15 and 0.12. The network does not reproduce the persistence that dominates the first horizon. Modelling the change from the value at t, instead of the level, would likely help all models.

### 11.2 Per country (test 2026; the CH short price on dev)

MAE in EUR/MWh (prices) and MWh (volumes), averaged over horizons; the lowest MAE is in bold.

| Country | Target | MAE naive | MAE ridge | MAE LightGBM | MAE NN ens. | R² naive | R² LightGBM | R² NN ens. | lowest MAE |
|---|---|---|---|---|---|---|---|---|---|
| AT | long price | 58.9 | 51.0 | **48.4** | 52.3 | -0.01 | 0.28 | 0.27 | LightGBM |
| AT | volume | 30.2 | 25.1 | **25.1** | 25.2 | -0.11 | 0.26 | 0.26 | LightGBM |
| BE | long price | 41.9 | 40.2 | **38.8** | 50.3 | -0.02 | 0.14 | 0.20 | LightGBM |
| BE | volume | 30.3 | 26.8 | **26.6** | 27.2 | 0.10 | 0.32 | 0.30 | LightGBM |
| CH | long price | 91.7 | 98.1 | 90.2 | **87.2** | -0.07 | 0.23 | 0.29 | NN ens. |
| CH | short price (dev) | 61.4 | 51.2 | **48.8** | 50.4 | -0.15 | 0.27 | 0.29 | LightGBM |
| CH | volume | 25.6 | 23.2 | **22.1** | 22.5 | -0.11 | 0.16 | 0.12 | LightGBM |
| CZ | long price | 53.9 | 60.5 | **52.3** | 59.8 | -0.56 | 0.14 | 0.10 | LightGBM |
| CZ | volume | 13.6 | 13.0 | **12.5** | 13.6 | 0.13 | 0.28 | 0.17 | LightGBM |
| DE | long price | 52.9 | 45.9 | **44.6** | 51.1 | -0.06 | 0.31 | 0.28 | LightGBM |
| DE | volume | 100.2 | 79.4 | **79.2** | 79.9 | -0.40 | 0.14 | 0.13 | LightGBM |
| EE | long price | 50.5 | 46.3 | 45.9 | **45.5** | 0.39 | 0.53 | 0.55 | NN ens. |
| EE | volume | 44.1 | 41.3 | 41.3 | **40.7** | 0.36 | 0.45 | 0.47 | NN ens. |
| ES | long price | 30.4 | 26.4 | **25.8** | 26.8 | 0.37 | 0.62 | 0.62 | LightGBM |
| ES | short price | 28.3 | 24.7 | **23.5** | 25.5 | 0.32 | 0.60 | 0.58 | LightGBM |
| FI | long price | 30.4 | 31.9 | **27.9** | 29.6 | 0.27 | 0.51 | 0.49 | LightGBM |
| FI | volume | 32.9 | 32.1 | **31.7** | 35.8 | 0.58 | 0.62 | 0.54 | LightGBM |
| FR | long price | 55.6 | 45.5 | **44.4** | 45.7 | 0.20 | 0.49 | 0.49 | LightGBM |
| FR | short price | 59.5 | 48.6 | **47.7** | 49.3 | 0.20 | 0.49 | 0.48 | LightGBM |
| FR | volume | 507.4 | **455.2** | 465.3 | 466.7 | 0.18 | 0.34 | 0.34 | ridge |
| GR | long price | **65.4** | 74.4 | 73.4 | 74.3 | 0.10 | 0.37 | 0.37 | naive |
| GR | volume | **47.8** | 55.0 | 55.3 | 60.1 | 0.56 | 0.45 | 0.37 | naive |
| HR | long price | 110.7 | **103.9** | 104.4 | 106.8 | 0.04 | 0.31 | 0.31 | ridge |
| HR | volume | 12.0 | 11.7 | **11.3** | 13.0 | 0.30 | 0.40 | 0.22 | LightGBM |
| HU | long price | 126.7 | 133.2 | **118.6** | 124.4 | -0.29 | 0.19 | 0.18 | LightGBM |
| HU | volume | 17.8 | 16.7 | **16.1** | 17.3 | 0.25 | 0.41 | 0.36 | LightGBM |
| LV | long price | 56.1 | 53.4 | 51.4 | **51.0** | 0.29 | 0.50 | 0.51 | NN ens. |
| LV | volume | 30.7 | 28.0 | 27.9 | **27.9** | 0.26 | 0.40 | 0.41 | NN ens. |
| NL | long price | 54.5 | 50.1 | **44.9** | 48.2 | -0.25 | 0.19 | 0.19 | LightGBM |
| NL | short price | 54.8 | 49.2 | **45.3** | 51.1 | -0.25 | 0.17 | 0.17 | LightGBM |
| PL | long price | 45.2 | 42.4 | **41.8** | 44.8 | 0.36 | 0.21 | 0.43 | LightGBM |
| PL | volume | 78.7 | 83.3 | **78.5** | 101.1 | 0.59 | 0.61 | 0.29 | LightGBM |
| PT | long price | 25.9 | 27.7 | **23.6** | 24.2 | 0.67 | 0.76 | 0.77 | LightGBM |
| PT | short price | **31.1** | 40.4 | 32.4 | 34.1 | 0.47 | 0.62 | 0.60 | naive |
| PT | volume | 169.4 | 145.5 | 152.8 | **144.1** | 0.63 | 0.70 | 0.73 | NN ens. |
| RO | long price | 150.1 | 134.9 | **120.7** | 134.8 | -0.17 | 0.25 | 0.24 | LightGBM |
| RO | short price | 147.2 | 130.3 | **115.5** | 127.1 | -0.22 | 0.24 | 0.24 | LightGBM |
| RO | volume | 21.4 | 23.1 | **20.3** | 23.8 | 0.54 | 0.59 | 0.46 | LightGBM |
| RS | long price | 64.5 | **52.7** | 53.0 | 53.4 | 0.11 | 0.48 | 0.47 | ridge |
| RS | volume | 90.4 | 77.1 | **76.9** | 77.0 | -0.08 | 0.26 | 0.26 | LightGBM |
| SI | long price | 85.0 | 77.6 | **75.0** | 77.9 | -0.10 | 0.21 | 0.27 | LightGBM |
| SI | volume | 7.5 | 7.6 | **7.1** | 7.2 | 0.64 | 0.67 | 0.68 | LightGBM |
| SK | long price | 45.5 | 41.9 | **41.6** | 44.1 | 0.30 | 0.51 | 0.50 | LightGBM |
| SK | volume | 7.3 | **6.7** | 6.7 | 6.7 | 0.35 | 0.46 | 0.46 | ridge |

### 11.3 Where naive is hard to beat in 2026

- **GR.** Naive wins both targets. GR trains on 2024 and one week of December 2022 (35k rows). The system also changed sides: long in 71% of the quarter-hours of 2024 (mean +48 MWh), in 52% of 2025 (+3) and in 34% of 2026 (−43). The values equal ADMIE's, so the change is real.
- **PT short price.** The short price equals the long price in 28% of the 2026 rows, against 0–8% in earlier years.
- **CZ long price.** LightGBM gains 3%: it is behind naive at t+15 min, level at t+30 min and ahead from t+45 min, with a far better R² overall (0.14 against −0.56). CZ trains on six months only (July–December 2024), and its price became calmer each year: the median change between quarter-hours was 23 €/MWh in 2024, 12 in 2025 and 7 in 2026. This favours persistence at short horizons.
- **CH long price.** CH moved to single pricing on 1 January 2026, so the 2026 "long" price is the single price. LightGBM gains 2% and the NN ensemble 5%.
- **PL volume.** LightGBM is level with naive (78.5 against 78.7). PL has 19k training rows and joined PICASSO in July 2025.

### 11.4 SHAP

SHAP explains the network (§7), which is not the best model. The model zoo explains LightGBM, iTransformer and DLinear on the same rows (`experiments/model_zoo/FINDINGS.md`); use those for conclusions about drivers.

The table gives each category's share of total mean |SHAP|, summed over all targets, in % (1,000 test rows; network seeds 0–4). Additivity holds to a relative error of at most 1.7e-6.

| Country | target history | generation | ID wind/solar fc. | DA wind/solar fc. | weather | day-ahead price | calendar | import | balancing prices | load + load fc. | seed agreement |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AT | 21 | 16 | 8 | 8 | 17 | 8 | 6 | 6 | 0 | 5 | 0.90 |
| BE | 15 | 17 | 16 | 11 | 11 | 7 | 5 | 6 | 0 | 5 | 0.90 |
| CH | 36 | 8 | 0 | 0 | 23 | 7 | 14 | 4 | 4 | 2 | 0.91 |
| CZ | 15 | 32 | 4 | 3 | 17 | 3 | 4 | 5 | 1 | 8 | 0.85 |
| DE | 12 | 24 | 12 | 5 | 16 | 3 | 5 | 11 | 4 | 5 | 0.85 |
| EE | 30 | 15 | 0 | 2 | 25 | 6 | 8 | 4 | 4 | 6 | 0.89 |
| ES | 34 | 15 | 11 | 5 | 8 | 13 | 2 | 2 | 0 | 6 | 0.91 |
| FI | 20 | 18 | 9 | 7 | 11 | 4 | 3 | 4 | 10 | 7 | 0.89 |
| FR | 19 | 15 | 0 | 5 | 15 | 11 | 5 | 3 | 7 | 9 | 0.87 |
| GR | 24 | 10 | 15 | 11 | 16 | 6 | 4 | 3 | 4 | 6 | 0.91 |
| HR | 20 | 17 | 6 | 6 | 10 | 15 | 2 | 4 | 6 | 8 | 0.92 |
| HU | 15 | 23 | 16 | 6 | 10 | 3 | 5 | 5 | 3 | 6 | 0.95 |
| LV | 30 | 8 | 4 | 4 | 22 | 5 | 9 | 3 | 3 | 9 | 0.89 |
| NL | 12 | 28 | 5 | 4 | 18 | 12 | 6 | 5 | 0 | 5 | 0.87 |
| PL | 17 | 20 | 7 | 6 | 10 | 7 | 4 | 5 | 11 | 3 | 0.91 |
| PT | 25 | 14 | 5 | 5 | 15 | 20 | 4 | 3 | 0 | 3 | 0.87 |
| RO | 15 | 20 | 7 | 9 | 13 | 2 | 6 | 5 | 4 | 10 | 0.90 |
| RS | 17 | 11 | 1 | 4 | 18 | 15 | 5 | 11 | 9 | 5 | 0.82 |
| SI | 31 | 24 | 0 | 0 | 16 | 11 | 7 | 3 | 0 | 3 | 0.90 |
| SK | 26 | 14 | 1 | 1 | 16 | 6 | 9 | 3 | 8 | 10 | 0.90 |

The remaining share is the generation forecast (1–9%) and the net position (0–6%). "Seed agreement" is the mean Spearman correlation of the feature rankings between the 5 seeds.

- **Target history** (price and volume at t and before) takes 12–36%, most in CH, ES, SI, EE and LV. The current imbalance volume is the top driver of the volume in every country but HU, where the intraday solar forecast is slightly ahead.
- **Top price driver** (the two copies of a single price counted together, §9.2): the price's own history in CH, EE, ES, FI, GR, LV, PL, SI and SK; the day-ahead price in AT, FR, HR, NL, PT and RS; a solar series in BE, DE, HU and RO; the imbalance volume in CZ.
- **Generation and the wind/solar forecasts** together take 39–45% in BE, CZ, DE and HU (actual generation covers every production type).
- **The artefacts of §9.9 are gone.** CH run-of-river, RS biomass and LV solar are no longer inputs; generation falls from 27% to 8% in CH, from 24% to 11% in RS and from 22% to 8% in LV. In NL, "Other – Actual Consumption" still takes 6–7% of the price attribution, as a marker of the years before April 2023 (§9.9).
- **Balancing-energy prices** matter in PL, FI, RS and SK (8–11%); they are dropped or missing in AT, BE, ES, NL, PT and SI.
- **Weather** takes 8–25%, most in EE, CH and LV, which have few or no wind and solar forecasts. It is ERA5 reanalysis used as a perfect forecast (§8), so its share is an upper bound.
- **Seed agreement** is 0.82–0.95, lowest in RS, CZ and DE.

### 11.5 Retraining and tuning (test 2026)

`experiments/retraining/` fits LightGBM and iTransformer again on all data known on 1 January 2026 ("once"), and again on 1 April, 1 July and 1 October ("quarterly"). Settings, inputs and the number of trees or epochs are those of the main run. The table gives the median MAE skill over the 43 groups and, in brackets, the median change of the MAE against the main run.

| | main run | refitted once | refitted quarterly |
|---|---|---|---|
| LightGBM | 0.089 | 0.117 (−2.0%) | 0.128 (−3.0%) |
| iTransformer | 0.114 | 0.132 (−1.3%) | 0.138 (−2.4%) |
| Average of the two | 0.117 | 0.143 (−1.6%) | 0.147 (−2.2%) |

- **The refitted average beats naive in all 43 groups**, also in GR, where the main run loses. Against the main run it is significantly better in 40 groups after one refit (worse for the CH price, +1.9%) and in 42 with quarterly refits (no gain for the HU price).
- **Short training periods gain most:** −5.9% with quarterly refits in CZ, GR, HR and PL, against −2.0% elsewhere.
- **The main run ages slowly.** In October 2026 the median skill of the average is 0.112, that of the refit of January 0.129 and that of the refit of October 0.155.

`experiments/tuning/` lets every country choose, by its error on 2025, between the settings of the main run and random alternatives (16 settings for LightGBM per series, 8 for iTransformer per country).

- The main settings are kept for 2 of the 43 LightGBM series and in 2 of the 20 countries for iTransformer (ES, SK).
- The gain on test is small: LightGBM 0.089 → 0.099 (MAE −0.4%), iTransformer 0.114 → 0.119 (−0.4%), their average 0.117 → 0.119 (−0.3%). The tuned average is significantly better than the main one in 26 groups and worse in 8.

## 12. The final run (25 December 2026) and how to repeat it

The previous results, models, figures and processed data are in `archive/2026-12-25-before-final/`, with the code that made them.

**Decisions.** The test period ends on 31 October 2026 (`data.test_end`), because operators replace preliminary values for weeks. RS training starts on 22 March 2022 (`TRAIN_START`, §9.9).

**1. Raw data** (§2, §3.1, §3.3)
- ENTSO-E: download again every category of 1 January to 31 October 2026, compare with the stored files and take over the changes. Scripts of this refresh: `data/interim/refresh_20261225_scripts/`.
- Operators: APG, German TSOs, OKTE, Baltic dashboard, EMS, Elia, Swissgrid and Transelectrica by script, Borzen by hand.
- After every refresh compare the processed prices with the operators (`experiments/data_check/processed_vs_operators.py`). On 25 December this found 357 quarter-hours in RO that the refresh itself had spoiled (§3.3).

**2. Checks before training**
- `scripts/preprocess_all.py`, then compare the dropped columns with §9.9.
- `experiments/data_check/`: `check_structure.py`, `rebuild_features.py`, `rebuild_targets.py`, `check_target_timing.py`, `check_plausibility.py`, `nl_forecast_clock.py`, `targets_vs_operators.py`, `processed_vs_operators.py`; and `pytest`.

**3. Models and explanations** (move `results/`, `figures/`, `models/` and the results in `experiments/` to `archive/` first)
1. `./run_pipeline.sh`: ridge, LightGBM and MLP, SHAP of the MLP, plots.
2. `experiments/model_zoo/`: `model_zoo.py` (XGBoost, AR, ARIMAX and ten sequence networks), `lasso.py`, `combos.py`, `summarise.py`, `horizon_report.py`.
3. `experiments/significance/`: `significance.py` (`WORKERS=n` sets the number of processes, about 1 GB each; default 5), `extreme_days.py`.
4. `experiments/availability/`: `availability.py CC delay` per country, `evaluate.py`. The `avail` variant is no longer needed, because the pipeline applies that rule.
5. `experiments/retraining/`: `retrain.py lightgbm`, `retrain.py itransformer`, `evaluate.py`.
6. `experiments/tuning/`: `tune.py lightgbm`, `tune.py itransformer`, `evaluate.py`.
7. `experiments/ablation/`: `ablation.py`, `evaluate.py` (LightGBM with few inputs).
8. `experiments/model_zoo/`: `shap_zoo.py`, `shap_shares.py`, `shap_spread.py`, then, once 4 and 5 are done, `shap_types.py` and `shap_regression.py`.
9. `experiments/value/`: `value.py`, a rough estimate of what the forecasts are worth to a battery. It is for the authors and not in the paper.

The four long queues (main models, Mamba-2, iTransformer and DLinear, the rest) run side by side on one 12 GB GPU. XGBoost can run out of GPU memory then; a country without a metrics file is simply run again.

`retrain.py` and `tune.py` skip a country whose forecast file exists, so several processes can share the work when each gets its own list of countries (`tune.py itransformer GR,HR 2`). Up to four fit on the GPU. Two processes must not work on the same country.

**How long it took:** about 13 hours, from the first download at 14:31 on 25 December to the last tuned model at 03:17 on 26 December, with 20 cores, 31 GB of memory and one RTX 5070 (12 GB). Data and checks took under an hour and the benchmark about seven (the three main models finished after two). The longest steps after that, summed over the countries, were the refits of iTransformer (16 h), its tuning (10 h) and its SHAP values (5 h).

**4. Event study.** Its sample ends with the test period (`data.test_end`). Run `load_data.py`, `analysis.py`, `price_definition.py`, `forecast_skill.py` and `paper_numbers.py`. On 26 December 2026 the tests were run again, because the dates on which the price rules of ES and FI changed (§9.4) were missing in them. The estimates for the 180-day window are the same, and the calibrated p-values changed by at most 0.03.

**5. Paper.** `make` in `paper/` rebuilds tables, figures and PDF. `paper/scripts/forecast_numbers.py`, `paper/scripts/shap_numbers.py` and `experiments/picasso/paper_numbers.py` print the numbers used in the text.

**6. Data package.** `scripts/build_data_package.py table` updates `data/reference/data_series.csv`, and `scripts/build_data_package.py` writes `zenodo/`. On 26 December 2026 the package was checked in an empty folder: with our stored files in place of the series to be downloaded, `preprocess_all.py` gives the inputs and targets of the final run for all 20 countries, and the results in it give the tables and figures of the paper. For CZ the missing series were really downloaded with `download_data.py`, with the same result; the operators' data of BE, CH and DE were too, and equal the stored files.
