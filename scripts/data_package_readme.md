# Imbalance prices and volumes of 20 European countries: data, forecasts and SHAP values

Data behind the paper *What drives short-term imbalance prices and volumes across Europe? An explainable forecasting study of 20 balancing markets* (TODO: reference). The code is at TODO: repository address.

The countries are AT, BE, CH, CZ, DE, EE, ES, FI, FR, GR, HR, HU, LV, NL, PL, PT, RO, RS, SI and SK. The data run from 2019 (later where a market was reformed) to 31 October 2026.

| File | Content |
|---|---|
| `raw_data.zip` | the inputs of the study as downloaded: ENTSO-E, the Baltic operators, ERA5 weather, exchange rates |
| `corrected_series.zip` | the ENTSO-E and Baltic series after our corrections, ready to use |
| `forecasts.zip` | forecasts of 17 models for 2025 (validation) and January to October 2026 (test) |
| `shap_values.zip` | SHAP values of five models for 1,000 test samples per country |
| `results.zip` | the scores, significance tests and statistics from which the tables and figures of the paper are made |
| `data_series.csv` | every series of the study: publisher, request parameters, years, dates of access, and whether it is in this package |

## What is missing, and how to get it

Not every publisher allows its data to be passed on. `data_series.csv` marks the missing series with `in_package = no`:

- from ENTSO-E: day-ahead prices, net positions, actual load, generation, generation forecasts, wind and solar forecasts, and the cross-border flows of BE, FR and GR;
- from the operators: the settlement data of AT, DE, RO, RS, SI, SK and CH, the Swiss load and the Belgian generation.

The code downloads them from the publishers, with the parameters in `data_series.csv`:

1. Get the code and install it (see its README).
2. Unpack `raw_data.zip` in the folder of the code.
3. Write a free API key of the ENTSO-E Transparency Platform into the file `.env`: `ENTSOE_API_KEY=...`
4. Run `PYTHONPATH=src python scripts/download_data.py`. It downloads every missing series, and nothing that is already there. This can take hours when the ENTSO-E platform is slow; an interrupted run can simply be started again. `--list` shows the series and their parameters without downloading, `--countries AT,DE` limits both to some countries.
5. Run `PYTHONPATH=src python scripts/preprocess_all.py` to build the features and targets of the models.

The Slovenian imbalance volume is the only series that has to be saved by hand, month by month from the website of Borzen. `scripts/borzen_import.py` describes how. Without it, process the other 19 countries: `scripts/preprocess_all.py AT,BE,...`

**A later download can differ from our data.** ENTSO-E and the operators revise values after they have published them, sometimes more than a year later. The columns `accessed_until_2025` and `accessed_2026` of `data_series.csv` give the dates on which we accessed the values of 2019 to 2025 and those of 2026. Results that are computed from a later download can therefore differ from those of the paper. The files in this package hold the values that we used.

## Conventions

- All time stamps are in UTC and mark the start of a period.
- Prices are in EUR/MWh, volumes in MWh per settlement period, flows and load in MW. The raw files have the units and currencies of the publisher.
- The **long price** is paid to a balance responsible party with a surplus, the **short price** is paid by one with a deficit. They are equal in countries with a single price.
- A **positive volume** means that the system had a surplus (long), a negative one that it had a deficit (short).
- The series keep the **resolution** of the source. Prices and volumes are quarter-hourly, but hourly until January 2021 in RO, May 2022 in ES, May 2023 in FI, December 2024 in EE and LV and March 2025 in PT, and half-hourly until December 2024 in FR.
- In three countries the **price was still set per hour** when the data were already quarter-hourly, so the four quarter-hours of an hour have the same price: in ES until 30 November 2024, in FI until 18 March 2025 and in EE until 31 March 2025. The EE volume of January to March 2025 is the hourly volume divided by four.

## Files in detail

**`raw_data.zip`** has the folders of the code, `data/raw/entsoe/{series}/country={country}/year={year}/`. `data.parquet` is the download, `fill.parquet` holds periods that were missing in it and were downloaded later. For DE, the imbalance volume is the sum over the four control areas, and the balancing energy prices are the mean over those that publish them. CZ publishes two series of upward mFRR prices; the file has the first one, because the second is almost always zero.

**`corrected_series.zip`** has one file per series and country, `corrected_series/{series}/{country}.parquet`:

| Series | Columns | Not included |
|---|---|---|
| `imbalance_prices` | `long`, `short` | AT, CH, DE, RO, RS, SK (operators' data) |
| `imbalance_volumes` | `volume` | AT, DE, RS, SI, SK (operators' data); ES, NL (what is published is not the system imbalance) |
| `activated_balancing_energy_prices` | one per product and direction, e.g. `aFRR_Up`; EE and LV: `reference_Up`, `reference_Down` | |
| `load_forecast` | `load_forecast`, made on the day before | |
| `import` | `from_{area}`, one per border | BE, FR, GR |

What we changed in these series:

- prices in CZK, HRK, HUF, PLN and RON were converted to euro with the reference rates of the European Central Bank;
- the prices and volumes of EE and LV come from the Baltic Transparency Dashboard;
- where several balancing energy prices are published for the same product, direction and period (mainly mFRR in SK and RR in FR), the file has their mean;
- the sign of the HU volume was reversed, so that a positive volume is a surplus as in the other countries, and the FI volume was converted from MW to MWh;
- the long and the short price of HU were exchanged until April 2021, where they are published the wrong way round;
- values that are not what the series claims to hold were removed: the HU volumes of January to March 2019, the zeros of CZ on 4 July 2025, the NL prices before 17 February 2020 and from 21 May to 11 July 2020, the CH load forecasts from September 2021 to 2 January 2023 (mostly a copy of the measured load), the NL prices for FCR, and balancing energy prices beyond ±15,000 EUR/MWh;
- each country starts where its training data in the paper start, for example CZ in July 2024 and PL on 14 June 2024, after reforms of these markets. The end is 31 October 2026.

The appendix of the paper and `PIPELINE.md` in the code give the evidence for each change.

**`forecasts.zip`** has one file per country. `timestamp` is the start of the last period whose values are known to the forecast, `split` is `dev` (2025) or `test` (2026). The other columns are named `{target}|{model}`: `imbalance_volume_t+30min|lightgbm` is the LightGBM forecast of the volume in the period that starts 30 minutes after `timestamp`.

- `actual` is the observed value and `naive` the last known one. Both are left out where they are operators' data (see the table above).
- Models: `ar`, `arimax`, `ridge`, `lasso`, `lightgbm`, `xgboost`, `nn_ensemble` (average of 100 feed-forward networks), and with `_x5` the averages of five networks each: `dlinear`, `gru`, `itransformer`, `mamba2`, `nhits`, `patchtst`, `tcn`, `tft`, `tide`, `tsmixer`.
- The best model of the paper is the average of the columns `lightgbm` and `itransformer_x5`.

**`shap_values.zip`** has one file per model and country. Each row is one explained forecast (`timestamp`, `target`), each other column the contribution of one input, summed over all its lags and leads. The unit is the standard deviation of the target in the training data. `mean_abs_{country}.csv` has the mean absolute values. `avg_lgb_itr` is the average of LightGBM and iTransformer, `nn` the feed-forward network.

## Licence and sources

This package is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite the paper, and name the sources of the data that you use:

- **ENTSO-E Transparency Platform** (transparency.entsoe.eu): imbalance prices and volumes, prices of activated balancing energy, day-ahead load forecasts and cross-border physical flows, from its list of data available for free re-use (CC BY 4.0). We changed them as described above. ENTSO-E has not reviewed or endorsed this work.
- **Baltic Transparency Dashboard** of Elering, AST and Litgrid (baltic.transparency-dashboard.eu, CC BY 4.0): imbalance prices and volumes and balancing energy prices of EE and LV. We changed them as described above.
- **Copernicus Climate Change Service**: ERA5 hourly data on single levels from 1940 to present (Hersbach et al., doi:10.24381/cds.adbb2d47, CC BY 4.0). We averaged them over the countries, so the package contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use of the Copernicus information or data in this package.
- **European Central Bank**: euro foreign exchange reference rates.
