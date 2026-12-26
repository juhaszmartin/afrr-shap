"""Writes the data package of the paper for Zenodo: everything that may be passed on.

    PYTHONPATH=src python scripts/build_data_package.py table    # only data/reference/data_series.csv, from the stored files
    PYTHONPATH=src python scripts/build_data_package.py          # the package, in zenodo/ (not in git)

- raw_data.zip: the raw files in the folders of the repository. scripts/download_data.py adds the series that are missing.
- corrected_series.zip: these series after the corrections of preprocess_all.load_entsoe_data, one file per series and country.
- forecasts.zip: the forecasts of all models for 2025 and January to October 2026.
- shap_values.zip: the SHAP values of the explained forecasts and their means per input.
- results.zip: scores and statistics from which the tables and figures of the paper are made.
- README.md (from scripts/data_package_readme.md) and data_series.csv.

What may be passed on is decided in afrr_shap.data_series.in_package. Values of the operators whose data may not be passed on
are also left out of the corrected series and of the actual values in the forecast files (operator_values below).
"""

import io
import shutil
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import polars as pl
import polars.selectors as cs
import preprocess_all as p
from entsoe.mappings import NEIGHBOURS, lookup_area
from fill_entsoe_gaps import AREA, DE_AREAS

from afrr_shap.config import TEST_END
from afrr_shap.data_series import (
    COLUMNS,
    COUNTRIES,
    DATA_SERIES_PATH,
    ENTSOE_SERIES,
    OTHER_SERIES,
    in_package,
    read_table,
    stored_files,
    year_of,
)
from afrr_shap.paths import FIGURES_DIR, PROCESSED_DIR, PROJECT_ROOT, RESULTS_DIR

OUT = PROJECT_ROOT / "zenodo"
README = PROJECT_ROOT / "scripts" / "data_package_readme.md"
ZOO = PROJECT_ROOT / "experiments" / "model_zoo" / "results"
END = TEST_END + timedelta(days=1)  # some time labels are moved by up to two hours
# On this day all series of January to October 2026 were compared with a new download, and changed values replaced
ENTSOE_2026_CHECKED = "2026-12-25"
# The file has no history of its own: the operators' documents were downloaded on this day
OFFICIAL_PRICES_ACCESSED = "2026-12-24"
# The weather files were rewritten when 2026 was completed; the values until 2025 are older
WEATHER_BEFORE = p.WEATHER_DIR.with_name("weather_bak-20261216")

FORECASTS = ["ridge", "lightgbm", "nn_ensemble"]  # in results/predictions
ZOO_FORECASTS = [  # in experiments/model_zoo; x5: average of five networks
    *("ar", "arimax", "lasso", "xgboost"),
    *("dlinear_x5", "gru_x5", "itransformer_x5", "mamba2_x5", "nhits_x5"),
    *("patchtst_x5", "tcn_x5", "tft_x5", "tide_x5", "tsmixer_x5"),
]
# Experiments whose results are in the paper
EXPERIMENTS = [
    "model_zoo",
    "ablation",
    "significance",
    "retraining",
    "tuning",
    "availability",
    "picasso",
]
EXPLAINED = {  # model: directory of its SHAP values
    "avg_lgb_itr": ZOO / "shap" / "avg_lgb_itr",
    "lightgbm": ZOO / "shap" / "lightgbm",
    "itransformer_x5": ZOO / "shap" / "itransformer_x5",
    "dlinear_x5": ZOO / "shap" / "dlinear_x5",
    "nn": FIGURES_DIR,
}


# --- The table of series


def first_year(country):
    """First calendar year whose raw files preprocess_all uses."""
    year = 2019 if country in p.HOURLY_COUNTRIES else p.CUTOFF_YEARS.get(country, 2019)
    start = p.TRAIN_START.get(country)
    return max(year, start.year) if start else year


def day(f):
    return date.fromtimestamp(f.stat().st_mtime).isoformat()


def eic(area):
    return lookup_area(area).code


def area_of(country, series):
    if country == "DE" and series in {
        "imbalance_volumes",
        "activated_balancing_energy_prices",
    }:
        return " ".join(eic(a) for a in DE_AREAS)
    return eic(AREA.get(country, {}).get(series, country))


def neighbours(country):
    area = lookup_area(AREA.get(country, {}).get("import", country))
    return " ".join(eic(n) for n in NEIGHBOURS[area.name])


def used_years(country, pattern):
    """Years with a file that preprocess_all uses, or all years for files that are not divided by year."""
    first = first_year(country)
    stored = {year_of(f) for f in PROJECT_ROOT.glob(pattern)}
    if None in stored:
        return list(range(first, TEST_END.year + 1))
    return sorted(y for y in stored if y >= first)


def access_dates(name, files):
    """Dates of access of the values until 2025 and of those of 2026."""
    if name in ENTSOE_SERIES:
        return {day(f) for f in files if year_of(f) < 2026}, {ENTSOE_2026_CHECKED}
    if name.startswith("official_prices/"):
        return {OFFICIAL_PRICES_ACCESSED}, {OFFICIAL_PRICES_ACCESSED}
    if name == "weather":
        before = [WEATHER_BEFORE / f.name for f in files]
        old = {day(b if b.exists() else f) for b, f in zip(before, files, strict=True)}
        return old, {day(f) for f in files}
    if name == "exchange_rates":
        return {day(f) for f in files}, {day(f) for f in files}
    return (
        {day(f) for f in files if year_of(f) < 2026},
        {day(f) for f in files if year_of(f) == 2026},
    )


def table():
    rows = []
    for cc in COUNTRIES:
        for name, s in ENTSOE_SERIES.items():
            if name == "imbalance_volumes" and cc in p.UNUSABLE_VOLUME:
                continue
            rows.append(
                {
                    "country": cc,
                    "series": name,
                    "publisher": "ENTSO-E Transparency Platform",
                    "content": s.item,
                    "document_type": s.document_type,
                    "process_type": s.process_type,
                    "other_parameters": s.other_parameters,
                    "area": area_of(cc, name),
                    "other_areas": neighbours(cc) if name == "import" else "",
                    "script": "fill_entsoe_gaps.py",
                    "files": f"data/raw/entsoe/{name}/country={cc}/year=*/*.parquet",
                }
            )
        for name, s in OTHER_SERIES.items():
            if cc in s.countries:
                rows.append(
                    {
                        "country": cc,
                        "series": name,
                        "publisher": s.publisher,
                        "content": s.content,
                        "script": s.script,
                        "files": s.files.format(name=p.CC_TO_NAME[cc]),
                    }
                )
    listed = []
    for row in rows:
        row["years"] = " ".join(map(str, used_years(row["country"], row["files"])))
        if row["series"].startswith("official_prices/"):
            row["years"] = "2023 2024 2025 2026"
        if not row["years"]:  # not published (EE intraday forecasts)
            continue
        old, new = access_dates(row["series"], stored_files(row))
        row["accessed_until_2025"] = " ".join(sorted(old))
        row["accessed_2026"] = " ".join(sorted(new))
        row["in_package"] = "yes" if in_package(row["country"], row["series"]) else "no"
        listed.append(row)
    d = pd.DataFrame(listed).reindex(columns=COLUMNS)
    d.to_csv(DATA_SERIES_PATH, index=False)
    print(
        f"{DATA_SERIES_PATH}: {len(d)} series, {(d.in_package == 'yes').sum()} in the package"
    )


# --- The package


def parquet_bytes(df):
    out = io.BytesIO()
    df.write_parquet(out, compression="zstd", compression_level=10)
    return out.getvalue()


def write_zip(name, files):
    """files: (path in the archive, content) pairs."""
    path = OUT / name
    count = size = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for arcname, content in files:
            packed = arcname.endswith(".parquet")  # compressed already
            z.writestr(
                arcname, content, zipfile.ZIP_STORED if packed else zipfile.ZIP_DEFLATED
            )
            count, size = count + 1, size + len(content)
    print(
        f"{name}: {count} files, {path.stat().st_size / 1e6:.0f} MB ({size / 1e6:.0f} MB unpacked)",
        flush=True,
    )


def operator_values(country):
    """Corrected series that hold values of an operator whose data may not be passed on."""
    series = set()
    for source in (p.EMS_SOURCES, p.OKTE_SOURCES, p.SWISSGRID_SOURCES, p.ELIA_SOURCES):
        series |= set(source.get(country, ()))
    if country in p.SETTLEMENT_SOURCES:
        series |= set(p.SETTLEMENT_SOURCES[country][1])
    if country in p.OFFICIAL_PRICE_COUNTRIES:
        series.add("imbalance_prices")
    return series


def before_end(f):
    """Content of a raw file up to END; files that end before are passed on unchanged."""
    if f.suffix == ".csv":
        lines = f.read_text().splitlines(keepends=True)
        end = f"{END:%Y-%m-%d %H:%M:%S}"
        return "".join(l for l in lines if not l[:1].isdigit() or l[:19] < end).encode()
    if year_of(f) < END.year:
        return f.read_bytes()
    df = pl.read_parquet(f)
    name = next(c for c in df.columns if "timestamp" in c)
    return parquet_bytes(df.filter(pl.col(name).dt.convert_time_zone("UTC") < END))


def raw_files():
    files = {
        str(f.relative_to(PROJECT_ROOT)): f
        for row in read_table()
        if row["in_package"] == "yes"
        for f in stored_files(row)
    }
    for arcname, f in sorted(files.items()):
        # The ECB file is part of the repository and stays as it is
        yield arcname, f.read_bytes() if "ecb_" in f.name else before_end(f)
    yield str(DATA_SERIES_PATH.relative_to(PROJECT_ROOT)), DATA_SERIES_PATH.read_bytes()


def corrected(country):
    """The corrected series of a country that may be passed on, as (path, parquet file) pairs."""
    df = p.load_entsoe_data(country, is_hourly=country in p.HOURLY_COUNTRIES)
    start = p.TRAIN_START.get(country, datetime(first_year(country), 1, 1, tzinfo=UTC))
    df = df.filter(pl.col("timestamp").is_between(start, TEST_END, closed="left"))
    out = []
    for series in ENTSOE_SERIES:
        if not in_package(country, series) or series in operator_values(country):
            continue
        names = {
            c: c.removeprefix(f"{series} - ")
            for c in df.columns
            if c.startswith(f"{series} - ") and c != "import - sum"
        }
        if series == "imbalance_prices":
            names = {"imbalance_price_long": "long", "imbalance_price_short": "short"}
        elif series == "imbalance_volumes":
            names = (
                {"imbalance_volume": "volume"}
                if "imbalance_volume" in df.columns
                else {}
            )
        elif series == "load_forecast":
            names = dict.fromkeys(names, "load_forecast")
        elif series == "import":
            names = {c: f"from_{n}" for c, n in names.items()}
        if not names:
            continue
        d = df.select("timestamp", *names).rename(names)
        d = d.filter(pl.any_horizontal(cs.exclude("timestamp").is_not_null()))
        out.append((f"corrected_series/{series}/{country}.parquet", parquet_bytes(d)))
    return out


def forecasts(country):
    """Forecasts of all models. The actual values and the naive forecast, which is the last actual value, are only there if
    they may be passed on."""
    df = pl.read_parquet(RESULTS_DIR / "predictions" / f"{country}.parquet")
    targets = [
        c for c in df.columns if c not in ("timestamp", "split") and "|" not in c
    ]
    withheld = operator_values(country)
    columns = [pl.col("timestamp").cast(pl.Datetime("us", "UTC")), pl.col("split")]
    for t in targets:
        series = "imbalance_volumes" if "volume" in t else "imbalance_prices"
        if series not in withheld:
            columns += [pl.col(t).alias(f"{t}|actual"), pl.col(f"{t}|naive")]
        columns += [pl.col(f"{t}|{m}") for m in FORECASTS]
    out = df.select(columns)
    for model in ZOO_FORECASTS:
        other = pl.read_parquet(ZOO / "predictions" / f"{country}_{model}.parquet")
        same = other["timestamp"].cast(pl.Datetime("us")) == df[
            "timestamp"
        ].dt.replace_time_zone(None)
        if other.height != df.height or not same.all():
            raise ValueError(
                f"{country} {model}: other rows than in results/predictions"
            )
        out = out.hstack(other.select(cs.contains("|")))
    order = sorted(out.columns[2:], key=lambda c: targets.index(c.split("|")[0]))
    out = out.select("timestamp", "split", *order).with_columns(
        cs.float().cast(pl.Float32)
    )
    return [(f"forecasts/{country}.parquet", parquet_bytes(out))]


def shap_values(country):
    """SHAP values per explained row, with the timestamps instead of the row numbers and without the input values."""
    timestamps = pl.read_parquet(
        PROCESSED_DIR / f"X_{country}.parquet", columns=["timestamp"]
    )
    # The network explains the same rows (scripts/run_shap_all.py and experiments/model_zoo/shap_zoo.py)
    rows = np.load(EXPLAINED["lightgbm"] / f"rows_{country}.npy")
    out = []
    for model, folder in EXPLAINED.items():
        inputs = (folder / f"shap_feature_names_{country}.txt").read_text().split("\n")
        means = pd.read_csv(folder / f"shap_mean_abs_{country}.csv")
        frames = []
        for target in means.columns[2:]:
            name = target.replace("+", "")
            values = np.load(folder / f"shap_raw_{country}_{name}.npy")
            if not np.allclose(
                np.abs(values).mean(axis=0), means[target], rtol=1e-3, atol=1e-6
            ):
                raise ValueError(f"{country} {model} {target}: means of another run")
            frames.append(
                timestamps[rows]
                .with_columns(pl.lit(target).alias("target"))
                .hstack(pl.DataFrame(values.astype(np.float32), schema=inputs))
            )
        out.append(
            (f"shap_values/{model}/{country}.parquet", parquet_bytes(pl.concat(frames)))
        )
        out.append(
            (
                f"shap_values/{model}/mean_abs_{country}.csv",
                means.to_csv(index=False).encode(),
            )
        )
    return out


def result_files():
    patterns = [
        "results/dev/metrics_*.csv",
        "results/test/metrics_*.csv",
        *(f"experiments/{name}/results/**/*.csv" for name in EXPERIMENTS),
        "experiments/model_zoo/results/summary.md",
        "experiments/data_check/targets_vs_operators*.csv",
        "experiments/data_check/volume_*.csv",
    ]
    for pattern in patterns:
        for f in sorted(PROJECT_ROOT.glob(pattern)):
            yield str(f.relative_to(PROJECT_ROOT)), f.read_bytes()


def per_country(function):
    with ProcessPoolExecutor(5) as ex:
        for files in ex.map(function, COUNTRIES):
            yield from files


def package():
    OUT.mkdir(exist_ok=True)
    write_zip("raw_data.zip", raw_files())
    write_zip("corrected_series.zip", per_country(corrected))
    write_zip("forecasts.zip", per_country(forecasts))
    write_zip("shap_values.zip", per_country(shap_values))
    write_zip("results.zip", result_files())
    shutil.copy(DATA_SERIES_PATH, OUT / DATA_SERIES_PATH.name)
    shutil.copy(README, OUT / "README.md")
    print(f"written {OUT}")
    if "TODO" in README.read_text():
        print(f"Before the upload: fill in the places marked TODO in {README}")


if __name__ == "__main__":
    if sys.argv[1:] == ["table"]:
        table()
    elif sys.argv[1:]:
        sys.exit(__doc__)
    else:
        package()
