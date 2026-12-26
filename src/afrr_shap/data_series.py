"""The raw data series of the study: who publishes each one, how it is requested and whether it may be passed on.

data/reference/data_series.csv lists them per country, with the years that are used and the dates of access. It is written
by scripts/build_data_package.py from the stored files, scripts/download_data.py downloads what it lists, and
scripts/preprocess_all.py checks that every series is complete before it starts."""

import csv
from typing import NamedTuple

from afrr_shap.paths import PROJECT_ROOT, REFERENCE_DIR

DATA_SERIES_PATH = REFERENCE_DIR / "data_series.csv"
COLUMNS = [
    "country",
    "series",
    "publisher",
    "content",
    "document_type",
    "process_type",
    "other_parameters",
    "area",
    "other_areas",
    "years",
    "accessed_until_2025",  # values of 2019 to 2025
    "accessed_2026",  # values of January to October 2026
    "in_package",
    "script",
    "files",
]
COUNTRIES = "AT BE CH CZ DE EE ES FI FR GR HR HU LV NL PL PT RO RS SI SK".split()  # noqa: SIM905


class EntsoeSeries(NamedTuple):
    item: str  # name and number on the Transparency Platform
    document_type: str
    process_type: str
    other_parameters: str
    free: bool


# free: on ENTSO-E's "list of data available for free re-use" (last modified 18 October 2023), which puts the data under
# CC BY 4.0. The other series belong to the data providers, whose consent would be needed to pass them on.
ENTSOE_SERIES = {
    "imbalance_prices": EntsoeSeries("Imbalance Prices [17.1.G]", "A85", "", "", True),
    "imbalance_volumes": EntsoeSeries(
        "Total Imbalance Volumes [17.1.H]", "A86", "", "", True
    ),
    "activated_balancing_energy_prices": EntsoeSeries(
        "Prices of Activated Balancing Energy [17.1.F]", "A84", "A16", "", True
    ),
    "load_forecast": EntsoeSeries(
        "Day-ahead Total Load Forecast [6.1.B]", "A65", "A01", "", True
    ),
    "import": EntsoeSeries("Physical Flows [12.1.G]", "A11", "", "", True),
    "prices": EntsoeSeries(
        "Day-ahead Prices [12.1.D]",
        "A44",
        "",
        "contract_MarketAgreement.type=A01",
        False,
    ),
    "net_position": EntsoeSeries(
        "Net Positions of the day-ahead market [12.1.E]",
        "A25",
        "",
        "businessType=B09, contract_MarketAgreement.type=A01",
        False,
    ),
    "load": EntsoeSeries("Actual Total Load [6.1.A]", "A65", "A16", "", False),
    "generation": EntsoeSeries(
        "Actual Generation per Production Type [16.1.B&C]", "A75", "A16", "", False
    ),
    "generation_forecast": EntsoeSeries(
        "Day-ahead Aggregated Generation [14.1.C]", "A71", "A01", "", False
    ),
    "wind_and_solar_forecast": EntsoeSeries(
        "Day-ahead Generation Forecasts for Wind and Solar [14.1.D]",
        "A69",
        "A01",
        "",
        False,
    ),
    "intraday_wind_and_solar_forecast": EntsoeSeries(
        "Intraday Generation Forecasts for Wind and Solar [14.1.D]",
        "A69",
        "A40",
        "",
        False,
    ),
}

# The list excludes the flows delivered by the operators of IFA (FR-GB) and Nemo Link (BE-GB) and those of Turkey. The
# files also hold the sum over all borders, which would give the excluded flow away, so no flow of these countries is
# passed on.
FLOWS_NOT_FREE = {"BE": "GB", "FR": "GB", "GR": "TR"}


class OtherSeries(NamedTuple):
    """A series that does not come from ENTSO-E. free: its licence allows passing it on (CC BY 4.0; ECB: with credit)."""

    countries: tuple
    publisher: str
    content: str
    script: str
    free: bool
    files: str  # {name}: English country name in the file names of the weather data


BALTIC = "Elering, AST and Litgrid (Baltic Transparency Dashboard)"
OTHER_SERIES = {
    "baltic/imbalance_prices": OtherSeries(
        ("EE", "LV"),
        BALTIC,
        "imbalance price",
        "baltic_download.py",
        True,
        "data/raw/baltic/imbalance_prices/year=*/data.parquet",
    ),
    "baltic/imbalance_volumes_v2": OtherSeries(
        ("EE", "LV"),
        BALTIC,
        "imbalance volume",
        "baltic_download.py",
        True,
        "data/raw/baltic/imbalance_volumes_v2/year=*/data.parquet",
    ),
    "baltic/balancing_energy_prices": OtherSeries(
        ("EE", "LV"),
        BALTIC,
        "balancing energy price",
        "baltic_download.py",
        True,
        "data/raw/baltic/balancing_energy_prices/year=*/data.parquet",
    ),
    "apg": OtherSeries(
        ("AT",),
        "APG",
        "imbalance price, control area balance",
        "apg_download.py",
        False,
        "data/raw/apg/year=*/data.parquet",
    ),
    "netztransparenz": OtherSeries(
        ("DE",),
        "50Hertz, Amprion, TenneT and TransnetBW (netztransparenz.de)",
        "imbalance price reBAP, balance of the grid control cooperation",
        "netztransparenz_download.py",
        False,
        "data/raw/netztransparenz/year=*/data.parquet",
    ),
    "okte": OtherSeries(
        ("SK",),
        "OKTE",
        "imbalance settlement price, system imbalance",
        "okte_download.py",
        False,
        "data/raw/okte/year=*/data.parquet",
    ),
    "ems": OtherSeries(
        ("RS",),
        "EMS",
        "settlement price, activated balancing energy, imbalance netting",
        "ems_download.py",
        False,
        "data/raw/ems/year=*/data.parquet",
    ),
    "borzen": OtherSeries(
        ("SI",),
        "Borzen",
        "activated balancing energy",
        "borzen_import.py",
        False,
        "data/raw/borzen/year=*/data.parquet",
    ),
    "official_prices/CH": OtherSeries(
        ("CH",),
        "Swissgrid",
        "imbalance price, from January 2023",
        "official_prices_download.py",
        False,
        "data/raw/official_prices/CH.parquet",
    ),
    "official_prices/RO": OtherSeries(
        ("RO",),
        "Transelectrica",
        "imbalance price, from October 2023",
        "official_prices_download.py",
        False,
        "data/raw/official_prices/RO.parquet",
    ),
    "swissgrid": OtherSeries(
        ("CH",),
        "Swissgrid",
        "actual load",
        "swissgrid_download.py",
        False,
        "data/raw/swissgrid/year=*/data.parquet",
    ),
    "elia": OtherSeries(
        ("BE",),
        "Elia",
        "actual generation per fuel type",
        "elia_download.py",
        False,
        "data/raw/elia/year=*/data.parquet",
    ),
    "weather": OtherSeries(
        tuple(COUNTRIES),
        "Copernicus Climate Change Service",
        "ERA5 temperature at 2 m, solar radiation, wind speed at 10 m and 100 m: hourly mean and standard deviation "
        "over the country",
        "era5_download.py",
        True,
        "data/raw/weather/{name}_hourly_*.csv",
    ),
    "exchange_rates": OtherSeries(
        ("CZ", "HR", "HU", "PL", "RO"),
        "European Central Bank",
        "euro foreign exchange reference rate",
        "get_fx_rates.py",
        True,
        "data/reference/ecb_eur_rates.csv",
    ),
}


def in_package(country, series):
    """Whether the published data package has this series; what it leaves out is downloaded from the publisher."""
    if series in OTHER_SERIES:
        return OTHER_SERIES[series].free
    if series == "import" and country in FLOWS_NOT_FREE:
        return False
    return ENTSOE_SERIES[series].free


def read_table(countries=None):
    """Rows of data_series.csv as dictionaries, for all countries or the given ones."""
    with DATA_SERIES_PATH.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if countries is None or r["country"] in countries]


def year_of(f):
    """Year of a file in a year=YYYY folder, None for other files."""
    folder = f.parent.name
    return int(folder.removeprefix("year=")) if folder.startswith("year=") else None


def years(row):
    return [int(y) for y in row["years"].split()]


def stored_files(row):
    """Files of a series on disk, without those of years that are not used."""
    files = sorted(PROJECT_ROOT.glob(row["files"]))
    return [f for f in files if year_of(f) is None or year_of(f) in years(row)]


def missing_series(countries=None):
    """(row, years without a file) for every series that is not complete on disk. A series in files that are not divided
    by year is missing as a whole or not at all."""
    out = []
    for row in read_table(countries):
        stored = {year_of(f) for f in stored_files(row)}
        absent = [y for y in years(row) if y not in stored]
        if absent and stored != {None}:
            out.append((row, absent))
    return out
