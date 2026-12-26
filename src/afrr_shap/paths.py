"""Canonical paths for source data and generated data products."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"

ENTSOE_DIR = RAW_DIR / "entsoe"
BALTIC_DIR = RAW_DIR / "baltic"
EMS_DIR = RAW_DIR / "ems"
SWISSGRID_DIR = RAW_DIR / "swissgrid"
OKTE_DIR = RAW_DIR / "okte"
APG_DIR = RAW_DIR / "apg"
NETZTRANSPARENZ_DIR = RAW_DIR / "netztransparenz"
BORZEN_DIR = RAW_DIR / "borzen"
ELIA_DIR = RAW_DIR / "elia"
OFFICIAL_PRICES_DIR = RAW_DIR / "official_prices"
WEATHER_DIR = RAW_DIR / "weather"
ERA5_RAW_DIR = INTERIM_DIR / "era5_raw"
FX_RATES_PATH = REFERENCE_DIR / "ecb_eur_rates.csv"

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "figures"
SAMPLES_DIR = PROJECT_ROOT / "samples"
