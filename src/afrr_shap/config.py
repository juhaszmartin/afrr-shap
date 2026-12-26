"""Loading and accessors for versioned pipeline configuration."""

import os
from datetime import UTC, datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "default.yaml"


def _read(path):
    with path.open() as f:
        config = yaml.safe_load(f) or {}
    if "countries_file" in config:  # relative to the file that names it
        config["countries_file"] = str(path.parent / config["countries_file"])
    return config


def _overlay(base, changes):
    """base with the settings in changes; nested mappings are merged, everything else is replaced."""
    merged = dict(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            value = _overlay(merged[key], value)
        merged[key] = value
    return merged


def load_config(path=None):
    """Load a pipeline config and its country metadata. What the file leaves out comes from default.yaml."""
    config_path = Path(path or os.environ.get("AFRR_CONFIG", DEFAULT_CONFIG_PATH))
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    config = _overlay(_read(DEFAULT_CONFIG_PATH), _read(config_path))
    if not dev_start(config) < test_start(config) < test_end(config):
        raise ValueError(
            f"{config_path}: dev_start, test_start and test_end have to follow each other"
        )
    with open(config["countries_file"]) as f:
        config["countries"] = yaml.safe_load(f)
    return config


def dev_start(config):
    return datetime.fromisoformat(config["data"]["dev_start"]).astimezone(UTC)


def test_start(config):
    return datetime.fromisoformat(config["data"]["test_start"]).astimezone(UTC)


def test_end(config):
    return datetime.fromisoformat(config["data"]["test_end"]).astimezone(UTC)


def shap_seeds(config):
    seeds = config["shap"]["seeds"]
    return range(seeds["start"], seeds["stop"])


DEFAULT_CONFIG = load_config()
DEV_START = dev_start(DEFAULT_CONFIG)
TEST_START = test_start(DEFAULT_CONFIG)
TEST_END = test_end(DEFAULT_CONFIG)
TIME_FEATURES = [
    "qh_of_day_sin",
    "qh_of_day_cos",
    "qh_of_hour_sin",
    "qh_of_hour_cos",
    "dayofweek_sin",
    "dayofweek_cos",
    "is_weekend",
    "day_of_year_sin",
    "day_of_year_cos",
    "is_holiday",
]
SHAP_SEEDS = shap_seeds(DEFAULT_CONFIG)
