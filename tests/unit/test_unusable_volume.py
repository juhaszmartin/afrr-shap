import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import polars as pl

from scripts import preprocess_all

# the download scripts import each other as top-level modules
sys.path.insert(0, str(Path(preprocess_all.__file__).parent))
import fill_entsoe_gaps


class UnusableVolumeTests(unittest.TestCase):
    """ENTSO-E's ES and NL volumes are not the system imbalance: they must not reach the targets or the inputs."""

    def load(self, country):
        ts = pl.Series(
            "timestamp",
            [datetime(2024, 1, 1, tzinfo=UTC)],
            dtype=pl.Datetime("us", "UTC"),
        )
        frames = {
            "imbalance_prices": pl.DataFrame([ts]).with_columns(Long=10.0, Short=12.0),
            "imbalance_volumes": pl.DataFrame([ts]).with_columns(value=5.0),
        }
        with tempfile.TemporaryDirectory() as root:
            for category, frame in frames.items():
                folder = Path(root) / category / f"country={country}" / "year=2024"
                folder.mkdir(parents=True)
                frame.write_parquet(folder / "data.parquet")
            with mock.patch.object(preprocess_all, "ENTSOE_DIR", Path(root)):
                return preprocess_all.load_entsoe_data(country)

    def test_es_and_nl_keep_their_prices_only(self):
        for country in ("ES", "NL"):
            self.assertEqual(
                self.load(country).columns,
                ["timestamp", "imbalance_price_long", "imbalance_price_short"],
            )

    def test_other_countries_keep_the_volume(self):
        self.assertIn("imbalance_volume", self.load("BE").columns)


class ErrorTextTests(unittest.TestCase):
    def test_api_token_is_masked(self):
        error = RuntimeError(
            "400 Client Error for url: https://host/api?documentType=A85&securityToken=abc-123&periodStart=1"
        )
        text = fill_entsoe_gaps.error_text(error, 500)
        self.assertNotIn("abc-123", text)
        self.assertIn("securityToken=***&periodStart=1", text)


if __name__ == "__main__":
    unittest.main()
