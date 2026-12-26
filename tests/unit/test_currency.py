import unittest
from datetime import UTC, date, datetime

import polars as pl

from scripts import preprocess_all


class CurrencyConversionTests(unittest.TestCase):
    def setUp(self):
        preprocess_all._fx_rates = pl.DataFrame(
            {
                "date": [date(2025, 1, 3)],
                "currency": ["HUF"],
                "per_eur": [400.0],
            }
        )

    def tearDown(self):
        preprocess_all._fx_rates = None

    def test_converts_local_currency_using_last_published_rate(self):
        frame = pl.DataFrame(
            {
                "timestamp": [
                    datetime(2025, 1, 3, 12, tzinfo=UTC),
                    datetime(2025, 1, 4, 12, tzinfo=UTC),
                ],
                "Long": [800.0, 400.0],
            }
        )

        result = preprocess_all.convert_to_eur(frame, "imbalance_prices", "HU")

        self.assertEqual(result["Long"].to_list(), [2.0, 1.0])

    def test_hu_prices_published_in_eur_from_october_2026_are_kept(self):
        preprocess_all._fx_rates = pl.DataFrame(
            {"date": [date(2026, 9, 30)], "currency": ["HUF"], "per_eur": [400.0]}
        )
        frame = pl.DataFrame(
            {
                "timestamp": [
                    datetime(2026, 9, 30, 21, 45, tzinfo=UTC),  # last HUF quarter-hour
                    datetime(
                        2026, 9, 30, 22, 0, tzinfo=UTC
                    ),  # local midnight 1 Oct: EUR
                ],
                "Long": [80_000.0, 210.0],
            }
        )

        result = preprocess_all.convert_to_eur(frame, "imbalance_prices", "HU")

        self.assertEqual(result["Long"].to_list(), [200.0, 210.0])

    def test_raises_when_no_rate_exists_for_non_euro_value(self):
        preprocess_all._fx_rates = pl.DataFrame(
            {"date": [date(2025, 1, 1)], "currency": ["PLN"], "per_eur": [4.0]}
        )
        frame = pl.DataFrame(
            {
                "timestamp": [datetime(2025, 1, 3, tzinfo=UTC)],
                "Long": [800.0],
            }
        )

        with self.assertRaisesRegex(ValueError, "without an HUF rate"):
            preprocess_all.convert_to_eur(frame, "imbalance_prices", "HU")


if __name__ == "__main__":
    unittest.main()
