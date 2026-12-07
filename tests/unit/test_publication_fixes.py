import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import polars as pl

from scripts import preprocess_all
from scripts.preprocess_all import fix_sk_one_sided_price


def prices(timestamps, long, short):
    return pl.DataFrame(
        {"timestamp": timestamps, "Long": long, "Short": short},
        schema={"timestamp": pl.Datetime("us", "UTC"), "Long": pl.Float64, "Short": pl.Float64},
    )


class SkOneSidedPriceTests(unittest.TestCase):
    def test_price_in_short_field_has_its_sign_flipped_from_july_2024(self):
        ts = [
            datetime(2024, 6, 30, 21, 45, tzinfo=UTC),  # 30 Jun 23:45 Bratislava: as published
            datetime(2024, 6, 30, 22, 0, tzinfo=UTC),  # 1 Jul 00:00: Short = -price
            datetime(2025, 3, 1, 14, tzinfo=UTC),  # price in Long
            datetime(2025, 3, 1, 14, 15, tzinfo=UTC),  # both zero: a price of 0
        ]
        out = fix_sk_one_sided_price(prices(ts, [0.0, 0.0, 80.5, 0.0], [-5.0, 0.9, 0.0, 0.0]))
        self.assertEqual(out["Long"].to_list(), [-5.0, -0.9, 80.5, 0.0])
        self.assertEqual(out["Short"].to_list(), out["Long"].to_list())

    def test_two_sided_prices_before_july_2024_are_untouched(self):
        ts = [datetime(2023, 6, 1, 12, tzinfo=UTC)]
        out = fix_sk_one_sided_price(prices(ts, [132.0], [132.0]))
        self.assertEqual(out["Long"].to_list(), [132.0])


class LoaderFixTests(unittest.TestCase):
    def load(self, cc, cat, frame):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / cat / f"country={cc}" / "year=2025" / "data.parquet"
            f.parent.mkdir(parents=True)
            frame.write_parquet(f)
            with mock.patch.object(preprocess_all, "ENTSOE_DIR", Path(tmp)):
                return preprocess_all.load_entsoe_data(cc, is_hourly=True)

    def test_fi_volume_is_converted_from_mw_to_mwh(self):
        v = pl.DataFrame(
            {"timestamp": [datetime(2025, 6, 1, 12, tzinfo=UTC)], "value": [-40.0]},
            schema={"timestamp": pl.Datetime("us", "UTC"), "value": pl.Float64},
        )
        self.assertEqual(self.load("FI", "imbalance_volumes", v)["imbalance_volume"].to_list(), [-10.0])

    def test_sk_zero_volume_days_are_blanked(self):
        ts = [datetime(2025, 2, 11, 22, 45, tzinfo=UTC), datetime(2025, 2, 11, 23, tzinfo=UTC), datetime(2025, 3, 9, 23, tzinfo=UTC)]
        v = pl.DataFrame(
            {"timestamp": ts, "value": [6.5, 0.0, 3.0]},
            schema={"timestamp": pl.Datetime("us", "UTC"), "value": pl.Float64},
        )
        self.assertEqual(self.load("SK", "imbalance_volumes", v)["imbalance_volume"].to_list(), [6.5, None, 3.0])


class EmsSourceTests(unittest.TestCase):
    def test_rs_imbalance_price_comes_from_ems(self):
        ts = datetime(2026, 8, 1, 10, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmp:
            entsoe, ems = Path(tmp) / "entsoe", Path(tmp) / "ems"
            f = entsoe / "imbalance_prices" / "country=RS" / "year=2026" / "data.parquet"
            f.parent.mkdir(parents=True)
            prices([ts], [90.0], [90.0]).write_parquet(f)  # ENTSO-E: preliminary value
            g = ems / "year=2026" / "data.parquet"
            g.parent.mkdir(parents=True)
            pl.DataFrame(
                {"timestamp": [ts], "price": [112.5], "final": [1]},
                schema={"timestamp": pl.Datetime("us", "UTC"), "price": pl.Float64, "final": pl.Int64},
            ).write_parquet(g)
            with (
                mock.patch.object(preprocess_all, "ENTSOE_DIR", entsoe),
                mock.patch.object(preprocess_all, "EMS_DIR", ems),
            ):
                out = preprocess_all.load_entsoe_data("RS", is_hourly=True)
        self.assertEqual(out["imbalance_price_long"].to_list(), [112.5])
        self.assertEqual(out["imbalance_price_short"].to_list(), [112.5])


class TimeLabelTests(unittest.TestCase):
    def test_late_window_is_moved_back_and_the_overlap_keeps_the_outside_value(self):
        ts = [datetime(2023, 7, 20, 21, tzinfo=UTC), datetime(2023, 7, 20, 22, tzinfo=UTC), datetime(2023, 7, 20, 23, tzinfo=UTC)]
        df = pl.DataFrame(
            {"timestamp": ts, "load - Actual Load": [1.0, 2.0, 3.0]},
            schema={"timestamp": pl.Datetime("us", "UTC"), "load - Actual Load": pl.Float64},
        )
        # FR load is 1 h late from local midnight of 21 July 2023 (22:00 UTC): 2.0 belongs to 21:00, 3.0 to 22:00
        out = preprocess_all.fix_time_labels(df, "FR", "load")
        self.assertEqual(out["timestamp"].dt.replace_time_zone(None).to_list(), [t.replace(tzinfo=None) for t in ts])
        self.assertEqual(out["load - Actual Load"].to_list(), [1.0, 3.0, None])  # the last hour is left empty

    def test_column_restricted_shift_leaves_the_other_columns(self):
        ts = [datetime(2025, 9, 10, 10, tzinfo=UTC), datetime(2025, 9, 10, 11, tzinfo=UTC)]
        df = pl.DataFrame(
            {"timestamp": ts, "generation - Solar - Actual Aggregated": [5.0, 6.0], "generation - Nuclear - Actual Aggregated": [7.0, 8.0]},
            schema={"timestamp": pl.Datetime("us", "UTC"), "generation - Solar - Actual Aggregated": pl.Float64, "generation - Nuclear - Actual Aggregated": pl.Float64},
        )
        out = preprocess_all.fix_time_labels(df, "SI", "generation")  # SI solar is 1 h early in Sep-Oct 2025
        self.assertEqual(out["generation - Nuclear - Actual Aggregated"].to_list()[:2], [7.0, 8.0])
        self.assertEqual(out["generation - Solar - Actual Aggregated"].to_list(), [None, 5.0, 6.0])


class FakeValueTests(unittest.TestCase):
    def test_blank_without_columns_only_touches_the_category(self):
        ts = [datetime(2022, 3, 1, 12, tzinfo=UTC)]
        df = pl.DataFrame(
            {"timestamp": ts, "load_forecast - Forecasted Load": [7000.0], "imbalance_price_long": [80.0]},
            schema={"timestamp": pl.Datetime("us", "UTC"), "load_forecast - Forecasted Load": pl.Float64, "imbalance_price_long": pl.Float64},
        )
        out = preprocess_all.blank_fake_values(df, "CH", "load_forecast")
        self.assertEqual(out["load_forecast - Forecasted Load"].to_list(), [None])
        self.assertEqual(out["imbalance_price_long"].to_list(), [80.0])


if __name__ == "__main__":
    unittest.main()
