import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd
import polars as pl

from scripts import official_prices_download as official
from scripts import preprocess_all

SWISSGRID_XML = """<root><timeSeries><Report_TS_Titel_en>BG-long</Report_TS_Titel_en>
<DATAVALUE><TIME>2025-10-26T02:45:00+02:00</TIME><VALUE>5.5</VALUE></DATAVALUE>
<DATAVALUE><TIME>2025-10-26T02:00:00+01:00</TIME><VALUE>-1.25</VALUE></DATAVALUE>
<DATAVALUE><TIME>2025-10-26T02:15:00+01:00</TIME><VALUE></VALUE></DATAVALUE>
</timeSeries></root>"""


def created(day):
    return pd.Timestamp(day, tz="UTC")


class ParsingTests(unittest.TestCase):
    def test_numbers_in_both_notations(self):
        for text, value in (
            ("1.234,56", 1234.56),
            ("1,234.56", 1234.56),
            ("-12,30", -12.3),
            ("0.05", 0.05),
        ):
            self.assertEqual(official.number(text), value)

    def test_kind_from_the_title(self):
        for title, kind in (
            ("Preţ dezechilibru - DEFICIT", "deficit"),
            ("Preț pentru excedent", "surplus"),
            ("Preţ final unic", "single"),
        ):
            self.assertEqual(official.kind_of(official.plain(title)), kind)

    def test_swissgrid_times_have_an_offset_and_blanks_are_left_out(self):
        s = official.parse_swissgrid(SWISSGRID_XML)["BG-long"]
        self.assertEqual(
            list(s.index), [created("2025-10-26 00:45"), created("2025-10-26 01:00")]
        )
        self.assertEqual(list(s), [55, -12.5])  # ct/kWh -> EUR/MWh


class NewestTests(unittest.TestCase):
    DAY = (2026, 6, 1)

    def test_newest_document_wins_per_quarter_hour(self):
        d = official.newest(
            [
                (created("2026-08-20"), "single", {(self.DAY, 1): 20.0}),
                (
                    created("2026-07-15"),
                    "single",
                    {(self.DAY, 1): 10.0, (self.DAY, 2): 11.0},
                ),
            ]
        )
        self.assertEqual(list(d["long"]), [20, 11])
        self.assertEqual(list(d["short"]), [20, 11])
        self.assertEqual(d.index[0], created("2026-05-31 21:00"))  # local midnight

    def test_form_of_the_newer_release(self):
        """A single price that was later split into two, and the other way round."""
        single = {(self.DAY, 1): 1.0}
        for single_day, expected in (("2026-07-15", (3, 2)), ("2026-09-15", (1, 1))):
            d = official.newest(
                [
                    (created(single_day), "single", single),
                    (created("2026-08-20"), "deficit", {(self.DAY, 1): 2.0}),
                    (created("2026-08-21"), "surplus", {(self.DAY, 1): 3.0}),
                ]
            )
            self.assertEqual((d["long"].iloc[0], d["short"].iloc[0]), expected)

    def test_quarter_hours_count_elapsed_time(self):
        """The day of the change to winter time has 100 quarter-hours."""
        day = (2025, 10, 26)
        d = official.newest(
            [(created("2026-01-01"), "single", {(day, i): 0.0 for i in range(1, 101)})]
        )
        self.assertEqual(d.index[-1] - d.index[0], pd.Timedelta(hours=24.75))
        self.assertEqual(d.index[-1], created("2025-10-26 21:45"))


class ApplyTests(unittest.TestCase):
    T0 = datetime(2025, 1, 2, tzinfo=UTC)

    def frame(self, long, short, names):
        time = [self.T0 + timedelta(minutes=15 * i) for i in range(len(long))]
        return pl.DataFrame({"timestamp": time, names[0]: long, names[1]: short}).cast(
            {"timestamp": pl.Datetime("us", "UTC")}
        )

    def setUp(self):
        self.columns = ["imbalance_prices - Long", "imbalance_prices - Short"]
        self.entsoe = self.frame([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], self.columns)

    def apply(self, country, stored):
        with tempfile.TemporaryDirectory() as d:
            for cc, df in stored.items():
                df.write_parquet(Path(d) / f"{cc}.parquet")
            with mock.patch.object(preprocess_all, "OFFICIAL_PRICES_DIR", Path(d)):
                return preprocess_all.apply_official_prices(self.entsoe, country)

    def test_operator_price_first_and_entsoe_where_it_is_missing(self):
        prices = self.frame([10.0, None], [40.0, 50.0], ["long", "short"])
        out = self.apply("CH", {"CH": prices})
        self.assertEqual(out[self.columns[0]].to_list(), [10, 2, 3])
        self.assertEqual(out[self.columns[1]].to_list(), [40, 50, 6])

    def test_other_countries_need_no_file(self):
        self.assertTrue(self.apply("AT", {}).equals(self.entsoe))

    def test_missing_file_is_an_error(self):
        """Prices of one country must not make the other one look complete."""
        prices = self.frame([10.0], [40.0], ["long", "short"])
        with self.assertRaises(FileNotFoundError):
            self.apply("RO", {"CH": prices})
