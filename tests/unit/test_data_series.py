import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import build_data_package
import download_data

from afrr_shap import data_series
from afrr_shap.data_series import (
    COUNTRIES,
    ENTSOE_SERIES,
    OTHER_SERIES,
    in_package,
    missing_series,
    read_table,
    years,
)


class SharingRuleTests(unittest.TestCase):
    """What may be passed on: a mistake here would publish data without a licence."""

    def test_entsoe_series_on_the_list_for_free_reuse(self):
        shared = {s.item.split("[")[1] for s in ENTSOE_SERIES.values() if s.free}
        self.assertEqual(shared, {"17.1.G]", "17.1.H]", "17.1.F]", "6.1.B]", "12.1.G]"})

    def test_flows_with_gb_and_turkey_stay_out(self):
        without = {cc for cc in COUNTRIES if not in_package(cc, "import")}
        self.assertEqual(without, {"BE", "FR", "GR"})

    def test_only_licensed_sources_besides_entsoe(self):
        shared = {name.split("/")[0] for name, s in OTHER_SERIES.items() if s.free}
        self.assertEqual(shared, {"baltic", "weather", "exchange_rates"})

    def test_operator_values_stay_out_of_the_corrected_series(self):
        left_out = {
            series: {
                cc
                for cc in COUNTRIES
                if series in build_data_package.operator_values(cc)
            }
            for series in ("imbalance_prices", "imbalance_volumes")
        }
        self.assertEqual(
            left_out,
            {
                "imbalance_prices": {"AT", "CH", "DE", "RO", "RS", "SK"},
                "imbalance_volumes": {"AT", "DE", "RS", "SI", "SK"},
            },
        )


class TableTests(unittest.TestCase):
    """data_series.csv is what the paper and the download script refer to."""

    def setUp(self):
        self.rows = read_table()

    def test_follows_the_definitions(self):
        for r in self.rows:
            with self.subTest(country=r["country"], series=r["series"]):
                shared = in_package(r["country"], r["series"])
                self.assertEqual(r["in_package"], "yes" if shared else "no")
                if r["series"] in ENTSOE_SERIES:
                    s = ENTSOE_SERIES[r["series"]]
                    self.assertEqual(r["document_type"], s.document_type)
                    self.assertEqual(r["process_type"], s.process_type)
                    self.assertTrue(r["area"])
                else:
                    self.assertIn(r["country"], OTHER_SERIES[r["series"]].countries)
                self.assertTrue(years(r))
                self.assertTrue(r["accessed_until_2025"] and r["accessed_2026"])

    def test_has_every_country_and_source(self):
        listed = {(r["country"], r["series"]) for r in self.rows}
        self.assertEqual(len(listed), len(self.rows))
        for cc in COUNTRIES:
            self.assertLessEqual(
                {(cc, s) for s in ("imbalance_prices", "load", "import", "weather")},
                listed,
            )
        for name, s in OTHER_SERIES.items():
            self.assertLessEqual({(cc, name) for cc in s.countries}, listed)


class MissingSeriesTests(unittest.TestCase):
    ROWS = (
        {"country": "AT", "series": "load", "years": "2024 2025 2026"},
        {"country": "AT", "series": "weather", "years": "2024 2025 2026"},
    )
    FILES = ("raw/load/country=AT/year=*/*.parquet", "raw/weather/austria_*.csv")

    def missing(self, *stored):
        rows = [{**r, "files": f} for r, f in zip(self.ROWS, self.FILES, strict=True)]
        with tempfile.TemporaryDirectory() as d:
            for name in stored:
                (Path(d) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / name).touch()
            with (
                mock.patch.object(data_series, "PROJECT_ROOT", Path(d)),
                mock.patch.object(data_series, "read_table", lambda _: rows),
            ):
                return {r["series"]: absent for r, absent in missing_series()}

    def test_names_the_missing_years(self):
        self.assertEqual(
            self.missing(
                "raw/load/country=AT/year=2024/data.parquet",
                "raw/load/country=AT/year=2026/data.parquet",
                "raw/weather/austria_t2m.csv",
            ),
            {"load": [2025]},
        )

    def test_nothing_stored(self):
        every = [2024, 2025, 2026]
        self.assertEqual(self.missing(), {"load": every, "weather": every})


class DownloadTests(unittest.TestCase):
    """The script must not touch what is there: a second download could replace the values of the paper."""

    def run_main(self, before, after, *argv):
        def rows(keys):
            table = {(r["country"], r["series"]): r for r in read_table()}
            return [(table[k], years(table[k])) for k in keys]

        with (
            mock.patch.object(
                download_data, "missing_series", side_effect=[rows(before), rows(after)]
            ),
            mock.patch.object(download_data, "download_entsoe") as entsoe,
            mock.patch.object(download_data.subprocess, "run") as run,
        ):
            run.return_value.returncode = 0
            try:
                download_data.main(list(argv))
                code = 0
            except SystemExit as ex:
                code = ex.code
        requested = [r["series"] for c in entsoe.call_args_list for r in c.args[0]]
        scripts = [
            [Path(c.args[0][1]).name, *c.args[0][2:]] for c in run.call_args_list
        ]
        return requested, scripts, code

    def test_complete_data_are_left_alone(self):
        self.assertEqual(self.run_main([], []), ([], [], 0))

    def test_downloads_only_what_the_package_lacks(self):
        missing = [
            ("RO", "prices"),
            ("RO", "imbalance_prices"),  # in the package
            ("RO", "official_prices/RO"),
            ("SI", "borzen"),  # by hand
        ]
        requested, scripts, _ = self.run_main(missing, [])
        self.assertEqual(requested, ["prices"])
        self.assertEqual(scripts, [["official_prices_download.py", "RO"]])

    def test_fails_if_something_is_still_missing(self):
        for series in ("load", "imbalance_prices"):  # to be downloaded, in the package
            *_, code = self.run_main([("AT", series)], [("AT", series)])
            self.assertNotEqual(code, 0)
