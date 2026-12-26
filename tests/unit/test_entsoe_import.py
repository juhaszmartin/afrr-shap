import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
from entsoe.exceptions import NoMatchingDataError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import fill_entsoe_gaps


class ImportTests(unittest.TestCase):
    """A border without imports on the requested day must come back as zeros and not disappear."""

    def setUp(self):
        self.start = pd.Timestamp("2024-12-31", tz="UTC")
        self.end = self.start + pd.Timedelta(days=1)

    def query(self, flows):
        def query_crossborder_flows(country_code_from, **_):
            if country_code_from not in flows:
                raise NoMatchingDataError
            index = pd.date_range(self.start, self.end, freq="h", inclusive="left")
            return pd.Series(flows[country_code_from], index=index)

        client = mock.Mock(query_crossborder_flows=query_crossborder_flows)
        with mock.patch.object(fill_entsoe_gaps, "client", lambda: client):
            return fill_entsoe_gaps.QUERIES["import"]("AT", self.start, self.end)

    def test_idle_border_is_kept_as_zero(self):
        df = self.query({"CZ": 100.0, "HU": 0.0})
        self.assertEqual(list(df.columns), ["CZ", "HU", "sum"])
        self.assertTrue((df["HU"] == 0).all())
        self.assertTrue((df["sum"] == 100).all())
        self.assertEqual(len(df), 24)

    def test_no_data_at_all_is_reported(self):
        with self.assertRaises(NoMatchingDataError):
            self.query({})


if __name__ == "__main__":
    unittest.main()
