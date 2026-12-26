import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import requests
from entsoe.exceptions import NoMatchingDataError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import entsoe_client


def response(status, text=""):
    r = requests.Response()
    r.status_code, r._content = status, text.encode()
    r.headers["content-type"] = "text/xml"
    return r


class PatientRequestsTests(unittest.TestCase):
    """A year that fails because the platform is overloaded would be missing from the download."""

    def request(self, *answers):
        session = mock.Mock(headers={})
        session.get.side_effect = answers
        client = entsoe_client.RawClient(api_key="key", session=session, retry_count=1)
        day = pd.Timestamp("2025-01-01", tz="UTC")
        with mock.patch.object(entsoe_client.time, "sleep") as sleep:
            try:
                out = client._base_request({}, start=day, end=day).text
            except Exception as ex:  # noqa: BLE001
                out = type(ex)
        waits = [c.args[0] for c in sleep.call_args_list if c.args[0]]
        return out, session.get.call_count, waits

    def test_repeats_while_overloaded(self):
        out = self.request(
            response(599), requests.ReadTimeout(), response(429), response(200, "<a/>")
        )
        self.assertEqual(out[:2], ("<a/>", 4))

    def test_gives_up_in_the_end(self):
        n = len(entsoe_client.WAITS) + 1
        self.assertEqual(
            self.request(*[response(503)] * n)[:2], (requests.HTTPError, n)
        )

    def test_does_not_repeat_what_cannot_succeed(self):
        no_data = response(200, "<text>No matching data found</text>")
        self.assertEqual(self.request(no_data), (NoMatchingDataError, 1, []))
        self.assertEqual(self.request(response(401)), (requests.HTTPError, 1, []))
