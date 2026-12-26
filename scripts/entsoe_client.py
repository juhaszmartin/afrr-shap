"""ENTSO-E clients that repeat a request while the platform is overloaded. entsoe-py itself repeats only lost connections
and waits for an answer without a time limit."""

import os
import time

import requests
from entsoe import EntsoePandasClient, EntsoeRawClient

WAITS = (10, 30, 60, 120)  # seconds between two attempts
TIMEOUT = 120  # seconds without an answer


class PatientRequests:
    def _base_request(self, *args, **kwargs):
        for wait in (*WAITS, None):
            try:
                return super()._base_request(*args, **kwargs)
            except (
                requests.ConnectionError,
                requests.Timeout,
                requests.HTTPError,
            ) as ex:
                status = 503 if ex.response is None else ex.response.status_code
                if wait is None or (status < 500 and status != 429):
                    raise
            time.sleep(wait)


class PandasClient(PatientRequests, EntsoePandasClient):
    pass


class RawClient(PatientRequests, EntsoeRawClient):
    pass


def options():
    return {
        "api_key": os.environ["ENTSOE_API_KEY"],
        "retry_count": 1,  # repeated above instead
        "retry_delay": 0,
        "timeout": TIMEOUT,
    }
