import unittest
from datetime import UTC, datetime, timedelta

import polars as pl

from scripts.preprocess_all import (
    EMS_BROKEN,
    ems_with_entsoe_fallback,
    latest_published_forecast,
)

ID, DA = "intraday_wind_and_solar_forecast", "wind_and_solar_forecast"
QUARTER = timedelta(minutes=15)


def features(start, periods, step, lags):
    """Every intraday value is 1 and every day-ahead value 0, so the output shows which one was taken."""
    ts = [start + i * step for i in range(periods)]
    cols = {f"{ID} - Solar": 1.0, f"{DA} - Solar": 0.0}
    for lag in lags:
        cols |= {f"{ID}-Solar_t{lag}": 1.0, f"{DA}-Solar_t{lag}": 0.0}
    return pl.DataFrame(
        {"timestamp": ts}, schema={"timestamp": pl.Datetime("us", "UTC")}
    ).with_columns(pl.lit(v).alias(c) for c, v in cols.items())


class LatestPublishedForecastTests(unittest.TestCase):
    def test_intraday_forecast_is_used_from_eight_brussels_time(self):
        # Winter: 08:00 in Brussels = 07:00 UTC. The row 06:45 UTC ends at 07:00, so its forecast may use the update.
        X = features(datetime(2025, 1, 15, 6, 15, tzinfo=UTC), 4, QUARTER, [])
        out = latest_published_forecast(X, QUARTER)
        self.assertEqual(out[f"{ID} - Solar"].to_list(), [0.0, 0.0, 1.0, 1.0])

    def test_summer_time(self):
        # 08:00 CEST = 06:00 UTC
        X = features(datetime(2025, 7, 15, 5, 30, tzinfo=UTC), 3, QUARTER, [])
        out = latest_published_forecast(X, QUARTER)
        self.assertEqual(out[f"{ID} - Solar"].to_list(), [0.0, 1.0, 1.0])

    def test_lags_and_leads_follow_the_day_they_are_delivered_on(self):
        # Forecast made at 23:15 UTC = 00:15 CET on 16 January
        X = features(
            datetime(2025, 1, 15, 23, 0, tzinfo=UTC), 1, QUARTER, ["-30min", "+15min"]
        )
        out = latest_published_forecast(X, QUARTER)
        # 23:30 CET on the 15th: published that morning; 00:15 CET on the 16th: not yet
        self.assertEqual(out[f"{ID}-Solar_t-30min"].item(), 1.0)
        self.assertEqual(out[f"{ID}-Solar_t+15min"].item(), 0.0)

    def test_leads_across_midnight(self):
        # Made at 22:45 UTC = 23:45 CET on the 15th: today's update is out, tomorrow's is not
        X = features(
            datetime(2025, 1, 15, 22, 30, tzinfo=UTC), 1, QUARTER, ["+15min", "+30min"]
        )
        out = latest_published_forecast(X, QUARTER)
        self.assertEqual(out[f"{ID}-Solar_t+15min"].item(), 1.0)  # 23:45 CET
        self.assertEqual(out[f"{ID}-Solar_t+30min"].item(), 0.0)  # 00:00 CET, next day

    def test_hourly_grid(self):
        hour = timedelta(hours=1)
        X = features(datetime(2025, 1, 15, 5, 0, tzinfo=UTC), 3, hour, ["+3h"])
        out = latest_published_forecast(X, hour)
        self.assertEqual(out[f"{ID} - Solar"].to_list(), [0.0, 1.0, 1.0])
        self.assertEqual(out[f"{ID}-Solar_t+3h"].to_list(), [0.0, 1.0, 1.0])

    def test_day_ahead_columns_stay_and_unpaired_intraday_columns_go(self):
        X = features(datetime(2025, 1, 15, 0, 0, tzinfo=UTC), 2, QUARTER, [])
        out = latest_published_forecast(X, QUARTER)
        self.assertEqual(out[f"{DA} - Solar"].to_list(), [0.0, 0.0])
        out = latest_published_forecast(X.drop(f"{DA} - Solar"), QUARTER)
        self.assertEqual(out.columns, ["timestamp"])


class EmsFallbackTests(unittest.TestCase):
    def test_entsoe_price_only_where_the_ems_file_is_broken(self):
        lo, hi = EMS_BROKEN
        ts = [lo - timedelta(hours=1), lo, hi - timedelta(hours=1), hi]
        schema = {"timestamp": pl.Datetime("us", "UTC"), "p": pl.Float64}
        ems = pl.DataFrame({"timestamp": ts, "p": [1.0] * 4}, schema=schema)
        entsoe = pl.DataFrame({"timestamp": ts, "p": [2.0] * 4}, schema=schema)
        entsoe = entsoe.with_columns(
            pl.col("timestamp").dt.cast_time_unit("ns"),
            pl.lit(1).alias("_source_priority"),
        )
        out = pl.concat(ems_with_entsoe_fallback(ems, [entsoe]), how="diagonal")
        self.assertEqual(out.sort("timestamp")["p"].to_list(), [1.0, 2.0, 2.0, 1.0])


if __name__ == "__main__":
    unittest.main()
