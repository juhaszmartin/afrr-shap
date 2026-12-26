import io
import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

import polars as pl

from scripts import (
    apg_download,
    borzen_import,
    elia_download,
    netztransparenz_download,
    preprocess_all,
)
from scripts.okte_download import fetch_month, parse


def prices(timestamps, long, short):
    return pl.DataFrame(
        {"timestamp": timestamps, "Long": long, "Short": short},
        schema={
            "timestamp": pl.Datetime("us", "UTC"),
            "Long": pl.Float64,
            "Short": pl.Float64,
        },
    )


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
        self.assertEqual(
            self.load("FI", "imbalance_volumes", v)["imbalance_volume"].to_list(),
            [-10.0],
        )


class EmsSourceTests(unittest.TestCase):
    def test_rs_imbalance_price_comes_from_ems(self):
        ts = datetime(2026, 8, 1, 10, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmp:
            entsoe, ems = Path(tmp) / "entsoe", Path(tmp) / "ems"
            f = (
                entsoe
                / "imbalance_prices"
                / "country=RS"
                / "year=2026"
                / "data.parquet"
            )
            f.parent.mkdir(parents=True)
            prices([ts], [90.0], [90.0]).write_parquet(f)  # ENTSO-E: preliminary value
            g = ems / "year=2026" / "data.parquet"
            g.parent.mkdir(parents=True)
            pl.DataFrame(
                {"timestamp": [ts], "price": [112.5], "final": [1]},
                schema={
                    "timestamp": pl.Datetime("us", "UTC"),
                    "price": pl.Float64,
                    "final": pl.Int64,
                },
            ).write_parquet(g)
            with (
                mock.patch.object(preprocess_all, "ENTSOE_DIR", entsoe),
                mock.patch.object(preprocess_all, "EMS_DIR", ems),
            ):
                out = preprocess_all.load_entsoe_data("RS", is_hourly=True)
        self.assertEqual(out["imbalance_price_long"].to_list(), [112.5])
        self.assertEqual(out["imbalance_price_short"].to_list(), [112.5])

    def test_rs_volume_is_minus_the_energy_ems_activated_and_netted(self):
        ts = [datetime(2026, 8, 1, h, tzinfo=UTC) for h in (9, 10, 11)]
        with tempfile.TemporaryDirectory() as tmp:
            entsoe, ems = Path(tmp) / "entsoe", Path(tmp) / "ems"
            f = entsoe / "imbalance_volumes" / "country=RS" / "year=2026"
            f.mkdir(parents=True)
            pl.DataFrame({"timestamp": ts, "value": [7.0] * 3}).write_parquet(
                f / "data.parquet"
            )
            g = ems / "year=2026"
            g.mkdir(parents=True)
            pl.DataFrame(  # short, long, and before EMS joined the netting; no value on ENTSO-E is used
                {
                    "timestamp": ts,
                    "afrr": [5.0, -10.0, 4.0],
                    "mfrr": [20.0, -30.0, 0.0],
                    "emergency": [1.0, 0.0, 0.0],
                    "igcc_in": [3.0, 0.0, None],
                    "igcc_out": [0.0, 2.0, None],
                }
            ).write_parquet(g / "data.parquet")
            with (
                mock.patch.object(preprocess_all, "ENTSOE_DIR", entsoe),
                mock.patch.object(preprocess_all, "EMS_DIR", ems),
            ):
                out = preprocess_all.load_entsoe_data("RS", is_hourly=True)
        self.assertEqual(out["imbalance_volume"].to_list(), [-29.0, 42.0, -4.0])


class UnusableVolumeTests(unittest.TestCase):
    def test_es_volume_is_not_read(self):
        ts = datetime(2026, 8, 1, 10, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmp:
            for cat, frame in (
                ("imbalance_prices", prices([ts], [90.0], [95.0])),
                (
                    "imbalance_volumes",
                    pl.DataFrame({"timestamp": [ts], "value": [7.0]}),
                ),
            ):
                f = Path(tmp) / cat / "country=ES" / "year=2026" / "data.parquet"
                f.parent.mkdir(parents=True)
                frame.write_parquet(f)
            with mock.patch.object(preprocess_all, "ENTSOE_DIR", Path(tmp)):
                out = preprocess_all.load_entsoe_data("ES", is_hourly=False)
        self.assertEqual(
            out.columns, ["timestamp", "imbalance_price_long", "imbalance_price_short"]
        )


class OkteSourceTests(unittest.TestCase):
    def day(self, date, n, start=0.0):
        """One day as OKTE's API returns it: n quarter-hours counted from local midnight."""
        return {
            "date": f"{date}T00:00:00",
            "periods": [
                {"period": i + 1, "isp": start + i, "sipr": None, "si": -float(i)}
                for i in range(n)
            ],
        }

    def test_periods_count_elapsed_quarter_hours_across_a_clock_change(self):
        for date, n in (("2025-03-30", 92), ("2025-10-26", 100), ("2025-07-01", 96)):
            out = parse([self.day(date, n)], "final")
            steps = out["timestamp"].diff().dropna().dt.total_seconds().unique()
            self.assertEqual(list(steps), [900.0])
            last = out["timestamp"].iloc[-1].tz_convert("Europe/Bratislava")
            self.assertEqual((last.hour, last.minute), (23, 45))
            self.assertEqual(str(last.date()), date)

    def test_each_day_uses_the_best_settlement_that_exists(self):
        published = {
            "final": [self.day("2026-02-01", 96, start=1000.0)],
            "monthly": [self.day(f"2026-02-{d:02d}", 96) for d in range(1, 29)],
        }
        with mock.patch(
            "scripts.okte_download.fetch", lambda a, b, e: published.get(e, [])
        ):
            out = fetch_month((2026, 2))
        self.assertEqual(len(out), 28 * 96)
        self.assertEqual(
            out["evaluation"].value_counts().to_dict(),
            {"monthly": 27 * 96, "final": 96},
        )
        self.assertEqual(out["isp"].iloc[0], 1000.0)

    def test_sk_price_and_volume_come_from_okte(self):
        ts = datetime(2026, 1, 19, 19, 45, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as tmp:
            entsoe, okte = Path(tmp) / "entsoe", Path(tmp) / "okte"
            for cat, frame in (
                ("imbalance_prices", prices([ts], [25907.54], [0.0])),
                (
                    "imbalance_volumes",
                    pl.DataFrame(
                        {"timestamp": [ts], "value": [-0.1]},
                        schema={
                            "timestamp": pl.Datetime("us", "UTC"),
                            "value": pl.Float64,
                        },
                    ),
                ),
            ):
                f = entsoe / cat / "country=SK" / "year=2026" / "data.parquet"
                f.parent.mkdir(parents=True)
                frame.write_parquet(f)
            g = okte / "year=2026" / "data.parquet"
            g.parent.mkdir(parents=True)
            pl.DataFrame(
                {"timestamp": [ts], "isp": [177.0], "sipr": [151.16], "si": [-4.87]},
                schema={
                    "timestamp": pl.Datetime("us", "UTC"),
                    "isp": pl.Float64,
                    "sipr": pl.Float64,
                    "si": pl.Float64,
                },
            ).write_parquet(g)
            with (
                mock.patch.object(preprocess_all, "ENTSOE_DIR", entsoe),
                mock.patch.object(preprocess_all, "OKTE_DIR", okte),
            ):
                out = preprocess_all.load_entsoe_data("SK", is_hourly=False)
        self.assertEqual(out["imbalance_price_long"].to_list(), [177.0])
        self.assertEqual(out["imbalance_price_short"].to_list(), [177.0])
        self.assertEqual(out["imbalance_volume"].to_list(), [-4.87])


class SettlementSourceTests(unittest.TestCase):
    def test_apg_labels_give_elapsed_quarter_hours_when_the_clocks_change(self):
        hour = lambda h: [f"{h}:{m:02d}" for m in (0, 15, 30, 45)]
        spring = [q for h in range(24) if h != 2 for q in hour(f"{h:02d}")]
        autumn = [
            q
            for h in range(24)
            for name in (("2A", "2B") if h == 2 else (f"{h:02d}",))
            for q in hour(name)
        ]
        for day, labels, n in (
            ("30.03.2025", spring, 92),
            ("26.10.2025", autumn, 100),
        ):
            body = {
                "ResponseData": {
                    "ValueRows": [
                        {"DF": day, "TF": label, "V": [{"V": float(i)}]}
                        for i, label in enumerate(labels)
                    ],
                    "ConfigurationData": {
                        "ResponseTimeSeriesQuality_InternalName": "Final"
                    },
                }
            }
            values, final = apg_download.parse(body)
            self.assertTrue(final)
            self.assertEqual(len(values), n)
            steps = values.index.to_series().diff().dropna().dt.total_seconds()
            self.assertEqual(list(steps.unique()), [900.0])

    def test_apg_yearly_file_is_read_in_the_order_of_the_local_year(self):
        ts = pl.datetime_range(
            datetime(2021, 12, 31, 23),
            datetime(2022, 12, 31, 22, 45),
            "15m",
            time_zone="UTC",
            eager=True,
        ).dt.convert_time_zone("Europe/Vienna")
        rows = [
            f"{t:%Y-%m-%d %H:%M}:00,x,{i},{i / 10}" for i, t in enumerate(ts.to_list())
        ]
        head = "Time from [CET/CEST],Time to [CET/CEST],first,final"
        raw = "\n".join([head, *rows]).encode("utf-8-sig")
        out = apg_download.parse_history(raw, 2022, "final")
        self.assertEqual(len(out), 365 * 96)
        self.assertEqual(out.index[0], datetime(2021, 12, 31, 23, tzinfo=UTC))
        self.assertEqual(out.iloc[-1], (365 * 96 - 1) / 10)
        with self.assertRaises(ValueError):  # a missing row must not shift the rest
            apg_download.parse_history(
                "\n".join([head, *rows[:100], *rows[101:]]).encode(), 2022, "final"
            )

    def test_german_files_are_read_with_their_number_formats(self):
        price = (
            "\ufeffDatum;Zeitzone;von;bis;Einheit;reBAP unterdeckt;reBAP ueberdeckt\r\n"
            "29.06.2022;UTC;11:00;11:15;EUR/MWh;-6.563,34;-6.563,34\r\n"
            "01.12.2026;UTC;00:00;00:15;EUR/MWh;N.A.;N.A.\r\n"
        ).encode()
        out = netztransparenz_download.parse_price(price)
        self.assertEqual(out["rebap"].iloc[0], -6563.34)
        self.assertTrue(out["rebap"].isna().iloc[1])
        self.assertEqual(
            out["timestamp"].iloc[0], datetime(2022, 6, 29, 11, tzinfo=UTC)
        )
        balance = (
            "\ufeffDatum;von;bis;Einheit;Deutschland;Deutschland pos;Deutschland neg\r\n"
            "2025-01-01;00:00;00:15;MW;1350.156;1350.156;0.000\r\n"
        ).encode()
        out = netztransparenz_download.parse_balance(balance)
        self.assertEqual(out["balance_mw"].to_list(), [1350.156])

    def test_settled_values_replace_entsoe_only_where_they_exist(self):
        ts = [datetime(2025, 6, 1, 10, m, tzinfo=UTC) for m in (0, 15, 30)]
        types = {"timestamp": pl.Datetime("us", "UTC"), "value": pl.Float64}
        with tempfile.TemporaryDirectory() as tmp:
            entsoe, tso = Path(tmp) / "entsoe", Path(tmp) / "tso"
            for cat, frame in (
                ("imbalance_prices", prices(ts, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])),
                (
                    "imbalance_volumes",
                    pl.DataFrame(
                        {"timestamp": ts, "value": [-7.0, -8.0, 9.0]}, schema=types
                    ),
                ),
            ):
                f = entsoe / cat / "country=DE" / "year=2025" / "data.parquet"
                f.parent.mkdir(parents=True)
                frame.write_parquet(f)
            g = tso / "year=2025" / "data.parquet"
            g.parent.mkdir(parents=True)
            pl.DataFrame(
                {
                    "timestamp": ts[:2],
                    "rebap": [100.0, None],
                    "balance_mw": [40.0, None],
                },
                schema={
                    "timestamp": pl.Datetime("us", "UTC"),
                    "rebap": pl.Float64,
                    "balance_mw": pl.Float64,
                },
            ).write_parquet(g)
            columns = preprocess_all.SETTLEMENT_SOURCES["DE"][1]
            with (
                mock.patch.object(preprocess_all, "ENTSOE_DIR", entsoe),
                mock.patch.dict(
                    preprocess_all.SETTLEMENT_SOURCES, {"DE": (tso, columns)}
                ),
            ):
                out = preprocess_all.load_entsoe_data("DE", is_hourly=False)
        self.assertEqual(out["imbalance_price_long"].to_list(), [100.0, 2.0, 3.0])
        self.assertEqual(out["imbalance_price_short"].to_list(), [100.0, 2.0, 3.0])
        # 40 MW short in the quarter-hour = -10 MWh in the paper's sign
        self.assertEqual(out["imbalance_volume"].to_list(), [-10.0, -8.0, 9.0])

    def test_german_sample_starts_with_the_present_price_formula(self):
        start = preprocess_all.SETTLEMENT_START["DE"]
        ts = [start - timedelta(minutes=15), start]
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "year=2022" / "data.parquet"
            f.parent.mkdir(parents=True)
            pl.DataFrame({"timestamp": ts, "rebap": [1.0, 2.0]}).write_parquet(f)
            columns = preprocess_all.SETTLEMENT_SOURCES["DE"][1]
            with mock.patch.dict(
                preprocess_all.SETTLEMENT_SOURCES, {"DE": (Path(tmp), columns)}
            ):
                out = preprocess_all.load_settlement("DE", "imbalance_prices")
        self.assertEqual(out["timestamp"].to_list(), [start])

    def test_borzen_month_with_a_repeated_hour(self):
        days = [f"2025-10-{d:02d}" for d in range(1, 32)] + ["2025-11-01"]
        labels = [
            f"{day}T{h:02d}:{m:02d}:00"
            for day in days
            for h in [*range(3), *([2] if day == "2025-10-26" else []), *range(3, 24)]
            for m in (0, 15, 30, 45)
        ]
        value = {"Wpoz_Q": 3.0, "Wneg_Q": -5.0, "INCneg_Q": -1.0}
        series = [
            {
                "HeaderName": name,
                "data": [
                    {"Date": x, "Value": value.get(name, 0.0), "StatusBO": "BO2"}
                    for x in labels
                ],
            }
            for pair in borzen_import.SUMS.values()
            for name in pair
        ]
        out = borzen_import.parse(series, "2025-10")
        self.assertEqual(len(out), 31 * 96 + 4)  # and nothing of 1 November
        self.assertEqual(
            out["timestamp"].iloc[0], datetime(2025, 9, 30, 22, tzinfo=UTC)
        )
        self.assertEqual(
            out["timestamp"].iloc[-1], datetime(2025, 10, 31, 22, 45, tzinfo=UTC)
        )
        self.assertEqual(out["activated_mwh"].unique().tolist(), [-2.0])
        self.assertEqual(out["netting_mwh"].unique().tolist(), [-1.0])
        with tempfile.TemporaryDirectory() as tmp:  # as the browser saves it
            f = Path(tmp) / "vol_2025-10.json"
            f.write_text(json.dumps({"d": json.dumps(series)}))
            self.assertEqual(borzen_import.read(f), series)
        with self.assertRaises(ValueError):  # a missing period must not shift the rest
            series[-1]["data"].pop(100)
            borzen_import.parse(series, "2025-10")

    def test_si_volume_never_comes_from_entsoe_after_the_accession(self):
        ts = [
            datetime(2026, 6, 30, 21, 45, tzinfo=UTC),
            datetime(2026, 6, 30, 22, tzinfo=UTC),
            datetime(2026, 6, 30, 22, 15, tzinfo=UTC),
        ]
        time = pl.Datetime("us", "UTC")
        with tempfile.TemporaryDirectory() as tmp:
            entsoe, borzen = Path(tmp) / "entsoe", Path(tmp) / "borzen"
            f = entsoe / "imbalance_volumes" / "country=SI" / "year=2026"
            g = borzen / "year=2026"
            f.mkdir(parents=True)
            g.mkdir(parents=True)
            pl.DataFrame(
                {"timestamp": ts, "value": [4.0, 50.0, 60.0]},
                schema={"timestamp": time, "value": pl.Float64},
            ).write_parquet(f / "data.parquet")
            pl.DataFrame(
                {"timestamp": ts[1:2], "activated_mwh": [-7.0]},
                schema={"timestamp": time, "activated_mwh": pl.Float64},
            ).write_parquet(g / "data.parquet")
            columns = preprocess_all.SETTLEMENT_SOURCES["SI"][1]
            with (
                mock.patch.object(preprocess_all, "ENTSOE_DIR", entsoe),
                mock.patch.dict(
                    preprocess_all.SETTLEMENT_SOURCES, {"SI": (borzen, columns)}
                ),
            ):
                out = preprocess_all.load_entsoe_data("SI", is_hourly=False)
        self.assertEqual(out["imbalance_volume"].to_list(), [4.0, 7.0, None])


class OfficialPriceTests(unittest.TestCase):
    """The operators' files are not in the repository, so the tests write a small one with the same columns."""

    def apply(self, df, country_code, timestamp, long, short):
        official = prices([timestamp], [long], [short]).rename(
            {"Long": "long", "Short": "short"}
        )
        with tempfile.TemporaryDirectory() as tmp:
            official.write_parquet(Path(tmp) / f"{country_code}.parquet")
            with mock.patch.object(preprocess_all, "OFFICIAL_PRICES_DIR", Path(tmp)):
                return preprocess_all.apply_official_prices(df, country_code)

    def test_official_prices_replace_entsoe_where_the_operator_has_them(self):
        ts = [
            datetime(2022, 12, 31, 22, 45, tzinfo=UTC),  # before Swissgrid's file
            datetime(2025, 1, 1, 23, tzinfo=UTC),
        ]
        df = prices(ts, [10.0, 217.4], [12.0, 217.4]).rename(
            {"Long": "imbalance_prices - Long", "Short": "imbalance_prices - Short"}
        )
        out = self.apply(df, "CH", ts[1], -486.5, 244.6)
        self.assertEqual(
            out["imbalance_prices - Long"].round(6).to_list(), [10.0, -486.5]
        )
        self.assertEqual(
            out["imbalance_prices - Short"].round(6).to_list(), [12.0, 244.6]
        )
        self.assertEqual(out.columns, df.columns)

    def test_ro_official_prices_are_converted_from_ron(self):
        ts = [datetime(2025, 10, 27, 22, tzinfo=UTC)]  # 28 Oct 2025 00:00 in Bucharest
        df = prices(ts, [325.68], [325.68]).rename(
            {"Long": "imbalance_prices - Long", "Short": "imbalance_prices - Short"}
        )
        out = self.apply(df, "RO", ts[0], 237.43, 237.43)  # RON
        self.assertAlmostEqual(out["imbalance_prices - Short"][0], 46.7, delta=0.1)

    def test_other_countries_are_untouched(self):
        df = prices([datetime(2025, 1, 2, tzinfo=UTC)], [1.0], [2.0]).rename(
            {"Long": "imbalance_prices - Long", "Short": "imbalance_prices - Short"}
        )
        self.assertTrue(preprocess_all.apply_official_prices(df, "HU").equals(df))


class TimeLabelTests(unittest.TestCase):
    def test_late_window_is_moved_back_and_the_overlap_keeps_the_outside_value(self):
        ts = [
            datetime(2023, 7, 20, 21, tzinfo=UTC),
            datetime(2023, 7, 20, 22, tzinfo=UTC),
            datetime(2023, 7, 20, 23, tzinfo=UTC),
        ]
        df = pl.DataFrame(
            {"timestamp": ts, "load - Actual Load": [1.0, 2.0, 3.0]},
            schema={
                "timestamp": pl.Datetime("us", "UTC"),
                "load - Actual Load": pl.Float64,
            },
        )
        # FR load is 1 h late from local midnight of 21 July 2023 (22:00 UTC): 2.0 belongs to 21:00, 3.0 to 22:00
        out = preprocess_all.fix_time_labels(df, "FR", "load")
        self.assertEqual(
            out["timestamp"].dt.replace_time_zone(None).to_list(),
            [t.replace(tzinfo=None) for t in ts],
        )
        self.assertEqual(
            out["load - Actual Load"].to_list(), [1.0, 3.0, None]
        )  # the last hour is left empty

    def test_column_restricted_shift_leaves_the_other_columns(self):
        ts = [
            datetime(2025, 9, 10, 10, tzinfo=UTC),
            datetime(2025, 9, 10, 11, tzinfo=UTC),
        ]
        df = pl.DataFrame(
            {
                "timestamp": ts,
                "generation - Solar - Actual Aggregated": [5.0, 6.0],
                "generation - Nuclear - Actual Aggregated": [7.0, 8.0],
            },
            schema={
                "timestamp": pl.Datetime("us", "UTC"),
                "generation - Solar - Actual Aggregated": pl.Float64,
                "generation - Nuclear - Actual Aggregated": pl.Float64,
            },
        )
        out = preprocess_all.fix_time_labels(
            df, "SI", "generation"
        )  # SI solar is 1 h early in Sep-Oct 2025
        self.assertEqual(
            out["generation - Nuclear - Actual Aggregated"].to_list()[:2], [7.0, 8.0]
        )
        self.assertEqual(
            out["generation - Solar - Actual Aggregated"].to_list(), [None, 5.0, 6.0]
        )

    def test_shifts_of_half_an_hour(self):
        name = "wind_and_solar_forecast - Solar"
        for start, first_new in (
            (datetime(2020, 12, 1, 10, tzinfo=UTC), datetime(2020, 12, 1, 10, 30)),
            (datetime(2020, 6, 1, 10, tzinfo=UTC), datetime(2020, 6, 1, 11, 30)),
            (datetime(2024, 6, 1, 10, tzinfo=UTC), datetime(2024, 6, 1, 9, 30)),
        ):
            ts = [start + timedelta(minutes=15 * i) for i in range(4)]
            df = pl.DataFrame(
                {"timestamp": ts, name: [1.0, 2.0, 3.0, 4.0]},
                schema={"timestamp": pl.Datetime("us", "UTC"), name: pl.Float64},
            )
            # NL forecasts: 30 min early in winter and 90 in summer time until 2 Dec 2021, then 30 min late
            out = preprocess_all.fix_time_labels(
                df, "NL", "wind_and_solar_forecast"
            ).drop_nulls()
            self.assertEqual(out[name].to_list(), [1.0, 2.0, 3.0, 4.0])
            self.assertEqual(
                out["timestamp"].dt.replace_time_zone(None).to_list(),
                [first_new + timedelta(minutes=15 * i) for i in range(4)],
            )


class FakeValueTests(unittest.TestCase):
    def test_blank_without_columns_only_touches_the_category(self):
        ts = [datetime(2022, 3, 1, 12, tzinfo=UTC)]
        df = pl.DataFrame(
            {
                "timestamp": ts,
                "load_forecast - Forecasted Load": [7000.0],
                "imbalance_price_long": [80.0],
            },
            schema={
                "timestamp": pl.Datetime("us", "UTC"),
                "load_forecast - Forecasted Load": pl.Float64,
                "imbalance_price_long": pl.Float64,
            },
        )
        out = preprocess_all.blank_fake_values(df, "CH", "load_forecast")
        self.assertEqual(out["load_forecast - Forecasted Load"].to_list(), [None])
        self.assertEqual(out["imbalance_price_long"].to_list(), [80.0])


class EliaSourceTests(unittest.TestCase):
    def test_be_generation_comes_from_elia_where_elia_has_it(self):
        ts = [
            datetime(2019, 12, 31, 23, tzinfo=UTC),
            datetime(2023, 7, 1, 10, tzinfo=UTC),
        ]
        utc = pl.Datetime("us", "UTC")
        name = lambda c: f"('{c}', 'Actual Aggregated')"
        (merged, parts), *_ = preprocess_all.MERGE_COLUMNS["BE"].items()
        thermal = [c.split(" - ")[1] for c in parts]
        with tempfile.TemporaryDirectory() as tmp:
            entsoe, elia = Path(tmp) / "entsoe", Path(tmp) / "elia"
            f = entsoe / "generation" / "country=BE" / "year=2023" / "data.parquet"
            f.parent.mkdir(parents=True)
            pl.DataFrame(
                {"timestamp": ts}
                | {name(c): [100.0, 100.0] for c in thermal}
                | {name("Nuclear"): [3000.0, 3000.0]}
                | {name("Wind Onshore"): [40.0, 40.0]}
                | {"('Hydro Pumped Storage', 'Actual Consumption')": [7.0, 8.0]},
                schema_overrides={"timestamp": utc},
            ).write_parquet(f)
            g = elia / "year=2023" / "data.parquet"
            g.parent.mkdir(parents=True)
            pl.DataFrame(
                {"timestamp": ts[1:]}
                | {c: [200.0 + i] for i, c in enumerate(thermal)}
                | {"Nuclear": [3100.0], "Wind Onshore": [None], "New type": [5.0]},
                schema_overrides={"timestamp": utc, "Wind Onshore": pl.Float64},
            ).write_parquet(g)
            with (
                mock.patch.object(preprocess_all, "ENTSOE_DIR", entsoe),
                mock.patch.object(preprocess_all, "ELIA_DIR", elia),
            ):
                out = preprocess_all.load_entsoe_data("BE", is_hourly=True)
        self.assertEqual(out["timestamp"].to_list(), ts)
        # ENTSO-E before Elia's data start, Elia's four thermal series afterwards, never a mix of the two in one sum
        self.assertEqual(out[merged].to_list(), [400.0, 806.0])
        self.assertEqual(
            out["generation - Nuclear - Actual Aggregated"].to_list(), [3000.0, 3100.0]
        )
        # where Elia has no value, and for series that Elia does not list, ENTSO-E's stay
        self.assertEqual(
            out["generation - Wind Onshore - Actual Aggregated"].to_list(), [40.0, 40.0]
        )
        self.assertEqual(
            out["generation - Hydro Pumped Storage - Actual Consumption"].to_list(),
            [7.0, 8.0],
        )
        self.assertFalse([c for c in out.columns if "New type" in c])

    def test_hourly_mean_counts_blank_quarter_hours_as_zero(self):
        reply = {
            "results": [
                {
                    "hour": "2023-07-01 10",
                    "fuel": "Nuclear",
                    "total": 400,
                    "quarters": 4,
                },
                {"hour": "2023-07-01 10", "fuel": "Other", "total": 0, "quarters": 4},
            ]
        }
        with mock.patch.object(
            elia_download.urllib.request,
            "urlopen",
            lambda request, timeout: io.StringIO(json.dumps(reply)),
        ):
            out = elia_download.fetch(
                datetime(2023, 7, 1, tzinfo=UTC), datetime(2023, 8, 1, tzinfo=UTC)
            )
        self.assertEqual(out["mw"].to_list(), [100.0, 0.0])


class MergeColumnTests(unittest.TestCase):
    def test_be_thermal_series_become_their_sum(self):
        (name, parts), *_ = preprocess_all.MERGE_COLUMNS["BE"].items()
        ts = [datetime(2025, 12, 30, h, tzinfo=UTC) for h in range(3)]
        df = pl.DataFrame(
            {"timestamp": ts, "generation - Nuclear": [2.0] * 3}
        ).with_columns(
            pl.Series(c, [10.0 * (i + 1), 0.0, None if i == 2 else 1.0])
            for i, c in enumerate(parts)
        )
        out = preprocess_all.merge_columns(df, "BE")
        self.assertEqual(out.columns, ["timestamp", "generation - Nuclear", name])
        # blank, not a partial sum, where one of the series is missing
        self.assertEqual(out[name].to_list(), [100.0, 0.0, None])
        # other countries, and categories without these series, are left alone
        self.assertEqual(preprocess_all.merge_columns(df, "AT").columns, df.columns)
        other = df.select("timestamp", "generation - Nuclear")
        self.assertEqual(
            preprocess_all.merge_columns(other, "BE").columns, other.columns
        )


if __name__ == "__main__":
    unittest.main()
