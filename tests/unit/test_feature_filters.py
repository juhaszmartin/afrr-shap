import unittest
from datetime import UTC, datetime, timedelta

import polars as pl

from scripts.preprocess_all import blanks_to_zero, select_feature_columns


class FeatureFilterTests(unittest.TestCase):
    def test_drops_missing_and_constant_features_per_split(self):
        split = datetime(2025, 1, 1, tzinfo=UTC)
        timestamps = [
            split - timedelta(days=2),
            split - timedelta(days=1),
            split,
            split + timedelta(days=1),
        ]
        frame = pl.DataFrame(
            {
                "timestamp": timestamps,
                "kept": [1.0, 2.0, 3.0, 4.0],
                "mostly_missing": [1.0, 2.0, None, None],
                "constant": [7.0, 7.0, 7.0, 7.0],
            }
        )

        kept = select_feature_columns(
            frame, ["kept", "mostly_missing", "constant"], split
        )

        self.assertEqual(kept, ["kept"])

    def test_drops_features_missing_in_test_but_ignores_test_values(self):
        dev = datetime(2025, 1, 1, tzinfo=UTC)
        test = datetime(2026, 1, 1, tzinfo=UTC)
        timestamps = [
            dev - timedelta(days=2),
            dev - timedelta(days=1),
            dev,
            dev + timedelta(days=1),
            test,
            test + timedelta(days=1),
        ]
        frame = pl.DataFrame(
            {
                "timestamp": timestamps,
                "kept": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                # constant in test only: test values are not inspected, so it stays
                "constant_in_test": [1.0, 2.0, 3.0, 4.0, 9.0, 9.0],
                "stops_before_test": [1.0, 2.0, 3.0, 4.0, None, None],
            }
        )

        kept = select_feature_columns(
            frame,
            ["kept", "constant_in_test", "stops_before_test"],
            dev,
            eval_end_ts=test,
        )

        self.assertEqual(kept, ["kept", "constant_in_test"])

    def test_drops_features_that_end_more_than_a_week_before_the_test_period(self):
        dev = datetime(2025, 1, 1, tzinfo=UTC)
        test = datetime(2026, 1, 1, tzinfo=UTC)
        days = [dev + timedelta(days=d) for d in range(-300, 665)]  # to 27 October 2026
        last, values = days[-1], [float(i % 50) for i in range(len(days))]

        def until(cut):
            return [v if t <= cut else None for t, v in zip(days, values, strict=True)]

        frame = pl.DataFrame(
            {
                "timestamp": days,
                "ends_ten_days_early": until(last - timedelta(days=10)),
                "ends_two_days_early": until(last - timedelta(days=2)),
                "gap_of_ten_days": [
                    None
                    if test + timedelta(days=50) <= t < test + timedelta(days=60)
                    else v
                    for t, v in zip(days, values, strict=True)
                ],
            }
        )
        kept = select_feature_columns(frame, frame.columns[1:], dev, eval_end_ts=test)
        self.assertEqual(kept, ["ends_two_days_early", "gap_of_ten_days"])

    def test_drops_features_whose_dev_level_is_outside_the_training_range(self):
        dev = datetime(2025, 1, 1, tzinfo=UTC)
        test = datetime(2026, 1, 1, tzinfo=UTC)
        timestamps = [dev + timedelta(days=d) for d in range(-4, 0)]
        timestamps += [dev + timedelta(days=d) for d in range(4)]
        timestamps += [test + timedelta(days=d) for d in range(4)]
        level = [1.0, 2.0, 1.0, 2.0]
        frame = pl.DataFrame(
            {
                "timestamp": timestamps,
                "kept": level + level + level,
                "new_coverage": level + [10.0, 11.0, 10.0, 11.0] + level,
                # the jump comes in the test period, whose values are not inspected
                "jump_in_test": level + level + [10.0, 11.0, 10.0, 11.0],
            }
        )

        kept = select_feature_columns(
            frame, ["kept", "new_coverage", "jump_in_test"], dev, eval_end_ts=test
        )

        self.assertEqual(kept, ["kept", "jump_in_test"])


class BlankMeansZeroTests(unittest.TestCase):
    def test_short_blanks_are_zero_and_long_ones_stay_missing(self):
        step = timedelta(hours=1)
        n = 24 * 20
        product = [5.0] * n
        product[10:13] = [None] * 3  # not activated for three hours
        product[24 * 5 : 24 * 12] = [None] * (24 * 7)  # a week
        product[24 * 12 + 1 :] = [None] * (24 * 8 - 1)  # not published any more
        other = [1.0] * n
        other[11] = None  # the category reports nothing: unknown, not zero
        frame = pl.DataFrame({"product": product, "other": other}).with_columns(
            pl.when(pl.int_range(pl.len()) == 11)
            .then(None)
            .otherwise(pl.col("product"))
            .alias("product")
        )

        out = blanks_to_zero(frame, ["product", "other"], step)["product"].to_list()

        self.assertEqual(out[9:14], [5.0, 0.0, None, 0.0, 5.0])
        self.assertEqual(set(out[24 * 5 : 24 * 12]), {0.0})
        self.assertEqual(out[24 * 12], 5.0)
        self.assertEqual(set(out[24 * 12 + 1 :]), {None})


if __name__ == "__main__":
    unittest.main()
