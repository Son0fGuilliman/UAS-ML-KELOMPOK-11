"""Regresi untuk pemetaan kode hilang dan pemeriksaan kunci."""
import unittest

import polars as pl

from preprocess_fraud import (SIGNALS, check_ids, finish_stats, fit_medians,
                              transform_signals, update_stats)


def signals(values):
    return pl.DataFrame({c: pl.Series(values, dtype=pl.Int8) for c in SIGNALS})


class TestAudit(unittest.TestCase):
    def test_train_median_and_indicators(self):
        medians = fit_medians(signals([-1, None, 0, 5]))
        self.assertEqual(medians["signal_01"], 2.5)
        other = signals([0, -1, 100, None]).with_columns(pl.lit(-1).alias("untouched"))
        result = transform_signals(other, medians, "logistic")
        self.assertEqual(result["signal_01"].to_list(), [0, 2.5, 100, 2.5])
        self.assertEqual(result["signal_01_missing"].to_list(), [0, 1, 0, 1])
        self.assertEqual(result["untouched"].to_list(), [-1]*4)
        self.assertEqual(result["signal_01"].dtype, pl.Float32)
        lgb = transform_signals(other, medians, "lightgbm")
        self.assertEqual(lgb["signal_01"].is_nan().to_list(), [False, True, False, True])
        self.assertEqual(lgb["signal_01_missing"].dtype, pl.Int8)

    def test_no_readings(self):
        with self.assertRaises(ValueError):
            fit_medians(signals([None, -1]))

    def test_constant_across_files(self):
        stats = {}
        update_stats(signals([None, -1, 4]), stats)
        rows = finish_stats("train", stats, {}, 3)
        self.assertTrue(rows[0]["constant"])
        self.assertEqual(rows[0]["missing"], 2)
        update_stats(signals([6, 4, 4]), stats)
        self.assertFalse(finish_stats("train", stats, {}, 6)[0]["constant"])

    def test_invalid_reading(self):
        with self.assertRaises(ValueError):
            update_stats(signals([101]), {})

    def test_duplicate_between_splits(self):
        ids = {"train": pl.Series([2]), "test": pl.Series([3, 4])}
        check_ids(ids, pl.Series([4, 3]))
        with self.assertRaises(ValueError):
            check_ids(ids, pl.Series([3, 5]))
        with self.assertRaises(ValueError):
            check_ids(ids, pl.Series([3, 3]))
        ids["validation"] = pl.Series([2])
        with self.assertRaises(ValueError):
            check_ids(ids, pl.Series([3, 4]))


if __name__ == "__main__":
    unittest.main()
