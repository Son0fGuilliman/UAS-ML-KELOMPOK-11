"""Uji untuk seleksi fitur dan antrean harian."""
import unittest
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from compare_fraud import evaluate
from fraud_matrix import sample_indices, metadata
from verify_comparison import reference_ap


class TestComparison(unittest.TestCase):
    def test_pooled_recall_and_order(self):
        valid = pl.DataFrame(dict(day=[2, 1, 1, 1, 2, 2], event_id=[8, 3, 2, 4, 7, 9],
                                  is_fraud=[1, 1, 0, 0, 1, 0]))
        p = np.array([0.7, 0.8, 0.8, 0.2, 0.3, 0.5])
        score, days, ranked = evaluate(valid, p, limit=1)
        self.assertEqual(ranked.filter(pl.col("rank") == 1)["event_id"].to_list(), [2, 8])
        self.assertEqual(len(days), 2)
        self.assertEqual(score["tp"], 1)
        self.assertEqual(score["fn"], 2)
        self.assertAlmostEqual(score["recall"], 1/3)
        self.assertAlmostEqual(score["daily_recall"], 0.25)
        self.assertAlmostEqual(score["precision"], 0.5)

    def test_probability_ties(self):
        y = np.array([1, 0, 1, 0, 1])
        for p in (np.array([0.9, 0.9, 0.1, 0.2, 0.2]), np.ones(5)*0.5):
            self.assertAlmostEqual(reference_ap(y, p), average_precision_score(y, p))

    def test_day_sampling(self):
        rows = sample_indices(10)
        self.assertEqual(len(set(rows)), 10000)
        self.assertTrue(np.array_equal(rows, sample_indices(10)))
        self.assertFalse(np.array_equal(rows, sample_indices(11)))
        self.assertTrue(rows.min() >= 0 and rows.max() < 25000)
        with self.assertRaises(ValueError):
            sample_indices(161)
        with self.assertRaises(ValueError):
            metadata(None, 1, 161, train=True)
        with self.assertRaises(ValueError):
            metadata(None, 181, 200)

    def test_temporal_matrix(self):
        import tempfile
        from pathlib import Path
        from compare_fraud import Day
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            data = np.arange(25000*4, dtype=np.float32).reshape(25000, 4)
            np.save(cache / "x141.npy", data)
            np.save(cache / "y141.npy", np.zeros(25000, np.uint8))
            np.save(cache / "id141.npy", np.arange(25000, dtype=np.int32))
            part = Day(cache, 141, [3, 0])
            train_ids = metadata(cache, 141, 141, train=True)["event_id"].to_numpy()
            self.assertTrue(np.array_equal(part[:], data[train_ids][:, [3, 0]]))
            self.assertTrue(np.array_equal(part[71], data[train_ids[71], [3, 0]]))
            self.assertEqual(metadata(cache, 141, 141).height, 25000)
            Day.data = Day.active = None

    def test_bad_probabilities(self):
        with self.assertRaises(ValueError):
            evaluate(pl.DataFrame({"id": [1]}), np.array([np.nan]))


if __name__ == "__main__":
    unittest.main()
