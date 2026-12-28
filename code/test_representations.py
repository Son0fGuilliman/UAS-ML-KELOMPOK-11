"""Kasus batas untuk RFM, tren, duplikat dan parameter prapemrosesan."""
import unittest
import numpy as np
import polars as pl

from segment_reduce import samples, unique_rows
from segment_variables import RFM, derive, preprocess
from segment_quality import geometry


def fixture():
    data = dict(customer_id=[1, 2, 3, 4], signup_day=[1, 540, 361, 362],
                observed_days=[540, 1, 180, 179], first_order_day=[100, None, 540, 530],
                last_order_day=[400, None, 540, 530], orders=[3, 0, 1, 1],
                paid_rp=[300000, 0, 45000, 55555], sessions=[2, 0, 1, 1],
                last_session_day=[538, None, 540, 520], reviews=[1, 0, 0, 1],
                last_review_day=[401, None, None, 532], star_sum=[4, 0, 0, 2],
                low_reviews=[0, 0, 0, 1], orders_last90=[0, 0, 1, 1],
                orders_prev90=[1, 0, 0, 0], paid_rp_last90=[0, 0, 45000, 55555],
                paid_rp_prev90=[1000, 0, 0, 0], sessions_last90=[1, 0, 1, 1],
                sessions_prev90=[1, 0, 0, 0])
    for key in ("order_days units max_order_rp categories voucher_orders discount_rp gross_rp "
                "shipping_rp night_orders active_days app_events dwell_sec carts views wishlist shares").split():
        data[key] = [2, 0, 1, 1]
    return pl.DataFrame(data)


class TestRepresentation(unittest.TestCase):
    def test_rfm_and_gaps(self):
        data, _ = derive(fixture(), 540)
        self.assertEqual(data.select(RFM).rows()[:3], [(140, 3, 300000), (541, 0, 0), (0, 1, 45000)])
        self.assertEqual(data["mean_gap_days"].to_list(), [150, None, None, None])
        self.assertEqual(data["mean_stars"].to_list(), [4, None, None, 2])
        self.assertEqual(data["no_orders"].to_list(), [0, 1, 0, 0])
        self.assertEqual(data["new_account"].to_list(), [0, 1, 0, 0])
        self.assertAlmostEqual(data["orders_30d"][0], 3*30/540)
        self.assertEqual(data["cart_view_ratio"][1], 0)

    def test_180_day_boundary(self):
        data, _ = derive(fixture(), 540)
        self.assertEqual(data["short_history"].to_list(), [0, 1, 0, 1])
        self.assertEqual(data["orders_trend"].to_list(), [-1, 0, 1, 0])

    def test_leakage(self):
        for col, val in [("future_orders", 0), ("last_order_day", 541), ("signup_day", 541)]:
            with self.assertRaises(ValueError):
                derive(fixture().with_columns(pl.lit(val).alias(col)), 540)

    def test_transform_with_frozen_statistics(self):
        frame, specs = derive(fixture(), 540)
        x, names, rules = preprocess(frame, specs)
        restored, labels, _ = preprocess(frame.slice(1), specs, frozen=rules)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(names, labels)
        self.assertTrue(np.array_equal(restored, x[1:]))
        self.assertEqual(next(r["median"] for r in rules if r["feature"] == "mean_stars"), 3)
        self.assertNotIn("customer_id", names)

    def test_sampling_and_duplicates(self):
        fit, held = samples(500000)
        self.assertEqual((len(fit), len(held)), (12000, 2000))
        self.assertFalse(len(np.intersect1d(fit, held)))
        self.assertTrue(np.array_equal(samples(500000)[0], fit))
        a = np.array([[1, 2], [1, 2], [2, 1]], dtype=np.float32)
        idx, inverse = unique_rows(a)
        self.assertTrue(np.array_equal(a[idx][inverse], a))
        self.assertEqual(len(idx), 2)

    def test_geometry_identity(self):
        a = np.random.default_rng(42).normal(size=(100, 4))
        for value in geometry(a, a).values():
            self.assertAlmostEqual(value, 1)


if __name__ == "__main__":
    unittest.main()
