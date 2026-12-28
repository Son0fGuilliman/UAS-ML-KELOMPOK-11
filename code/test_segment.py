"""Uji kunci dan batas waktu. Data kecil ini hanya untuk pengujian kode."""
import tempfile
import unittest
from pathlib import Path

import polars as pl

from features_segment import build_features, join_customer, monthly_app, monthly_orders
from segment_checks import Ledger, check_reviews, check_sessions, valid_activity


def customers():
    return pl.DataFrame({"customer_id": [5, 10, 20, 40], "signup_day": [1, 540, 541, 620]})


def orders():
    return pl.DataFrame(dict(customer_id=[5, 5, 5, 5, 5, 5, 20], order_id=list(range(1, 8)),
                             day=[360, 361, 450, 451, 540, 541, 542],
                             category_id=[1, 2, 1, 2, 30, 3, 1], quantity=[1]*7,
                             paid_rp=[100, 20, 20, 20, 20, 300, 900], gross_rp=[100]*7,
                             discount_rp=[0]*7, shipping_rp=[0]*7, voucher_id=[0]*7, hour=[0]*7))


def app():
    return pl.DataFrame(dict(customer_id=[5, 5, 10, 20], session_id=[1, 1, 2, 3], product_id=[1]*4,
                             day=[539, 539, 540, 541], hour=[9]*4, dwell_sec=[5]*4,
                             event_type=[1, 3, 1, 2]))


def reviews():
    return pl.DataFrame(dict(customer_id=[5, 5], order_id=[4, 5], stars=[4, 1], review_day=[452, 541]))


class TestSegment(unittest.TestCase):
    def test_cutoff_and_future(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for m in range(1, 22):
                interval = pl.col("day").is_between(30*m-29, 30*m)
                monthly_orders(orders().filter(interval)).write_parquet(folder / f"orders_{m}.parquet")
                monthly_app(app().filter(interval)).write_parquet(folder / f"app_{m}.parquet")
            early, totals = build_features(540, customers(), folder, reviews())
            self.assertEqual(early["customer_id"].to_list(), [5, 10])
            self.assertEqual(totals["paid_rp"], 180)
            self.assertEqual(totals["reviews"], 1)
            self.assertEqual(early["categories"].to_list(), [3, 0])
            self.assertEqual(early["observed_days"].to_list(), [540, 1])
            self.assertEqual(early["orders_last90"].to_list(), [2, 0])
            self.assertEqual(early["orders_prev90"].to_list(), [2, 0])
            self.assertEqual(early["sessions"].to_list(), [1, 1])
            self.assertEqual(early["app_events"].to_list(), [2, 1])
            self.assertIsNone(early["first_order_day"][1])
            late, _ = build_features(630, customers(), folder, reviews())
            self.assertEqual(late["orders"].to_list(), [6, 0, 1, 0])
            self.assertEqual(late["reviews"].to_list(), [2, 0, 0, 0])
            self.assertEqual(late["paid_rp_last90"].to_list(), [300, 0, 900, 0])
            # Perubahan setelah hari 540 tidak boleh mengubah ringkasan awal.
            monthly_orders(orders().filter(pl.col("day") > 540).with_columns(
                pl.lit(99999, dtype=pl.Int64).alias("paid_rp"))).write_parquet(folder / "orders_19.parquet")
            again, _ = build_features(540, customers(), folder, reviews().head(1))
            self.assertTrue(early.equals(again))

    def test_duplicate_and_unknown(self):
        for ids in ([5, 5], [5, 999]):
            with self.assertRaises(ValueError):
                join_customer(customers(), [pl.DataFrame(dict(customer_id=ids, orders=[2, 3]))])

    def test_wrong_owner_and_lag(self):
        self.assertEqual(check_reviews(orders(), reviews()), (2, 1))
        for col, value in [("customer_id", 10), ("review_day", 630)]:
            with self.assertRaises(ValueError):
                check_reviews(orders(), reviews().with_columns(pl.lit(value, dtype=pl.Int64).alias(col)))

    def test_sessions(self):
        self.assertEqual(check_sessions(app(), 0).sum(), 3)
        with self.assertRaises(ValueError):
            check_sessions(app().with_columns(pl.Series("session_id", [1, 1, 1, 3])), 0)
        with self.assertRaises(ValueError):
            valid_activity(app().with_columns(pl.lit(1).alias("day")), customers(), 1, 30)

    def test_swapped_totals(self):
        ledger = Ledger(customers())
        ledger.add("orders", pl.Series([5, 5, 10]))
        swapped = customers().with_columns(pl.Series("orders", [1, 2, 0, 0]))
        with self.assertRaises(ValueError):
            ledger.verify(swapped, ["orders"], "uji", {"orders": 3})


if __name__ == "__main__":
    unittest.main()
