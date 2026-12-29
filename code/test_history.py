"""Uji kasus batas dengan data buatan kecil, terpisah dari eksperimen UAS."""
import unittest

import polars as pl

from features_fraud import HISTORY, history
from verify_history import reference, sample_rows


def event(index, t, value=100, account=1, merchant=2, device=3):
    return dict(event_id=index, day=t//86400+1, second=t%86400, account_id=account,
                amount_rp=value, merchant_id=merchant, device_id=device, is_fraud=index % 2)


def at(rows, key):
    df = history(pl.DataFrame(rows))
    return df.filter(pl.col("event_id") == key).select(HISTORY).row(0, named=True)


class TestHistory(unittest.TestCase):
    def test_tied_timestamps_and_unordered_ids(self):
        rows = [event(91, 10, 400), event(4, 10, 700), event(3, 11, 220)]
        for key in (91, 4):
            r = at(rows[::-1], key)
            self.assertEqual(r["hist_no_prior"], 1)
            self.assertEqual(r["hist_new_merchant"], 1)
            self.assertEqual(r["hist_new_device"], 1)
            self.assertEqual(r["hist_count_1h"], 0)
            self.assertEqual(r["hist_amount_ratio"], 0)
        r = at(rows, 3)
        self.assertEqual(r["hist_count_1h"], 2)
        self.assertEqual(r["hist_gap_sec"], 1)
        self.assertEqual(r["hist_sum_rp_1h"], 1100)
        self.assertAlmostEqual(r["hist_amount_ratio"], 0.4)

    def test_exact_windows(self):
        t = 180*86400
        for width, suffix in [(3600, "1h"), (86400, "24h"), (604800, "7d"), (2592000, "30d")]:
            with self.subTest(suffix=suffix):
                rows = [event(1, t-width-1, 10), event(2, t-width, 20), event(3, t-1, 30),
                        event(4, t, 40), event(5, t, 50), event(6, t+1, 60)]
                r = at(rows, 4)
                self.assertEqual(r["hist_sum_rp_"+suffix], 50)
                self.assertEqual(r["hist_count_"+suffix], 2)
                self.assertEqual(r["hist_amount_ratio"], 2)
                self.assertEqual(r, reference(rows[3], rows)[0])

    def test_future_labels_and_other_accounts(self):
        past = [event(1, 10), event(2, 20, merchant=5, device=4)]
        extra = [event(3, 12, 2000, account=2, merchant=5), event(4, 21, 9000, device=4),
                 event(5, 20, 5000, merchant=5, device=4)]
        expected = at(past, 2)
        changed = [dict(r, is_fraud=1-r["is_fraud"]) for r in past + extra]
        self.assertEqual(expected, at(changed[::-1], 2))
        self.assertEqual(expected["hist_new_device"], 1)
        self.assertEqual(expected["hist_new_merchant"], 1)

    def test_observed_history_persists(self):
        for day in (160, 180):
            t = day*86400
            rows = [event(1, t-31*86400, 100), event(2, t-1, 300, device=9),
                    event(3, t, 400, merchant=6)]
            r = at(rows, 3)
            self.assertEqual(r["hist_amount_ratio"], 2)
            self.assertEqual(r["hist_count_30d"], 1)
            self.assertEqual(r["hist_new_device"], 0)
            self.assertEqual(r["hist_new_merchant"], 1)
            self.assertEqual(r["hist_gap_sec"], 1)

    def test_sampling(self):
        samples = sample_rows()
        self.assertEqual(samples, sample_rows())
        self.assertEqual(len(samples), 20)
        self.assertTrue(all(len(set(s)) == 5 and min(s) >= 0 and max(s) < 250_000 for s in samples))


if __name__ == "__main__":
    unittest.main()
