"""Uji modul pemodelan. Fokus pada batas waktu, metrik dan format keluaran."""
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score

import retail_features as rf
import segment_models
from fraud_models import KEEP, Logistic, day_bootstrap, original_scale
from retail_models import Ridge, scores, wape
from segment_actions import TEMPLATES, assign
from segment_habits import N, NAMES, category_shape, habit_table, shrink, standardize
from segment_models import future_score, nearest, segment_r2, together
from segment_past import reconcile


def small_panel(seed=0):
    """Panel tiruan 60 pasangan agar uji cepat. Struktur sama dengan data dosen."""
    rng = np.random.default_rng(seed)
    n = 60
    p = types.SimpleNamespace()
    p.kategori, p.cabang, p.produk = (np.arange(n) % k for k in (6, 32, 1000))
    p.discount = rng.choice(rf.DISCOUNTS, (n, rf.WEEKS)).astype(np.float32)
    p.display = rng.integers(0, 2, (n, rf.WEEKS)).astype(np.float32)
    p.event = rng.integers(0, 2, (n, rf.WEEKS)).astype(np.float32)
    p.price = np.full((n, rf.WEEKS), 10000, np.float32)
    p.unit = rng.poisson(30, (n, rf.WEEKS)).astype(np.float32)
    p.iso = np.arange(rf.WEEKS) % 52+1
    return p


class TestRetail(unittest.TestCase):
    def setUp(self):
        self.pairs, rf.PAIRS = rf.PAIRS, 60

    def tearDown(self):
        rf.PAIRS = self.pairs

    def test_no_sales_after_origin(self):
        panel, changed = small_panel(), small_panel()
        origin = 143
        changed.unit[:, origin+1:] = 9999
        for known in (origin, 147):
            a, b = rf.History(panel, known), rf.History(changed, known)
            for h in range(1, 5):
                xa, ba = a.rows(origin+h, h)
                xb, bb = b.rows(origin+h, h)
                np.testing.assert_array_equal(xa, xb)
                np.testing.assert_array_equal(ba, bb)

    def test_past_sales_do_matter(self):
        panel, changed = small_panel(), small_panel()
        changed.unit[:, 143] += 50
        a, b = rf.History(panel, 147).rows(144, 1)[0], rf.History(changed, 147).rows(144, 1)[0]
        self.assertFalse(np.array_equal(a, b))

    def test_limits(self):
        history = rf.History(small_panel(), 147)
        with self.assertRaises(ValueError):
            history.rows(153, 5)
        with self.assertRaises(ValueError):
            history.rows(149, 1)
        with self.assertRaises(ValueError):
            rf.forecast_rows(history, 146)
        with self.assertRaises(ValueError):
            rf.training(history, 64, 148)

    def test_training_covers_each_pair_week_once(self):
        history = rf.History(small_panel(), 147)
        x, y, base = rf.training(history, 64, 71)
        self.assertEqual(len(x), 60*8)
        horizon = x[:, rf.FEATURES.index("horizon")]
        self.assertEqual(np.bincount(horizon.astype(int))[1:].tolist(), [120]*4)
        self.assertTrue((base > 0).all())
        np.testing.assert_array_equal(np.sort(y), np.sort(history.unit[:, 64:72].ravel()))

    def test_metric(self):
        actual, forecast = np.array([0., 10, 30]), np.array([2., 5, 33])
        self.assertAlmostEqual(wape(actual, forecast), 25)
        self.assertAlmostEqual(scores(actual, forecast)["bias"], 0)
        self.assertAlmostEqual(scores(actual, forecast)["mae"], 10/3)

    def test_ridge_nonnegative(self):
        history = rf.History(small_panel(), 147)
        x, y, base = rf.training(history, 64, 80)
        model = Ridge(rf.FEATURES)
        model.fit(x, y, base)
        out = model.forecast(*rf.forecast_rows(history, 147))
        self.assertEqual(out.shape, (4, 60))
        self.assertTrue(np.isfinite(out).all() and (out >= 0).all())


class TestFraud(unittest.TestCase):
    def test_prior_correction(self):
        # 10 fraud dan 990 sah. Setelah sampling sah tinggal 990 x KEEP.
        sampled = 10/(10+990*KEEP)
        self.assertAlmostEqual(original_scale(sampled), .01)
        p = np.sort(np.random.default_rng(1).random(100))
        self.assertTrue((np.diff(original_scale(p)) > 0).all())

    def test_logistic_matches_sklearn(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(4000, 5)).astype(np.float32)
        y = (rng.random(4000) < 1/(1+np.exp(-(x[:, 0]-.5*x[:, 1]-2)))).astype(np.uint8)
        x[::17, 2] = np.nan
        mine = Logistic(l2=20.0).fit(x, y, chunk=700)
        reference = LogisticRegression(alpha=20, tol=1e-10, max_iter=1000).fit(mine.transform(x), y)
        np.testing.assert_allclose(mine.beta[:-1], reference.coef_[0], atol=1e-4)
        np.testing.assert_allclose(mine.predict(x), reference.predict_proba(mine.transform(x))[:, 1], atol=1e-4)

    def test_bootstrap_uses_days(self):
        a = [dict(tp=10)]*20
        b = [dict(tp=12)]*20
        self.assertEqual(day_bootstrap(a, b), (40, 40.0, 40.0))


class TestSegments(unittest.TestCase):
    def test_r2(self):
        labels = np.repeat([0, 1], 500)
        target = np.c_[labels*4.0, np.random.default_rng(3).normal(size=1000)]
        score = segment_r2(labels, target)
        self.assertAlmostEqual(score[0], 1)
        self.assertLess(abs(score[1]), .05)

    def test_future_score_is_label_free(self):
        rng = np.random.default_rng(4)
        labels = rng.integers(0, 3, 900)
        spend, habit, use = rng.normal(size=(900, 3)), rng.normal(size=(900, 4)), rng.random(900) < .7
        spend[:, 0] += labels
        a = future_score(labels, spend, use, habit)
        b = future_score((labels+1) % 3, spend, use, habit)
        self.assertAlmostEqual(a["score"], b["score"])

    def test_together_ignores_numbers(self):
        a = np.array([0, 0, 1, 1, 2, 2])
        b = np.array([2, 2, 0, 0, 1, 1])
        self.assertEqual(together(a, b), 1)
        self.assertEqual(adjusted_rand_score(a, b), 1)
        self.assertEqual(together(np.zeros(4, int), np.array([0, 0, 1, 1])), 4/12)

    def test_nearest(self):
        x = np.array([[0., 0], [5, 5], [.2, 0]])
        self.assertEqual(nearest(x, np.array([[5., 5], [0, 0]])).tolist(), [1, 0, 1])

    def test_shrinkage(self):
        total, count = np.array([2., 0, 50]), np.array([2., 0, 100])
        value = shrink(total, count)
        mean = 52/102
        self.assertAlmostEqual(value[1], mean)
        self.assertTrue(mean < value[0] < 1)
        top, spread = category_shape(np.array([[4, 0], [0, 0], [30, 30]]), np.array([4, 0, 60]))
        self.assertGreater(top[0], top[2])
        self.assertLess(spread[0], spread[2])

    def test_standardize_frozen(self):
        x = np.random.default_rng(5).normal(size=(500, 3))
        z, params = standardize(x)
        np.testing.assert_allclose(standardize(x[:20], params)[0], z[:20])


def habit_input(orders, seed=6):
    """Tabel mentah dan hitungan pesanan tiruan untuk pelanggan 1 sampai len(orders)."""
    rng, n = np.random.default_rng(seed), len(orders)
    category = np.zeros((N, 30), np.int32)
    category[np.arange(n), rng.integers(0, 30, n)] = orders
    category[n-1] = orders[-1]//30     # Semua kategori memiliki pesanan, seperti pada data asli.
    sums = {k: np.zeros(N) for k in ("orders", "cos", "sin", "price", "units", "cod", "night", "voucher")}
    for key in sums:
        sums[key][:n] = orders*(1 if key == "orders" else rng.random(n))
    raw = pl.DataFrame({name: rng.random(n)+.1 for name in NAMES+["seconds_per_session"]
                        if name not in ("category_spread", "hour_cos", "hour_sin", "log_price", "log_units", "log_dwell")})
    return raw.with_columns(customer_id=pl.Series(range(1, n+1)), frequency=pl.Series(orders),
                            session_count=pl.Series(orders+1), review_count=pl.Series(orders)), (category, sums)


class TestFrozenModel(unittest.TestCase):
    def test_same_customer_same_features(self):
        """Pelanggan yang datanya tetap harus bernilai sama walau populasi di sekitarnya berubah."""
        orders = np.array([0, 1, 4, 9, 20, 3, 60])
        raw, (category, sums) = habit_input(orders)
        first, population = habit_table(raw, (category, sums))
        shifted = {k: v.copy() for k, v in sums.items()}
        shifted["voucher"][3:6] = sums["orders"][3:6]
        shifted["price"][3:6] *= 3
        moved = category.copy()
        moved[3:6] = np.roll(category[3:6], 1, axis=1)
        frozen, _ = habit_table(raw, (moved, shifted), population)
        fresh, _ = habit_table(raw, (moved, shifted))
        np.testing.assert_allclose(frozen[:3], first[:3])
        self.assertFalse(np.allclose(fresh[:3], first[:3]))


class TestSelection(unittest.TestCase):
    def setUp(self):
        self.past = pl.DataFrame(dict(customer_id=[1, 2], orders=[3, 0], paid_rp=[30, 0], order_days=[2, 0],
                                      sessions=[5, 1]))
        self.future = pl.DataFrame(dict(customer_id=[1, 2], orders=[1, 2], paid_rp=[10, 9], order_days=[1, 2]))
        self.later = pl.DataFrame(dict(customer_id=[1, 2, 3], orders=[4, 2, 7], paid_rp=[40, 9, 70],
                                       order_days=[3, 2, 6], sessions=[6, 4, 9], orders_last90=[1, 2, 7],
                                       paid_rp_last90=[10, 9, 70], sessions_last90=[1, 3, 9]))

    def test_reconcile(self):
        reconcile(self.past, self.future, self.later)
        for column in ("orders", "paid_rp", "order_days", "sessions"):
            with self.assertRaises(ValueError):
                reconcile(self.past, self.future, self.later.with_columns(pl.col(column)+1))

    def test_evaluation_is_read_after_lock(self):
        """Pemilihan tidak boleh membuka bulan 19-21 atau tabel evaluasi 541-630."""
        class Stop(Exception):
            pass
        months, paths = [], []

        def counts(source, first, last):
            months.append((first, last))
            return np.zeros((1, 1)), {}

        def parquet(path, **_):
            paths.append(Path(path).name)
            return pl.DataFrame(dict(customer_id=[1]))

        with tempfile.TemporaryDirectory() as folder, mock.patch.multiple(
                segment_models, order_counts=counts, read_json=lambda _: dict(passed=True),
                habit_table=lambda *_: (np.zeros((1, len(NAMES))), None), standardize=lambda x, *_: (x, None),
                choose=mock.Mock(side_effect=Stop)), mock.patch.object(segment_models.pl, "read_parquet", parquet):
            with self.assertRaises(Stop):
                segment_models.run(Path(folder), Path("x.zip"), Path(folder)/"out")
        self.assertEqual(max(last for _, last in months), 18)
        self.assertEqual(paths, ["raw.parquet"])


class SegmentActions(unittest.TestCase):
    def test_names_follow_centers_not_numbers(self):
        """Mengacak nomor segmen tidak boleh mengubah nama yang diterima tiap pusat."""
        features = sorted({f for _, signs, *_ in TEMPLATES for f in signs if f != "no_orders"})
        order = np.random.default_rng(3).permutation(len(TEMPLATES))
        rows = [{f: 2.0*TEMPLATES[t][1].get(f, 0) for f in features} | {"cluster": i} for i, t in enumerate(order)]
        profile = pl.DataFrame(dict(cluster=range(len(order)), no_orders=[
            float("no_orders" in TEMPLATES[t][1]) for t in order]))
        named = assign(pl.DataFrame(rows), profile)
        self.assertEqual([named[i][0] for i in range(len(order))], [TEMPLATES[t][0] for t in order])

    def test_unknown_segments_stop_the_run(self):
        features = {f for _, signs, *_ in TEMPLATES for f in signs if f != "no_orders"}
        flat = pl.DataFrame([{f: 0.0 for f in features} | {"cluster": i} for i in range(len(TEMPLATES))])
        profile = pl.DataFrame(dict(cluster=range(len(TEMPLATES)), no_orders=[0.0]*len(TEMPLATES)))
        with self.assertRaises(ValueError):
            assign(flat, profile)


if __name__ == "__main__":
    unittest.main()
