"""Tugas 3. Fitur kebiasaan belanja per pelanggan sebagai pelengkap agregat tahap 4 dan 5.

Fitur Habibie merangkum intensitas. Modul ini menambah pilihan kategori, jam belanja, tingkat
harga dan cara bayar. Proporsi dari sedikit pesanan ditarik ke rerata populasi agar pelanggan
dengan dua pesanan tidak terlihat ekstrem.
"""
import io
import zipfile

import numpy as np
import polars as pl

from checks import require

ID, N = "customer_id", 500000
PRIOR = 5.0     # Setara lima pesanan (atau sesi, ulasan) dengan perilaku rata-rata.

# orders_trend sengaja tidak dipakai. segment_models menguji akibatnya pada data sebelum hari 540.
ACTIVITY = ["recency", "orders_30d", "spend_30d", "buy_day_share",
            "app_recency", "sessions_30d", "age_days"]
HABITS = ["top_category_share", "category_spread", "hour_cos", "hour_sin", "night_share",
          "log_price", "log_units", "voucher_share", "discount_share", "cod_share",
          "cart_view_ratio", "wishlist_view_ratio", "share_view_ratio", "log_dwell",
          "mean_stars", "review_rate"]
NAMES = ACTIVITY+HABITS
SOURCES = dict(transactions=ACTIVITY[:4]+HABITS[:10], browsing_history=ACTIVITY[4:6]+HABITS[10:14],
               customer_reviews=HABITS[14:], customers=["age_days"])
# Kebiasaan yang diukur ulang pada hari 541-630 untuk pelanggan dengan minimal tiga pesanan.
FUTURE_HABITS = ["voucher_share", "log_price", "hour_cos", "top_category_share"]


def order_counts(source, first_month, last_month):
    """Hitungan per pelanggan dari pesanan bulan tertentu. Indeks larik adalah customer_id - 1."""
    category = np.zeros((N, 30), np.int32)
    sums = {k: np.zeros(N) for k in ("orders", "cos", "sin", "price", "units", "cod", "night", "voucher")}
    with zipfile.ZipFile(source) as archive:
        names = {n.split("Segmentasi_Mahasiswa/", 1)[-1]: n for n in archive.namelist()}

        def read(name, columns):
            return pl.read_parquet(io.BytesIO(archive.read(names[name])), columns=columns)

        products = read("products.parquet", ["product_id", "category_id", "list_price_rp"])
        for month in range(first_month, last_month+1):
            d = read(f"transactions/part-{month:03}.parquet",
                     [ID, "product_id", "hour", "quantity", "voucher_id", "payment_method"]).join(
                products, on="product_id", how="left", validate="m:1", maintain_order="left")
            require(not d["category_id"].null_count(), "Produk tidak dikenal")
            who = d[ID].to_numpy().astype(np.int64)-1
            require(who.min() >= 0 and who.max() < N, "ID pelanggan di luar daftar")
            category += np.bincount(who*30+d["category_id"].to_numpy()-1, minlength=N*30).reshape(N, 30)
            angle = 2*np.pi*d["hour"].to_numpy()/24
            values = dict(orders=np.ones(len(d)), cos=np.cos(angle), sin=np.sin(angle),
                          price=np.log(d["list_price_rp"].to_numpy()), units=np.log(d["quantity"].to_numpy()),
                          cod=d["payment_method"].to_numpy() == 4, night=d["hour"].to_numpy() < 6,
                          voucher=d["voucher_id"].to_numpy() > 0)
            for key, value in values.items():
                sums[key] += np.bincount(who, weights=value.astype(np.float64), minlength=N)
    require((category.sum(1) == sums["orders"]).all(), "Hitungan kategori tidak sama dengan pesanan")
    return category, sums


def shrink(total, count, prior=PRIOR, mean=None):
    """(jumlah + prior x rerata populasi) / (hitungan + prior)."""
    mean = total.sum()/count.sum() if mean is None else mean
    return (total+prior*mean)/(count+prior)


def category_shape(category, orders, share=None):
    """Porsi kategori favorit dan sebaran kategori setelah penghalusan ke pangsa populasi."""
    share = category.sum(0)/category.sum() if share is None else share
    smooth = (category+PRIOR*share)/(orders[:, None]+PRIOR)
    return smooth.max(1), -(smooth*np.log(smooth)).sum(1)


def habit_table(raw, counts, frozen=None):
    """Gabungkan tabel mentah tahap 5 dengan kebiasaan. Baris mengikuti urutan ID pada `raw`.

    Hasil kedua memuat rerata populasi untuk penghalusan. Berikan kembali lewat `frozen` agar
    snapshot lain dihaluskan dengan populasi yang sama.
    """
    category, sums = counts
    at = raw[ID].to_numpy()-1
    category, s = category[at], {k: v[at] for k, v in sums.items()}
    orders = s["orders"]
    require(np.array_equal(orders, raw["frequency"].to_numpy()), "Jumlah pesanan berbeda dari tahap 5")
    share = category.sum(0)/category.sum() if frozen is None else frozen["share"]
    means = {} if frozen is None else frozen["means"]
    top, spread = category_shape(category, orders, share)
    sessions, reviews = raw["session_count"].to_numpy(), raw["review_count"].to_numpy()

    def pull(name, total, count):
        if frozen is None:
            means[name] = float(total.sum()/count.sum())
        return shrink(total, count, mean=means[name])

    def ratio(name, count):
        return pull(name, raw[name].fill_null(0).to_numpy()*count, count)

    columns = {name: np.log1p(raw[name].to_numpy()) for name in ACTIVITY}
    columns.update(
        top_category_share=top, category_spread=spread, hour_cos=pull("hour_cos", s["cos"], orders),
        hour_sin=pull("hour_sin", s["sin"], orders), night_share=pull("night_share", s["night"], orders),
        log_price=pull("log_price", s["price"], orders), log_units=pull("log_units", s["units"], orders),
        voucher_share=pull("voucher_share", s["voucher"], orders), discount_share=ratio("discount_share", orders),
        cod_share=pull("cod_share", s["cod"], orders), cart_view_ratio=ratio("cart_view_ratio", sessions),
        wishlist_view_ratio=ratio("wishlist_view_ratio", sessions),
        share_view_ratio=ratio("share_view_ratio", sessions),
        log_dwell=np.log(ratio("seconds_per_session", sessions)),
        mean_stars=ratio("mean_stars", reviews), review_rate=ratio("review_rate", orders))
    x = np.column_stack([columns[name] for name in NAMES]).astype(np.float64)
    require(np.isfinite(x).all(), "Fitur kebiasaan tidak lengkap")
    return x, dict(share=share, means=means)


def standardize(x, frozen=None):
    """Batasi ekor pada persentil 0,5 dan 99,5, lalu pusatkan dan skalakan."""
    if frozen is None:
        low, high = np.quantile(x, [.005, .995], axis=0)
        clipped = np.clip(x, low, high)
        frozen = dict(low=low, high=high, mean=clipped.mean(0), scale=clipped.std(0))
        require((frozen["scale"] > 1e-9).all(), "Ada fitur kebiasaan yang konstan")
    z = (np.clip(x, frozen["low"], frozen["high"])-frozen["mean"])/frozen["scale"]
    return z.astype(np.float32), frozen


def future_habits(counts, ids):
    """Kebiasaan pada jendela sesudah batas waktu. Hanya untuk penilaian, tidak pernah menjadi masukan."""
    category, sums = counts
    at = ids-1
    orders = sums["orders"][at]
    use = orders >= 3
    n = np.maximum(orders, 1)
    return use, dict(voucher_share=sums["voucher"][at]/n, log_price=sums["price"][at]/n,
                     hour_cos=sums["cos"][at]/n, top_category_share=category[at].max(1)/n)
