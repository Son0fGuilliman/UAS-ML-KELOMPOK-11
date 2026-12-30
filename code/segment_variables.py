"""Fitur RFM dan perilaku. Satu tabel agregat pada satu batas pengamatan."""
import numpy as np
import polars as pl
from sklearn.preprocessing import StandardScaler

from checks import require

ID = "customer_id"
RFM = ["recency", "frequency", "monetary"]
ORD, APP, REV, ACC = "transactions", "browsing_history", "customer_reviews", "customers"
LOG = "log1p"
CAP = "p99.5 + log1p"
RAW = "langsung"
MED = "median nilai teramati"
NEVER = "cutoff + 1"


def ratio(num, den, empty=0):
    return pl.when(den > 0).then(num / den).otherwise(empty)


def trend(key, age):
    recent, before = pl.col(key+"_last90"), pl.col(key+"_prev90")
    return pl.when(age >= 180).then(ratio(recent-before, recent+before)).otherwise(0)


def derive(data, cutoff):
    """Buat fitur terdefinisi. Nilai kosong untuk median diisi saat fit."""
    require(cutoff in (450, 540, 630), "Cutoff tidak didukung")
    require(not any(c.startswith("future_") for c in data.columns), "Ada kolom evaluasi")
    require(data[ID].n_unique() == data.height and not data[ID].null_count(), "Kunci salah")
    require(data["signup_day"].is_between(1, cutoff).all() and
            (data["observed_days"] == cutoff+1-data["signup_day"]).all(), "Umur tidak cocok")
    for field, count in [("first_order_day", "orders"), ("last_order_day", "orders"),
                         ("last_session_day", "sessions"), ("last_review_day", "reviews")]:
        require(data[field].is_null().equals(data[count] == 0), f"Tanggal kosong {field}")
        require(not ((data[field] > cutoff) | (data[field] < data["signup_day"])).fill_null(False).any(),
                f"Di luar periode {field}")
    c = pl.col
    orders, paid, age = c("orders"), c("paid_rp"), c("observed_days")
    sessions, reviews = c("sessions"), c("reviews")
    specs, expressions = [], []

    def add(name, expr, source, desc, transform=RAW, fill="0"):
        expressions.append(expr.alias(name))
        specs.append(dict(feature=name, source=source, definition=desc, empty=fill, transform=transform))

    def gap(key):
        return (cutoff-c(key)).fill_null(cutoff+1).cast(pl.Int32)

    add("recency", gap("last_order_day"), ORD, "Hari sejak pembelian terakhir", LOG, NEVER)
    add("frequency", orders, ORD, "Jumlah pesanan", CAP)
    add("monetary", paid, ORD, "Total pembayaran termasuk ongkir (Rp)", CAP)
    add("no_orders", (orders == 0).cast(pl.Int8), ORD, "1 bila tanpa pesanan", RAW, "1")
    add("no_sessions", (sessions == 0).cast(pl.Int8), APP, "1 bila tanpa sesi", RAW, "1")
    add("no_reviews", (reviews == 0).cast(pl.Int8), REV, "1 bila tanpa ulasan", RAW, "1")
    add("new_account", (age <= 30).cast(pl.Int8), ACC, "1 bila usia pengamatan maksimal 30 hari", RAW, "wajib ada")
    add("short_history", (age < 180).cast(pl.Int8), ACC, "1 bila dua jendela 90 hari belum lengkap", RAW, "wajib ada")
    add("age_days", age, ACC, "Lama teramati termasuk hari daftar", LOG, "wajib ada")
    add("orders_30d", ratio(30*orders, age), ORD, "Pesanan per 30 hari teramati", CAP)
    add("spend_30d", ratio(30*paid, age), ORD, "Pembayaran per 30 hari teramati (Rp)", CAP)
    add("buy_day_share", ratio(c("order_days"), age), ORD, "Hari pembelian dibagi hari teramati", CAP)
    add("avg_bill", ratio(paid, orders), ORD, "Pembayaran rata-rata per pesanan (Rp)", CAP)
    add("max_bill", c("max_order_rp"), ORD, "Pembayaran terbesar satu pesanan (Rp)", CAP)
    add("avg_units", ratio(c("units"), orders), ORD, "Unit per pesanan", CAP)
    add("category_count", c("categories"), ORD+" + products", "Kategori berbeda yang dibeli", LOG)
    add("voucher_share", ratio(c("voucher_orders"), orders), ORD, "Proporsi pesanan memakai voucher")
    add("discount_share", ratio(c("discount_rp"), c("gross_rp")), ORD, "Diskon dibagi subtotal produk")
    add("shipping_share", ratio(c("shipping_rp"), paid), ORD, "Ongkir dibagi pembayaran")
    add("night_share", ratio(c("night_orders"), orders), ORD, "Proporsi pesanan pukul 00.00–05.59")
    add("mean_gap_days", ratio(c("last_order_day")-c("first_order_day"), orders-1, None),
        ORD, "Rentang hari pembelian dibagi jumlah pesanan dikurangi satu", CAP, MED)
    add("orders_trend", trend("orders", age), ORD, "Perubahan relatif jumlah pesanan dua jendela", RAW)
    add("spend_trend", trend("paid_rp", age), ORD, "Perubahan relatif pembayaran dua jendela", RAW)
    add("app_recency", gap("last_session_day"), APP, "Hari sejak sesi terakhir", LOG, NEVER)
    add("session_count", sessions, APP, "Jumlah sesi unik", CAP)
    add("sessions_30d", ratio(30*sessions, age), APP, "Sesi per 30 hari teramati", CAP)
    add("active_day_share", ratio(c("active_days"), age), APP, "Hari aktif dibagi hari teramati", CAP)
    add("events_per_session", ratio(c("app_events"), sessions), APP, "Jumlah interaksi per sesi")
    add("seconds_per_session", ratio(c("dwell_sec"), sessions), APP, "Rata-rata detik interaksi per sesi", CAP)
    add("cart_view_ratio", ratio(c("carts"), c("views")), APP, "Tambah ke keranjang per tampilan")
    add("wishlist_view_ratio", ratio(c("wishlist"), c("views")), APP, "Simpan ke daftar keinginan per tampilan")
    add("share_view_ratio", ratio(c("shares"), c("views")), APP, "Bagikan produk per tampilan")
    add("sessions_trend", trend("sessions", age), APP, "Perubahan relatif jumlah sesi dua jendela")
    add("review_count", reviews, REV, "Jumlah ulasan masuk", CAP)
    add("mean_stars", ratio(c("star_sum"), reviews, None), REV, "Rata-rata bintang dari ulasan teramati", RAW, MED)
    add("low_star_share", ratio(c("low_reviews"), reviews), REV, "Proporsi ulasan berbintang 1 atau 2")
    add("review_rate", ratio(reviews, orders), REV+" + transactions", "Proporsi pesanan dengan ulasan teramati")
    add("review_recency", gap("last_review_day"), REV, "Hari sejak ulasan terakhir masuk", LOG, NEVER)
    return data.select(ID, *expressions), specs


def preprocess(raw, specs, frozen=None):
    """Fit pada satu snapshot. Untuk transformasi ulang, pakai kembali parameter frozen."""
    x = raw.select([r["feature"] for r in specs]).to_numpy(order="c").astype(np.float64)
    records, keep = [], []
    for j, spec in enumerate(specs):
        r = dict(spec)
        col = x[:, j]
        missing = np.isnan(col)
        r["imputed"] = int(missing.sum())
        if spec["empty"] == MED:
            median = float(np.nanmedian(col)) if frozen is None else frozen[j]["median"]
            r["median"] = median
            col[missing] = median
        else:
            require(not missing.any(), f"Nilai kosong pada {spec['feature']}")
            r["median"] = None
        r["cap"] = None
        r["clipped"] = 0
        if spec["transform"] == CAP:
            cap = float(np.quantile(col, .995)) if frozen is None else frozen[j]["cap"]
            r.update(cap=cap, clipped=int((col > cap).sum()))
            np.minimum(col, cap, out=col)
        if spec["transform"] != RAW:
            require(col.min() >= 0, "log1p hanya untuk fitur nonnegatif")
            np.log1p(col, out=col)
        records.append(r)
    require(np.isfinite(x).all(), "Transformasi menghasilkan NaN atau infinity")
    if frozen is None:
        scaler = StandardScaler(copy=False)
        x = scaler.fit_transform(x)
        corr = np.clip(x.T @ x / len(x), -1, 1)
        for j, r in enumerate(records):
            peer = max(keep, key=lambda k: abs(corr[j, k]), default=None)
            value = float(corr[j, peer]) if peer is not None else 0.
            state = "constant" if scaler.var_[j] <= 1e-12 else "correlated" if abs(value) >= .98 else "keep"
            require(j >= 3 or state == "keep", "RFM konstan atau nyaris kembar")
            if state == "keep":
                keep.append(j)
            r.update(mean=float(scaler.mean_[j]), scale=float(scaler.scale_[j]), state=state,
                     closest=records[peer]["feature"] if peer is not None else "", correlation=value)
    else:
        require([s["feature"] for s in specs] == [s["feature"] for s in frozen], "Urutan fitur berubah")
        x -= np.array([s["mean"] for s in frozen])
        x /= np.array([s["scale"] for s in frozen])
        keep = [j for j, r in enumerate(frozen) if r["state"] == "keep"]
        records = frozen
    names = [records[j]["feature"] for j in keep]
    return np.ascontiguousarray(x[:, keep], dtype=np.float32), names, records
