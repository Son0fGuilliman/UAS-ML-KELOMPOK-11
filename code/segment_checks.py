"""Pemeriksaan kunci, rentang waktu dan rekonsiliasi independen per pelanggan."""
import numpy as np
import polars as pl

from checks import require

ID = "customer_id"
MEASURES = ["orders", "paid_rp", "order_days", "app_events", "sessions", "reviews"]


def unique(frame, col):
    require(frame[col].null_count() == 0 and frame[col].n_unique() == len(frame),
            f"{col} kosong atau berulang")


def valid_activity(frame, customers, lo, hi):
    require(not sum(frame.null_count().row(0)), "Null pada aktivitas")
    require(lo <= frame["day"].min() <= frame["day"].max() <= hi, "Hari di luar bulan")
    require(frame["hour"].min() >= 0 and frame["hour"].max() < 24, "Jam tidak valid")
    signup = frame.select(ID).join(customers, on=ID, how="left", maintain_order="left",
                                   validate="m:1")["signup_day"]
    require(not signup.null_count() and (frame["day"] >= signup).all(),
            "Pelanggan tidak dikenal atau aktivitas sebelum pendaftaran")


def check_sessions(app, previous):
    s = app["session_id"]
    require(s.is_sorted() and s.min() > previous, "Sesi tidak urut atau melintasi berkas")
    starts = (s != s.shift(1)).fill_null(True)
    for key in [ID, "product_id", "day", "hour"]:
        changed = (app[key] != app[key].shift(1)).fill_null(False)
        require(not (changed & ~starts).any(), f"Satu sesi memiliki lebih dari satu {key}")
    require(not (s == s.shift(3)).fill_null(False).any(), "Sesi lebih dari tiga event")
    require(app["event_type"].min() >= 1 and app["event_type"].max() <= 4, "Kode event salah")
    return starts


def check_orders(orders, products, vouchers, previous):
    oid = orders["order_id"]
    require(oid.is_sorted() and oid.min() > previous, "Urutan/rentang ID pesanan bermasalah")
    unique(orders, "order_id")
    require(orders["quantity"].min() > 0 and orders["shipping_rp"].min() >= 0, "Nilai pesanan salah")
    d = orders.join(products, on="product_id", how="left", validate="m:1", maintain_order="left")
    require(not d["list_price_rp"].null_count(), "Produk tidak dikenal")
    d = d.with_columns((pl.col("list_price_rp").cast(pl.Int64)*pl.col("quantity")).alias("gross_rp"))
    require((d["gross_rp"] - d["discount_rp"] + d["shipping_rp"]).equals(d["paid_rp"].cast(pl.Int64)),
            "paid_rp berbeda dari subtotal dikurangi diskon ditambah ongkir")
    require((d.filter(pl.col("voucher_id") == 0)["discount_rp"] == 0).all(),
            "Diskon tanpa voucher")
    used = d.filter(pl.col("voucher_id") != 0).join(vouchers, on="voucher_id", how="left",
                                                  validate="m:1", suffix="_voucher")
    require(not used["start_day"].null_count(), "Kode voucher tidak dikenal")
    ok = used.select(((pl.col("category_id") == pl.col("category_id_voucher")) &
                      (pl.col("day") >= pl.col("start_day")) & (pl.col("day") <= pl.col("end_day")) &
                      (pl.col("gross_rp") >= pl.col("min_basket_rp")) &
                      (pl.col("discount_rp") == pl.min_horizontal(
                          pl.col("gross_rp")*pl.col("discount_pct")//100, pl.col("cap_rp")))).all()).item()
    require(ok, "Kategori, tanggal, minimum atau nominal voucher tidak sesuai")
    return d


def check_reviews(orders, reviews):
    sub = reviews.filter(pl.col("order_id").is_between(orders["order_id"].min(), orders["order_id"].max()))
    matched = sub.join(orders.select("order_id", ID, "day"), on=["order_id", ID], how="left",
                       validate="1:1")
    require(not matched["day"].null_count(), "Order atau pemilik ulasan tidak sesuai")
    lag = matched["review_day"]-matched["day"]
    require(lag.is_between(1, 14).all(), "Jeda ulasan di luar rentang 1 sampai 14 hari")
    return matched.height, int(((matched["day"] <= 540) & (matched["review_day"] > 540)).sum())


class Ledger:
    """Hitung dari kolom mentah memakai indeks ID terurut, tanpa group_by maupun join."""
    def __init__(self, base):
        self.ids = base[ID].to_numpy()
        self.values = {c: np.zeros(len(base), dtype=np.int64) for c in MEASURES}

    def add(self, name, ids, value=1):
        keys = ids.to_numpy()
        pos = np.searchsorted(self.ids, keys)
        require(np.all(pos < len(self.ids)) and np.array_equal(self.ids[pos], keys),
                f"ID tidak dikenal pada {name}")
        np.add.at(self.values[name], pos, value)

    def verify(self, frame, measures, period, aggregates):
        unique(frame, ID)
        idx = np.searchsorted(self.ids, frame[ID].to_numpy())
        require(np.array_equal(self.ids[idx], frame[ID].to_numpy()), "ID tidak cocok")
        records = []
        for col in measures:
            expected = self.values[col][idx]
            observed = frame[col].to_numpy()
            differences = int(np.count_nonzero(expected != observed))
            require(not differences, f"{period}/{col} tidak cocok untuk {differences} pelanggan")
            before, after = int(expected.sum()), int(observed.sum(dtype=np.int64))
            require(before == aggregates[col] == after, f"Total {period}/{col} tidak cocok")
            records.append(dict(period=period, metric=col, raw=before, aggregated=aggregates[col],
                                joined=after, difference=after-before, mismatched_customers=differences))
        return records
