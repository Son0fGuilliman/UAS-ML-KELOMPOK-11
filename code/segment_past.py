"""Tugas 3. Snapshot hari 1-450 dan hasil hari 451-540 untuk memilih konfigurasi segmentasi.

Dengan snapshot ini representasi, algoritme dan jumlah segmen dipilih tanpa membaca hari 541-630.
Agregasi memakai fungsi tahap 4 apa adanya, lalu dicocokkan per pelanggan dengan tabel hari 540.
"""
import io
import tempfile
import time
import zipfile
from pathlib import Path

import polars as pl

from checks import require
from features_segment import build_features, join_customer, monthly_app, monthly_orders, reduce_months, save
from segment_checks import ID, check_orders, valid_activity

PAST, NEXT = 450, 540
OUTCOMES = ["orders", "paid_rp", "order_days"]


def reconcile(past, future, later):
    """Hari 1-450 ditambah 451-540 harus sama dengan tabel hari 540, pelanggan demi pelanggan."""
    later = past.select(ID).join(later, on=ID, how="left", validate="1:1", maintain_order="left")
    require(past[ID].equals(future[ID]), "Kohor pemilihan berubah")
    for c in OUTCOMES:
        require((past[c]+future[c]).equals(later[c], null_equal=False), f"Rekonsiliasi {c} hari 540 gagal")
    for c in ("orders", "paid_rp"):
        require(future[c].equals(later[c+"_last90"]), f"Jendela 451-540 berbeda untuk {c}")
    require((past["sessions"]+later["sessions_last90"]).equals(later["sessions"]), "Rekonsiliasi sesi gagal")


def build(source, later_path, out):
    """Simpan customers_450 dan evaluation_451_540. `later_path` adalah customers_540 tahap 4."""
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as folder, zipfile.ZipFile(source) as archive:
        tmp = Path(folder)
        names = {n.split("Segmentasi_Mahasiswa/", 1)[-1]: n for n in archive.namelist()}

        def read(name):
            return pl.read_parquet(io.BytesIO(archive.read(names[name+".parquet"])))

        customers = read("customers").select(ID, "signup_day").sort(ID)
        products = read("products").select("product_id", "category_id", "list_price_rp")
        vouchers, previous = read("vouchers"), 0
        for month in range(1, NEXT//30+1):
            low, high = 30*month-29, 30*month
            orders = read(f"transactions/part-{month:03}")
            valid_activity(orders, customers, low, high)
            monthly_orders(check_orders(orders, products, vouchers, previous)).write_parquet(tmp/f"orders_{month}.parquet")
            previous = orders["order_id"].max()
            if high <= PAST:
                app = read(f"browsing_history/part-{month:03}")
                valid_activity(app, customers, low, high)
                monthly_app(app).write_parquet(tmp/f"app_{month}.parquet")
        past, _ = build_features(PAST, customers, tmp, read("customer_reviews"))
        cohort = past.select(ID)
        future = reduce_months(tmp, "orders", PAST//30+1, NEXT//30).select(ID, *OUTCOMES)
        future = join_customer(cohort, [future.join(cohort, on=ID, how="semi")])
    reconcile(past, future, pl.read_parquet(later_path))
    save(past, out/f"customers_{PAST}.parquet")
    save(future.rename({c: "future_"+c for c in OUTCOMES}), out/"evaluation_451_540.parquet")
    print("Snapshot hari", PAST, past.height, "pelanggan", round(time.perf_counter()-started, 1), "detik", flush=True)
    return past, future
