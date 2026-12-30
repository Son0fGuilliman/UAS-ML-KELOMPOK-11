"""Tahap 4. Agregasi marketplace dari ZIP resmi atau folder hasil ekstrak."""
import json
import platform
import tempfile
import time
import zipfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import polars as pl
import psutil
import pyarrow
import pyarrow.parquet as pq

from checks import require
from segment_checks import (ID, MEASURES, Ledger, check_orders, check_reviews, check_sessions,
                            unique, valid_activity)

DAYS = ("first_order_day", "last_order_day", "last_session_day", "last_review_day")


def count_if(expr):
    return expr.cast(pl.Int32).sum()


def monthly_orders(frame):
    category = pl.lit(2, dtype=pl.Int64).pow(pl.col("category_id")-1).cast(pl.UInt32)
    return frame.group_by(ID).agg(
        pl.len().cast(pl.Int32).alias("orders"),
        pl.col("day").n_unique().cast(pl.Int32).alias("order_days"),
        pl.col("day").min().alias("first_order_day"),
        pl.col("day").max().alias("last_order_day"),
        pl.col("quantity").cast(pl.Int32).sum().alias("units"),
        pl.col("paid_rp", "gross_rp", "discount_rp", "shipping_rp").cast(pl.Int64).sum(),
        pl.col("paid_rp").max().alias("max_order_rp"),
        count_if(pl.col("voucher_id") != 0).alias("voucher_orders"),
        count_if(pl.col("hour") < 6).alias("night_orders"),
        category.bitwise_or().alias("category_mask"))


def monthly_app(frame):
    return frame.group_by(ID).agg(
        pl.len().cast(pl.Int32).alias("app_events"),
        pl.col("session_id").n_unique().cast(pl.Int32).alias("sessions"),
        pl.col("day").n_unique().cast(pl.Int32).alias("active_days"),
        pl.col("day").max().alias("last_session_day"),
        pl.col("dwell_sec").cast(pl.Int64).sum(),
        *[count_if(pl.col("event_type") == i).alias(name)
          for i, name in enumerate(("views", "wishlist", "carts", "shares"), 1)])


def review_summary(reviews, cutoff):
    return reviews.filter(pl.col("review_day") <= cutoff).group_by(ID).agg(
        pl.len().cast(pl.Int32).alias("reviews"),
        pl.col("stars").cast(pl.Int32).sum().alias("star_sum"),
        count_if(pl.col("stars") <= 2).alias("low_reviews"),
        pl.col("review_day").max().alias("last_review_day"))


def reduce_months(tmp, kind, start, end):
    # Setiap partisi mencakup tepat 30 hari yang tidak beririsan.
    paths = [tmp / f"{kind}_{m}.parquet" for m in range(start, end+1)]
    frame = pl.scan_parquet(paths)
    ops = []
    for c in frame.collect_schema().names():
        if c == ID:
            continue
        x = pl.col(c)
        if c == "category_mask":
            ops.append(x.bitwise_or())
        elif c == "first_order_day":
            ops.append(x.min())
        elif c in DAYS or c == "max_order_rp":
            ops.append(x.max())
        else:
            ops.append(x.sum())
    result = frame.group_by(ID).agg(ops).collect(engine="streaming")
    if kind == "orders":
        result = result.with_columns(
            pl.col("category_mask").bitwise_count_ones().cast(pl.Int32).alias("categories")
        ).drop("category_mask")
    return result


def join_customer(base, aggregates):
    unique(base, ID)
    result = base
    for table in aggregates:
        unique(table, ID)
        require(not table.join(base.select(ID), on=ID, how="anti").height, "Agregat di luar kohor")
        result = result.join(table, on=ID, how="left", validate="1:1", maintain_order="left")
    require(result[ID].equals(base[ID]), "Urutan atau anggota kohor berubah")
    zeros = [c for c in result.columns if c not in DAYS and c not in base.columns]
    return result.with_columns(pl.col(zeros).fill_null(0))


def recent_months(tmp, last, kind, fields):
    """Dua interval 90 hari yang tidak tumpang tindih, tanpa memuat bulan setelah cutoff."""
    for label, end in [("last90", last), ("prev90", last-3)]:
        paths = [tmp / f"{kind}_{m}.parquet" for m in range(end-2, end+1)]
        yield (pl.scan_parquet(paths).group_by(ID)
               .agg([pl.col(c).sum().alias(f"{c}_{label}") for c in fields])
               .collect(engine="streaming"))


def build_features(cutoff_day, customers, tmp, reviews):
    """Hanya ringkasan melalui cutoff, sebelum scaling dan reduksi dimensi tahap 5."""
    require(cutoff_day in (450, 540, 630), "Gunakan 450, 540 atau 630")
    last = cutoff_day//30
    base = customers.filter(pl.col("signup_day") <= cutoff_day).with_columns(
        (cutoff_day-pl.col("signup_day")+1).cast(pl.Int32).alias("observed_days"))
    orders = reduce_months(tmp, "orders", 1, last)
    app = reduce_months(tmp, "app", 1, last)
    rev = review_summary(reviews, cutoff_day)
    totals = {c: int(df[c].sum()) for df in (orders, app, rev) for c in MEASURES if c in df.columns}
    recent = list(recent_months(tmp, last, "orders", ["orders", "paid_rp"]))
    recent.extend(recent_months(tmp, last, "app", ["sessions"]))
    result = join_customer(base, [orders, app, rev, *recent])
    for metric in ["orders", "paid_rp", "sessions"]:
        require((result[metric+"_last90"]+result[metric+"_prev90"] <= result[metric]).all(),
                f"Subtotal 180 hari melebihi total {metric}")
    require((result["reviews"] <= result["orders"]).all(), "Ulasan melebihi pesanan")
    require((result["app_events"] == result["views"]+result["wishlist"]+
             result["carts"]+result["shares"]).all(), "Interaksi tidak seimbang")
    for col, count in zip(DAYS, ("orders", "orders", "sessions", "reviews")):
        require(result[col].is_null().equals(result[count] == 0), f"Penanda hari kosong {col}")
        require(result[col].max() <= cutoff_day, f"Kebocoran pada {col}")
    return result, totals


def holdout(customers, tmp):
    future = reduce_months(tmp, "orders", 19, 21).select(ID, "orders", "paid_rp", "order_days")
    cohort = customers.filter(pl.col("signup_day") <= 540).select(ID)
    eligible = future.join(cohort, on=ID, how="semi")
    totals = {c: int(eligible[c].sum()) for c in ["orders", "paid_rp", "order_days"]}
    return join_customer(cohort, [eligible]), totals


def save(frame, path):
    frame.write_parquet(path, compression="zstd")
    check = pl.read_parquet(path)
    require(check.schema == frame.schema and check.equals(frame), f"Gagal membaca ulang {path.name}")


def profile(df, cutoff):
    no_orders = df["orders"] == 0
    no_sessions = df["sessions"] == 0
    no_reviews = df["reviews"] == 0
    return dict(cutoff=cutoff, customers=len(df), unique_customers=df[ID].n_unique(),
                no_orders=no_orders.sum(), no_sessions=no_sessions.sum(), no_reviews=no_reviews.sum(),
                inactive=(no_orders & no_sessions & no_reviews).sum(),
                active_nonbuyers=(no_orders & ~no_sessions).sum(),
                new_accounts=(df["observed_days"] <= 30).sum())


def process(opener, tmp, out):
    def read(path):
        with opener(path+".parquet") as stream:
            return pl.from_arrow(pq.ParquetFile(stream).read())

    customers = read("customers").select(ID, "signup_day").sort(ID)
    unique(customers, ID)
    require(len(customers) == 500000 and not customers["signup_day"].null_count()
            and customers["signup_day"].is_between(1, 630).all(), "Cakupan customer salah")
    with opener("sample_submission.csv") as stream:
        template = pl.read_csv(stream.read(), schema_overrides={ID: pl.Int32})
    unique(template, ID)
    require(template[ID].sort().equals(customers[ID]), "ID template berbeda")
    products = read("products").select("product_id", "category_id", "list_price_rp")
    vouchers = read("vouchers")
    reviews = read("customer_reviews")
    for table, key in [(products, "product_id"), (vouchers, "voucher_id"), (reviews, "order_id")]:
        unique(table, key)
        require(not sum(table.null_count().row(0)), f"Data kosong di {key}")
    require(products["category_id"].is_between(1, 30).all(), "Kategori produk tidak dikenal")
    require(len(reviews) == 1642640 and reviews["stars"].is_between(1, 5).all()
            and reviews["review_day"].is_between(1, 630).all(), "Skema ulasan salah")
    ledger, later = Ledger(customers), Ledger(customers)
    order_max = session_max = matched = delayed = 0
    profiles, comparisons, months = [], [], []
    for m in range(1, 22):
        lo, hi = 30*m-29, 30*m
        orders = read(f"transactions/part-{m:03}")
        valid_activity(orders, customers, lo, hi)
        checked = check_orders(orders, products, vouchers, order_max)
        order_max = orders["order_id"].max()
        count, late = check_reviews(orders, reviews)
        matched += count
        delayed += late
        keys = orders[ID].to_numpy().astype(np.int64)*1000+orders["day"].to_numpy()
        distinct_days = pl.Series(np.unique(keys)//1000)
        ledger.add("order_days", distinct_days)
        ledger.add("orders", orders[ID])
        ledger.add("paid_rp", orders[ID], orders["paid_rp"].to_numpy())
        if m > 18:
            later.add("order_days", distinct_days)
            later.add("orders", orders[ID])
            later.add("paid_rp", orders[ID], orders["paid_rp"].to_numpy())
        monthly_orders(checked).write_parquet(tmp / f"orders_{m}.parquet")
        del checked
        app = read(f"browsing_history/part-{m:03}")
        valid_activity(app, customers, lo, hi)
        require(app["product_id"].is_in(products["product_id"].implode()).all(), "Produk aplikasi salah")
        start = check_sessions(app, session_max)
        session_max = app["session_id"].max()
        ledger.add("app_events", app[ID])
        ledger.add("sessions", app[ID].filter(start))
        monthly_app(app).write_parquet(tmp / f"app_{m}.parquet")
        months.append(dict(month=m, orders=len(orders), paid_rp=orders["paid_rp"].cast(pl.Int64).sum(),
                           events=len(app), sessions=start.sum(), linked_reviews=count))
        del orders, app
        print("Bulan", m, "selesai", flush=True)
        if hi in (540, 630):
            ledger.values["reviews"].fill(0)
            ledger.add("reviews", reviews[ID].filter(reviews["review_day"] <= hi))
            df, totals = build_features(hi, customers, tmp, reviews)
            comparisons.extend(ledger.verify(df, MEASURES, str(hi), totals))
            profiles.append(profile(df, hi))
            save(df, out / f"customers_{hi}.parquet")
            print(profiles[-1], flush=True)
            del df
    require(matched == len(reviews), "Ada ulasan tanpa pasangan")
    require(sum(r["orders"] for r in months) == 10000000 and
            sum(r["events"] for r in months) == 15000000, "Jumlah baris sumber berubah")
    future, totals = holdout(customers, tmp)
    comparisons.extend(later.verify(future, ["orders", "paid_rp", "order_days"], "541-630", totals))
    base = pl.read_parquet(out / "customers_540.parquet", columns=[ID, "orders", "paid_rp", "order_days"])
    final = pl.read_parquet(out / "customers_630.parquet").filter(pl.col("signup_day") <= 540)
    require(base[ID].equals(final[ID]) and base[ID].equals(future[ID]), "Kohor validasi berubah")
    for c in ("orders", "paid_rp", "order_days"):
        require((base[c]+future[c]).equals(final[c]), f"Rekonsiliasi lintas waktu {c} gagal")
    for c in ("orders", "paid_rp"):
        require(future[c].equals(final[c+"_last90"]), f"Jendela terakhir berbeda untuk {c}")
    save(future.rename({c: "future_"+c for c in totals}), out / "evaluation_541_630.parquet")
    new = customers.filter(pl.col("signup_day") > 540)
    idx = np.searchsorted(ledger.ids, new[ID].to_numpy())
    excluded = {c: int(later.values[c][idx].sum()) for c in ("orders", "paid_rp")}
    return dict(profiles=profiles, checks=comparisons, months=months, delayed_reviews=delayed,
                linked_reviews=matched, evaluation=totals, new_excluded=excluded,
                evaluation_zero=(future["orders"] == 0).sum())


def run_segment(source, out):
    start = time.perf_counter()
    out = out.resolve()
    require(not out.is_relative_to(Path(__file__).resolve().parents[1]) and
            not out.is_relative_to(source.resolve()), "Hasil harus di luar repo dan sumber")
    out.mkdir(exist_ok=True, parents=True)
    status = out / "status.json"
    status.write_text('{"passed": false}', encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        with (nullcontext(None) if source.is_dir() else zipfile.ZipFile(source)) as z:
            if z is None:
                matches = list(source.rglob("customers.parquet"))
                require(len(matches) == 1, "Periksa folder Segmentasi")
                def opener(name):
                    return (matches[0].parent / name).open("rb")
            else:
                matches = [p for p in z.namelist() if Path(p).name == "customers.parquet"]
                require(len(matches) == 1, "Periksa ZIP Segmentasi")
                def opener(name):
                    return z.open((Path(matches[0]).parent / name).as_posix())
            info = process(opener, Path(tmp), out)
    for k in ["profiles", "checks", "months"]:
        pl.DataFrame(info[k]).write_csv(out / f"{k}.csv")
    info.update(passed=True, seed=42, sampling=False, python=platform.python_version(),
                polars=pl.__version__, pyarrow=pyarrow.__version__, numpy=np.__version__,
                cpu=platform.processor(), os=platform.platform(),
                seconds=round(time.perf_counter()-start, 3),
                peak_mib=round(getattr(psutil.Process().memory_info(), "peak_wset", 0)/2**20, 1))
    from report_segment import write_report
    write_report(out, info)
    status.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Rekonsiliasi lulus", info["seconds"], "detik", flush=True)
