"""Set A dan B untuk Fraud. Hanya kolom pembayaran yang masuk kalkulasi riwayat."""
import json
import os
import platform
import tempfile
import time
import zipfile
from contextlib import nullcontext
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from checks import require
from preprocess_fraud import GROUPS, SIGNALS, check_ids, manifest, transform_signals, validate_day
from report_history import write_summary
from verify_history import sample_rows, verify_history

CLOCK = ["day", "second"]
KEYS = ["event_id", "account_id", "merchant_id", "device_id", "amount_rp", *CLOCK]
WINDOWS = {"1h": 3600, "24h": 86400, "7d": 604800, "30d": 2592000}
HISTORY = [f"hist_{k}_{w}" for w in WINDOWS for k in ("count", "sum_rp")] + [
    "hist_gap_sec", "hist_amount_ratio", "hist_new_merchant", "hist_new_device",
    "hist_no_prior"]
SHARDS = 16


def history(frame):
    """Hitung [t-w, t) untuk semua transaksi akun yang ada di satu kelompok."""
    d = (frame.select(KEYS)
         .with_columns(((pl.col("day").cast(pl.Int64)-1)*86400 + pl.col("second")).alias("t"))
         .sort("account_id", "t"))
    require(d["amount_rp"].min() > 0, "Nominal harus positif agar rasio terdefinisi")
    parts = [d.select("event_id")]
    amount = pl.col("amount_rp").cast(pl.Int64)
    for name, width in WINDOWS.items():
        rolling = d.rolling("t", group_by="account_id", period=f"{width}i", closed="left")
        block = rolling.agg(pl.len().cast(pl.Int32).alias(f"hist_count_{name}"),
                            amount.sum().cast(pl.Int32).alias(f"hist_sum_rp_{name}"))
        require(block.select("account_id", "t").equals(d.select("account_id", "t")),
                "Urutan jendela berubah")
        parts.append(block.select(block.columns[-2:]))
    # Satu jendela sepanjang periode observasi. Semua baris pada detik t dikecualikan.
    prior = d.rolling("t", group_by="account_id", period="17280000i", closed="left").agg(
        pl.col("t").max().alias("prev"), amount.mean().alias("mean"))
    require(prior.select("account_id", "t").equals(d.select("account_id", "t")),
            "Urutan riwayat akun berubah")
    d = d.hstack(prior.select("prev", "mean"))
    parts.append(d.select(
        (pl.col("t")-pl.col("prev")).fill_null(0).cast(pl.Int32).alias("hist_gap_sec"),
        (pl.col("amount_rp")/pl.col("mean")).fill_null(0).cast(pl.Float32).alias("hist_amount_ratio"),
        *[(pl.col("t") == pl.col("t").cum_min().over("account_id", field+"_id"))
          .cast(pl.Int8).alias("hist_new_"+field) for field in ("merchant", "device")],
        pl.col("prev").is_null().cast(pl.Int8).alias("hist_no_prior")))
    result = pl.concat(parts, how="horizontal")
    require(result.columns == ["event_id", *HISTORY], "Skema riwayat salah")
    require(not sum(result.null_count().row(0)), "Riwayat mengandung null")
    for metric in ("count", "sum_rp"):
        cols = [result[f"hist_{metric}_{w}"] for w in WINDOWS]
        require(all((a <= b).all() for a, b in zip(cols, cols[1:])), "Jendela tidak konsisten")
    require(((result["hist_gap_sec"] == 0) == (result["hist_no_prior"] == 1)).all(),
            "Jeda nol pada akun yang memiliki riwayat")
    return result


def read_columns(opener, name, columns):
    with opener(name) as stream:
        return pl.from_arrow(pq.ParquetFile(stream).read(columns=columns))


def prepare(files, opener, temp, targets):
    """Bagi berdasarkan akun, tanpa memutus riwayat pada batas partisi."""
    ids, selected = {}, []
    for i, (split, name) in enumerate(files):
        raw = read_columns(opener, name, KEYS)
        require(raw.height == 250_000 and not sum(raw.null_count().row(0)), name)
        ids.setdefault(split, []).append(raw["event_id"])
        indices = targets[i]
        if indices:
            selected.extend(dict(split=split, **row) for row in raw[indices].to_dicts())
        pieces = raw.with_columns((pl.col("account_id") % SHARDS).alias("_shard"))
        for (shard,), piece in pieces.partition_by("_shard", as_dict=True, include_key=False).items():
            piece.write_parquet(temp / f"raw-{shard}-{i}.parquet")
    return {s: pl.concat(parts) for s, parts in ids.items()}, selected


def build_shards(temp):
    tied = 0
    for shard in range(SHARDS):
        paths = list(temp.glob(f"raw-{shard}-*.parquet"))
        if not paths:
            continue
        raw = pl.read_parquet(paths)
        tied += raw.select("account_id", "day", "second").is_duplicated().sum()
        values = history(raw)
        # Acak tidaknya ID tidak berpengaruh. Gunakan ID hanya untuk mengembalikan urutan.
        grouped = raw.select("event_id", ((pl.col("day")-1)//10).alias("_part")).join(
            values, on="event_id", how="left", validate="1:1")
        for (part,), piece in grouped.partition_by("_part", as_dict=True, include_key=False).items():
            piece.write_parquet(temp / f"hist-{part}-{shard}.parquet")
        print(f"Kelompok akun {shard+1}/{SHARDS}", flush=True)
    return tied


def save_file(frame, out, key, split, filename):
    folder = out / key / split
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    frame.write_parquet(path, compression="zstd")
    saved = pl.read_parquet(path)
    require(frame.schema == saved.schema and frame.equals(saved), f"Isi berubah di {path}")


def export(files, opener, temp, out, sets):
    counts = {}
    for i, (split, name) in enumerate(files):
        filename = Path(name).name
        fields = ["event_id", *CLOCK, "account_id", "merchant_id", "device_id"]
        if split != "test":
            fields.append("is_fraud")
        raw = read_columns(opener, name, fields + sets["base"])
        validate_day(raw, split, 10*i+1, 10*i+10)
        context = raw.select(fields)
        save_file(context, out, "metadata", split, filename)
        a = transform_signals(raw.select("event_id", *sets["base"]), {}, "lightgbm")
        require(a.columns == ["event_id", *sets["A"]], "Skema A salah")
        hist = pl.read_parquet(list(temp.glob(f"hist-{i}-*.parquet")))
        require(hist.height == a.height, "Baris riwayat tidak lengkap")
        b = a.join(hist, on="event_id", how="left", validate="1:1", maintain_order="left")
        require(b.columns == ["event_id", *sets["B"]] and b.select(a.columns).equals(a),
                "Prediktor dasar atau urutan tidak sama antara A dan B")
        require(not sum(b.null_count().row(0)), "Ada ID tanpa riwayat atau nilai null tak terduga")
        save_file(a, out, "A", split, filename)
        save_file(b, out, "B", split, filename)
        counts[split] = counts.get(split, 0) + b.height
        print("Parquet terverifikasi", split, filename, flush=True)
        del a, b, raw, hist
    return counts


def build_features(source, out):
    started = time.perf_counter()
    out = out.resolve()
    require(not out.is_relative_to(Path(__file__).resolve().parents[1]) and
            not out.is_relative_to(source.resolve()), "Simpan hasil di luar repo dan input")
    out.mkdir(parents=True, exist_ok=True)
    status = out / "status.json"
    status.write_text('{"passed": false}', encoding="utf-8")
    with (nullcontext(None) if source.is_dir() else zipfile.ZipFile(source)) as archive:
        if archive is None:
            names = [p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()]
            def opener(name):
                return (source / name).open("rb")
        else:
            names = [n for n in archive.namelist() if not n.startswith("__MACOSX/")]
            opener = archive.open
        files, mapping, template = manifest(names, opener)
        base = [c for c, r in mapping.items() if GROUPS[r["group"]] != "riwayat"]
        require(len(base) == 80 and set(SIGNALS).issubset(base), "Periksa fitur dasar")
        a = base + [c+"_missing" for c in SIGNALS]
        sets = {"base": base, "A": a, "B": a + HISTORY, "history": HISTORY}
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            temp = Path(tmp)
            ids, selected = prepare(files, opener, temp, sample_rows())
            with opener(template) as f:
                ref = pl.read_csv(f.read(), schema_overrides={"event_id": pl.Int32})["event_id"]
            check_ids(ids, ref)
            del ids
            tied = build_shards(temp)
            counts = export(files, opener, temp, out, sets)
        checks = verify_history(files, opener, selected, out)
    (out / "feature_sets.json").write_text(json.dumps(sets, indent=2), encoding="utf-8")
    summary = dict(passed=True, seed=42, rows=counts, features_A=len(a), features_B=len(sets["B"]),
                   account_time_tied_rows=tied, checks=checks, python=platform.python_version(),
                   polars=pl.__version__, pyarrow=pa.__version__, cpu=platform.processor(),
                   logical_processors=os.cpu_count(), seconds=round(time.perf_counter()-started, 3))
    write_summary(out, summary)
    status.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)
