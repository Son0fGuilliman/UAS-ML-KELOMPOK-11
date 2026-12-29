"""Audit Fraud per berkas. Tidak menulis data transaksi ke repo."""
import csv
import io
import json
import os
import platform
import time
import zipfile
from contextlib import nullcontext
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from audit_report import write_report
from checks import require, verify_counts

SPLITS = {"train": (1, 160), "validation": (161, 180), "test": (181, 200)}
META = {"event_id", "day", "second", "account_id", "merchant_id", "device_id"}
SIGNALS = [f"signal_{i:02}" for i in range(1, 17)]
GROUPS = {"Transaksi": "transaksi", "Akun": "profil", "Merchant": "profil",
          "Perangkat dan sesi": "transaksi", "Telemetri": "transaksi",
          "Riwayat akun": "riwayat", "Riwayat merchant": "riwayat",
          "Riwayat perangkat": "riwayat"}


def clean(col):
    # Hanya 16 sinyal yang didokumentasikan memakai kode ini.
    return pl.when(pl.col(col) == -1).then(None).otherwise(pl.col(col))


def fit_medians(train):
    values = train.select([clean(c).median().alias(c) for c in SIGNALS]).row(0, named=True)
    require(None not in values.values(), "Ada sinyal tanpa pembacaan valid di train")
    return values


def transform_signals(frame, medians, model):
    """Mengembalikan kolom input dengan sinyal Float32 dan indikator Int8.

    ID, waktu dan label yang ada dalam frame tetap metadata, bukan prediktor.
    """
    require(model in ("lightgbm", "logistic"), "Nama model tidak dikenal")
    exprs = []
    for col in SIGNALS:
        value = clean(col).cast(pl.Float32)
        fill = float("nan") if model == "lightgbm" else medians[col]
        exprs += [value.is_null().cast(pl.Int8).alias(col + "_missing"),
                  value.fill_null(fill).cast(pl.Float32).alias(col)]
    return frame.with_columns(exprs)


def manifest(names, opener):
    def find_one(base):
        paths = [n for n in names if Path(n).name == base]
        require(len(paths) == 1, f"Perlu satu {base}")
        return paths[0]

    with opener(find_one("fitur.csv")) as stream:
        rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
    mapping = {r["feature"]: r for r in rows}
    require(len(rows) == len(mapping) == 512, "Kamus harus memuat 512 nama unik")
    markers = {k for k, v in mapping.items() if "-1" in v["description"].replace("−", "-")}
    require(markers == set(SIGNALS), "Konvensi -1 berubah, periksa kamus")
    for r in rows:
        require(r["group"] in GROUPS, "Kelompok fitur tidak dikenal")
    parts = [n for n in names if n.endswith(".parquet")]
    files = [(s, n) for s in SPLITS for n in sorted(parts) if Path(n).parent.name == s]
    require(len(files) == len(parts) == len(set(parts)) == 20, "Partisi Fraud tidak lengkap")
    return files, mapping, find_one("sample_submission.csv")


def check_ids(ids, template):
    combined = pl.concat(list(ids.values()))
    require(combined.null_count() == 0, "event_id kosong")
    require(combined.n_unique() == len(combined), "event_id duplikat dalam atau lintas split")
    require(template.null_count() == 0 and template.n_unique() == len(template),
            "ID template kosong atau ganda")
    require(ids["test"].sort().equals(template.sort()), "ID test berbeda dari template")


def validate_day(frame, split, lo, hi):
    require(frame.height == 250_000, "Jumlah transaksi per berkas salah")
    require(all(frame[c].null_count() == 0 for c in META), "Metadata kosong")
    require(frame["day"].min() == lo and frame["day"].max() == hi, "Batas hari tidak sesuai")
    require(frame["second"].min() >= 0 and frame["second"].max() < 86400, "Detik tidak sah")
    timestamp = frame["day"].cast(pl.Int32) * 86400 + frame["second"]
    require(timestamp.is_sorted(), "Waktu tidak berurutan")
    metrics = [pl.len().alias("rows"),
               pl.any_horizontal([pl.col(c).is_null() | (pl.col(c) == -1)
                                  for c in SIGNALS]).sum().alias("any_missing")]
    if split != "test":
        y = frame["is_fraud"]
        require(not y.null_count() and y.min() >= 0 and y.max() <= 1, "Label tidak biner")
        metrics.append(pl.col("is_fraud").sum().alias("fraud"))
    result = frame.group_by("day").agg(metrics).sort("day")
    require(result["day"].to_list() == list(range(lo, hi+1)) and
            result["rows"].to_list() == [25_000] * (hi-lo+1), "Jumlah harian tidak sesuai")
    rows = []
    for r in result.to_dicts():
        positives = r.get("fraud")
        rows.append(dict(split=split, day=r["day"], rows=r["rows"], fraud=positives,
                         fraud_pct=None if positives is None else positives*100/r["rows"],
                         rows_with_missing_signal=r["any_missing"]))
    return rows


def update_stats(frame, output):
    """Kumpulkan min/maks setelah menghapus sentinel. Semua tipe sumber integer."""
    clean_frame = frame.with_columns([clean(c).alias(c) for c in SIGNALS])
    mins = clean_frame.min().row(0, named=True)
    maxs = clean_frame.max().row(0, named=True)
    nulls = frame.null_count().row(0, named=True)
    signed = [c for c, t in frame.schema.items() if t.is_signed_integer()]
    # Tipe unsigned secara definisi tidak dapat memuat -1.
    minus = frame.select([(pl.col(c) == -1).sum().alias(c) for c in signed]).row(0, named=True)
    for col, dtype in frame.schema.items():
        require(dtype.is_integer(), f"Tipe berubah pada {col}")
        row = output.setdefault(col, dict(dtype=str(dtype), nulls=0, minus_one=0,
                                          min_valid=None, max_valid=None))
        row["nulls"] += nulls[col]
        row["minus_one"] += minus.get(col, 0)
        if mins[col] is not None:
            for key, op, x in [("min_valid", min, mins[col]), ("max_valid", max, maxs[col])]:
                row[key] = x if row[key] is None else op(row[key], x)
            if col in SIGNALS:
                require(0 <= mins[col] <= maxs[col] <= 100, f"Di luar rentang {col}")
    return clean_frame.select(SIGNALS)


def finish_stats(split, summary, mapping, n):
    rows = []
    for col, stat in summary.items():
        desc = mapping.get(col)
        group = desc["group"] if desc else ("target" if col == "is_fraud" else "metadata")
        role = GROUPS.get(group, group)
        risk = {"riwayat": "cek waktu < t dan tanpa label",
                "target": "dilarang jadi fitur", "metadata": "hanya kunci atau waktu",
                "profil": "pastikan snapshot saat pembayaran",
                "transaksi": "tersedia saat pembayaran"}[role]
        missing = stat["nulls"] + (stat["minus_one"] if col in SIGNALS else 0)
        rows.append(dict(split=split, column=col, group=group, role=role, leakage_check=risk,
                         rows=n, **stat, missing=missing, missing_pct=100*missing/n,
                         constant=stat["min_valid"] is not None and
                         stat["min_valid"] == stat["max_valid"], all_missing=missing == n))
    return rows


def scan(files, opener, mapping, template):
    ids, daily, stats, train_signals = {}, [], [], []
    schema = None
    for split, (first, last) in SPLITS.items():
        summary, chunks = {}, []
        day = first
        for s, name in files:
            if s != split:
                continue
            print("Audit", name, flush=True)
            with opener(name) as stream:
                frame = pl.from_arrow(pq.ParquetFile(stream).read())
            expected = set(mapping) | META | ({"is_fraud"} if s != "test" else set())
            require(set(frame.columns) == expected, f"Kolom tidak sesuai di {name}")
            current = {k: v for k, v in frame.schema.items() if k != "is_fraud"}
            if s != "test":
                require(frame.schema["is_fraud"] == pl.UInt8, "Tipe is_fraud berubah")
            if schema is None:
                schema = current
            require(schema == current, f"Perubahan tipe di {name}")
            daily.extend(validate_day(frame, split, day, day+9))
            day += 10
            chunks.append(frame["event_id"])
            signals = update_stats(frame, summary)
            if s == "train":
                train_signals.append(signals)
            del frame
        require(day == last+1, f"Hari tidak lengkap untuk {split}")
        ids[split] = pl.concat(chunks)
        stats.extend(finish_stats(split, summary, mapping, len(ids[split])))
    with opener(template) as f:
        reference = pl.read_csv(f.read(), schema_overrides={"event_id": pl.Int32})["event_id"]
    check_ids(ids, reference)
    medians = fit_medians(pl.concat(train_signals))
    return daily, stats, medians


def export_signals(files, opener, medians, out):
    """Buat berkas pendamping sempit, satu per partisi dan jalur model."""
    for split, name in files:
        with opener(name) as stream:
            source = pl.from_arrow(pq.ParquetFile(stream).read(columns=["event_id", *SIGNALS]))
        for model in ("lightgbm", "logistic"):
            target = out / "signals" / model / split / Path(name).name
            target.parent.mkdir(parents=True, exist_ok=True)
            result = transform_signals(source, medians, model)
            result.write_parquet(target, compression="zstd")
            saved = pl.read_parquet(target)
            require(saved["event_id"].equals(source["event_id"]), f"Urutan ID berubah di {name}")
            for col in SIGNALS:
                raw = source[col]
                mask = (raw == -1).fill_null(True)
                values = saved[col]
                require(mask.cast(pl.Int8).equals(saved[col+"_missing"]), f"Indikator {col}")
                require(not values.null_count(), f"Null tersisa pada {col}")
                require(values.filter(~mask).equals(raw.filter(~mask).cast(pl.Float32)),
                        f"Pembacaan sah berubah pada {col}")
                if model == "lightgbm":
                    require(values.is_nan().equals(mask), f"NaN {col} tidak sesuai")
                else:
                    require((values.filter(mask) == medians[col]).all(), f"Imputasi {col}")


def run_audit(source, out):
    started = time.perf_counter()
    out = out.resolve()
    require(not out.is_relative_to(Path(__file__).resolve().parents[1]) and
            not out.is_relative_to(source.resolve()), "Pilih folder keluaran di luar repo dan data")
    with (nullcontext(None) if source.is_dir() else zipfile.ZipFile(source)) as archive:
        if archive is None:
            names = [p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()]
            def opener(name):
                return (source / name).open("rb")
        else:
            names = [n for n in archive.namelist() if not n.startswith("__MACOSX/")]
            opener = archive.open
        files, mapping, template = manifest(names, opener)
        daily, stats, medians = scan(files, opener, mapping, template)
        print("Pemeriksaan ulang dengan Arrow", flush=True)
        verify_counts(files, opener, daily, stats, medians)
        scanned = time.perf_counter()
        require(not any(r["minus_one"] and r["column"] not in SIGNALS for r in stats),
                "Ada -1 di luar kamus. Tinjau data sebelum transformasi.")
        print("Ekspor dan periksa ulang sinyal kedua model", flush=True)
        export_signals(files, opener, medians, out)
    metadata = dict(seed=42, sampling=False, python=platform.python_version(),
                    polars=pl.__version__, pyarrow=pa.__version__, os=platform.platform(),
                    cpu=platform.processor(), logical_processors=os.cpu_count(),
                    seconds_scan_verify=round(scanned-started, 3),
                    seconds_export_verify=round(time.perf_counter()-scanned, 3),
                    unique_ids=5_000_000, duplicate_ids=0, template_matches=True,
                    train_medians=medians)
    for key, rows in [("harian", daily), ("kolom", stats)]:
        table = pl.DataFrame(rows, infer_schema_length=None)
        table.write_csv(out / (key+".csv"))
        table.write_parquet(out / (key+".parquet"))
    (out / "audit.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    write_report(out, daily, stats, metadata, mapping)
    print(out, metadata["seconds_scan_verify"], "detik")
