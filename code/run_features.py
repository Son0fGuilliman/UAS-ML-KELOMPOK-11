"""Inventaris skema, eksperimen Fraud dan agregasi Segmentasi."""
import argparse
import csv
import io
import json
import os
import platform
import shutil
import sys
import time
import zipfile
from itertools import islice
from pathlib import Path

if __name__ == "__main__" and "--represent" in sys.argv:
    os.environ["NUMBA_NUM_THREADS"] = "1"
    os.environ["POLARS_MAX_THREADS"] = "4"
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
if __name__ == "__main__" and ("--compare" in sys.argv or "--aggregate" in sys.argv):
    os.environ.setdefault("POLARS_MAX_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
    os.environ.setdefault("OMP_NUM_THREADS", "6")

import polars as pl
import pyarrow
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
BASE = REPO.parent
SAMPLE = 1024


def default_input(name):
    folder = BASE / "datasets" / name
    return folder if folder.is_dir() else folder.with_suffix(".zip")


def inspect_csv(stream, dictionary):
    with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as text:
        first = text.readline()
        dialect = csv.Sniffer().sniff(first, delimiters=",;\t|")
        header = next(csv.reader([first], dialect))
        if len(set(header)) != len(header) or not all(h.strip() for h in header):
            raise ValueError("Header kosong atau berulang")
        reader = csv.reader(text, dialect)
        rows = list(reader if dictionary else islice(reader, SAMPLE))
    if any(len(row) != len(header) for row in rows):
        raise ValueError("Panjang baris tidak sama dengan header")
    buffer = io.StringIO()
    csv.writer(buffer).writerows([header, *rows])
    sample = pl.read_csv(buffer.getvalue().encode("utf-8"), infer_schema_length=None)
    columns = [(k, str(v)) for k, v in sample.schema.items()]
    return columns, {"baris_dibaca": len(rows), "pemisah": dialect.delimiter}, rows


def inspect_package(source, label, report):
    files = []
    schemas = []
    info = report[label] = {"berkas": files, "skema": schemas, "kamus": []}
    errors = report["kendala"]

    def inspect(name, opener):
        suffix = Path(name).suffix.lower()
        record = {"nama": name}
        files.append(record)
        if suffix not in {".parquet", ".csv", ".pq"}:
            return
        try:
            with opener() as stream:
                if suffix == ".csv":
                    dictionary = Path(name).name.lower() == "fitur.csv"
                    cols, stats, rows = inspect_csv(stream, dictionary)
                    record.update(stats)
                    if dictionary:
                        info["kamus"].append({"nama": name, "header": [c[0] for c in cols],
                                              "isi": rows})
                        if not rows:
                            errors.append(f"{label}/{name} kosong")
                else:
                    parquet = pq.ParquetFile(stream)
                    record["baris_parquet"] = parquet.metadata.num_rows
                    cols = [(f.name, str(f.type)) for f in parquet.schema_arrow]
            if cols not in schemas:
                schemas.append(cols)
            record["indeks_skema"] = schemas.index(cols)
        except (OSError, ValueError, csv.Error, pl.exceptions.PolarsError,
                zipfile.BadZipFile, RuntimeError) as exc:
            errors.append(f"{label}/{name} gagal dibaca ({type(exc).__name__})")

    if source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.is_file():
                inspect(path.relative_to(source).as_posix(), lambda: path.open("rb"))
    elif source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            for member in archive.infolist():
                if not member.is_dir() and not member.filename.startswith("__MACOSX/"):
                    inspect(member.filename, lambda: archive.open(member))
    else:
        errors.append(f"{label} belum ada atau bukan ZIP/folder yang valid di {source}")
        return
    if not schemas:
        errors.append(f"{label} tidak memiliki tabel yang terbaca")
    if label == "fraud":
        tables = [r for r in files if "baris_parquet" in r]
        count = sum(r["baris_parquet"] for r in tables)
        if len(tables) != 20 or count != 5_000_000:
            errors.append(f"Periksa paket fraud. Terbaca {len(tables)} Parquet, {count} baris")
        if len(info["kamus"]) != 1:
            errors.append("Perlu tepat satu fitur.csv pada paket fraud")


def summarize(report):
    '''Ringkas metadata per tabel. Jangan hitung baris CSV dari sampel.'''
    for label in ("fraud", "segmentasi"):
        info = report[label]
        tables = info["tabel"] = {}
        for file in info["berkas"]:
            if "baris_parquet" not in file:
                continue
            path = Path(file["nama"])
            name = path.parent.name if path.stem.startswith("part-") else path.stem
            table = tables.setdefault(name, {"berkas": 0, "baris": 0, "skema": []})
            table["baris"] += file["baris_parquet"]
            table["berkas"] += 1
            index = file["indeks_skema"]
            if index not in table["skema"]:
                table["skema"].append(index)
            if len(table["skema"]) > 1:
                err = f"{label}/{name} memiliki skema yang berbeda antarbagian"
                if err not in report["kendala"]:
                    report["kendala"].append(err)
        for name, table in sorted(tables.items()):
            print(f"  {label}/{name} {table['baris']:,} baris, {table['berkas']} berkas")

    segment = report["segmentasi"]
    for table_name, (size, required) in {
        "customers": (500_000, "customer_id signup_day"),
        "transactions": (10_000_000, "customer_id order_id day paid_rp product_id quantity"),
        "browsing_history": (15_000_000, "customer_id session_id day event_type dwell_sec"),
        "customer_reviews": (1_642_640, "customer_id order_id review_day stars"),
        "products": (25_000, "product_id category_id list_price_rp"),
        "vouchers": (3_780, "voucher_id start_day end_day"),
    }.items():
        table = segment["tabel"].get(table_name)
        if not table or table["baris"] != size:
            report["kendala"].append(f"Periksa tabel atau jumlah baris {table_name}")
            continue
        for index in table["skema"]:
            names = {col[0] for col in segment["skema"][index]}
            if not names.issuperset(required.split()):
                report["kendala"].append(f"Kolom wajib tidak lengkap di {table_name}")

    fraud = report["fraud"]
    if len(fraud["kamus"]) != 1:
        return
    dictionary = fraud["kamus"][0]
    if dictionary["header"] != ["feature", "group", "description"]:
        report["kendala"].append("Header fitur.csv berbeda dari paket resmi")
        return
    features = {row[0] for row in dictionary["isi"]}
    if len(features) != 512 or len(dictionary["isi"]) != 512 or "" in features:
        report["kendala"].append("Periksa keunikan 512 fitur dalam fitur.csv")
    groups = fraud["kelompok"] = {}
    fraud["minus_satu_di_kamus"] = []
    for name, group, description in dictionary["isi"]:
        groups[group] = groups.get(group, 0) + 1
        if "-1" in description.replace("−", "-"):
            fraud["minus_satu_di_kamus"].append(name)
    keys = {"event_id", "day", "second", "account_id", "merchant_id", "device_id"}
    for split, count in (("train", 4_000_000), ("validation", 500_000), ("test", 500_000)):
        table = fraud["tabel"].get(split)
        if not table or table["baris"] != count:
            report["kendala"].append(f"Periksa jumlah baris {split}")
            continue
        expected = features | keys
        if split != "test":
            expected.add("is_fraud")
        for index in table["skema"]:
            columns = [c[0] for c in fraud["skema"][index]]
            if set(columns) != expected or len(columns) != len(expected):
                report["kendala"].append(f"Periksa skema {split} terhadap kamus dan metadata")
    print("Kelompok fitur", groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fraud", type=Path, default=default_input("Fraud_Mahasiswa"))
    parser.add_argument("--segment", type=Path, default=default_input("Segmentasi_Mahasiswa"))
    parser.add_argument("--output", type=Path, default=BASE / "outputs" / "skema.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", action="store_true", help="Seleksi dan bandingkan empat set Fraud")
    parser.add_argument("--comparison-dir", type=Path, default=BASE / "outputs" / "comparison")
    mode.add_argument("--represent", action="store_true", help="Bangun RFM, fitur lengkap, PCA dan UMAP")
    parser.add_argument("--represent-dir", type=Path, default=BASE / "outputs" / "representations")
    mode.add_argument("--aggregate", action="store_true", help="Agregasi dan rekonsiliasi Segmentasi")
    parser.add_argument("--segment-dir", type=Path, default=BASE / "outputs" / "segment")
    mode.add_argument("--features", action="store_true", help="Buat dan uji set A dan B Fraud")
    parser.add_argument("--features-dir", type=Path, default=BASE / "outputs" / "features_fraud")
    mode.add_argument("--audit", action="store_true", help="Audit lengkap data Fraud")
    parser.add_argument("--audit-dir", type=Path, default=BASE / "outputs" / "audit_fraud")
    args = parser.parse_args()
    if args.compare:
        from compare_fraud import experiment
        experiment(args.fraud, args.features_dir, args.comparison_dir)
        return 0
    if args.represent:
        from segment_reduce import generate
        from report_representations import finalize
        generate(args.segment_dir, args.represent_dir)
        finalize(args.segment_dir, args.represent_dir)
        return 0
    if args.aggregate:
        from features_segment import run_segment
        run_segment(args.segment, args.segment_dir)
        return 0
    if args.features:
        from features_fraud import build_features
        build_features(args.fraud, args.features_dir)
        return 0
    if args.audit:
        from preprocess_fraud import run_audit
        run_audit(args.fraud, args.audit_dir)
        return 0
    out = args.output.resolve()
    if out.is_relative_to(REPO) or out.suffix.lower() != ".json":
        parser.error("Pilih berkas JSON di luar repo")
    for path in (args.fraud, args.segment):
        if path.is_dir() and out.is_relative_to(path.resolve()):
            parser.error("Jangan simpan laporan dalam folder input")
    start = time.perf_counter()
    report = {"kendala": [], "seed": 42, "python": platform.python_version(),
              "polars": pl.__version__, "pyarrow": pyarrow.__version__,
              "os": platform.platform(), "cpu": platform.processor(),
              "cpu_logis": os.cpu_count(), "sampel_awal_csv": SAMPLE}
    for label, path in (("fraud", args.fraud), ("segmentasi", args.segment)):
        inspect_package(path, label, report)
        print(label, len(report[label]["berkas"]), "berkas,", len(report[label]["skema"]), "skema")
    summarize(report)
    out.parent.mkdir(exist_ok=True, parents=True)
    report["sisa_disk_gib"] = round(shutil.disk_usage(out.parent).free / 2**30, 2)
    report["detik"] = round(time.perf_counter() - start, 3)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out)
    for error in report["kendala"]:
        print(error)
    if report["kendala"]:
        return 2
    print("Tinjau skema, definisi fitur dan sumber waktu sebelum menyetujui pemetaan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
