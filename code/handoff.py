"""Pembaca untuk pemodelan lanjutan. Memisahkan fitur, ID dan label."""
from pathlib import Path
from zipfile import ZipFile
import json

import polars as pl
import pyarrow.parquet as pq

from checks import require
from preprocess_fraud import manifest

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "hasil_habibie"
SOURCE = BASE / "datasets" / "Fraud_Mahasiswa.zip"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fraud_batches(feature_set, split, *, root=OUT, source=SOURCE, batch_size=25000):
    """Hasil tiap batch adalah (metadata, X). Label hanya ada di metadata latih/validasi."""
    require(split in ("train", "validation", "test"), "Split tidak dikenal")
    require(1 <= batch_size <= 250000, "Ukuran batch di luar 1 sampai 250.000")
    root = Path(root)
    f, comp = root / "features_fraud", root / "comparison"
    for folder in (f, comp):
        require(read_json(folder / "status.json")["passed"], "Periksa hasil " + folder.name)
    cols = read_json(comp / "sets.json")[feature_set]
    expected = {"A": 96, "B": 109, "B-kecil": 75, "B-besar": 535}
    require(len(cols) == len(set(cols)) == expected[feature_set], "Jumlah fitur berubah")
    b = set(read_json(f / "feature_sets.json")["B"])
    forbidden = {"event_id", "account_id", "merchant_id", "device_id", "day", "second", "is_fraud"}
    require(not forbidden.intersection(cols), "Metadata masuk fitur")
    base = [name for name in cols if name in b]
    extra = [name for name in cols if name not in b]
    with ZipFile(source) as archive:
        files, mapping, _ = manifest([n for n in archive.namelist() if not n.startswith("__MACOSX/")],
                                     archive.open)
        require(all(mapping[c]["group"].startswith("Riwayat ") for c in extra), "Fitur tambahan asing")
        for period, name in files:
            if period != split:
                continue
            relative = Path(split) / Path(name).name
            meta = pl.read_parquet(f / "metadata" / relative)
            x = pl.read_parquet(f / "B" / relative, columns=["event_id", *base])
            require(meta.height == 250000 and x["event_id"].equals(meta["event_id"]), "Urutan ID berbeda")
            require(("is_fraud" in meta.columns) == (split != "test"), "Skema label tidak sesuai")
            if not extra:
                for lo in range(0, meta.height, batch_size):
                    yield meta.slice(lo, batch_size), x.slice(lo, batch_size).select(cols)
                continue
            with archive.open(name) as src:
                lo = 0
                pf = pq.ParquetFile(src)
                for batch in pf.iter_batches(batch_size=batch_size, columns=["event_id", *extra]):
                    raw = pl.from_arrow(batch)
                    info = meta.slice(lo, raw.height)
                    require(info["event_id"].equals(raw["event_id"]), "ID pada ZIP tidak sama")
                    values = x.slice(lo, raw.height).hstack(raw.drop("event_id")).select(cols)
                    yield info, values
                    lo += raw.height
                require(lo == meta.height, "Partisi tidak lengkap")


def customers(cutoff, feature_set, method, *, root=OUT):
    """Kembalikan (customer_id, X) untuk satu representasi. Evaluasi masa depan tetap terpisah."""
    require(cutoff in (540, 630), "Batas harus 540 atau 630")
    require(feature_set in ("rfm", "full") and method in ("scaled", "pca", "umap"), "Pilihan tidak sah")
    folder = Path(root) / "representations"
    require(read_json(folder / "status.json")["passed"], "Periksa status representasi")
    df = pl.read_parquet(folder / str(cutoff) / f"{feature_set}_{method}.parquet")
    ids = df["customer_id"]
    require(ids.null_count() == 0 and ids.n_unique() == df.height == {540: 477031, 630: 500000}[cutoff],
            "Cakupan pelanggan tidak sesuai")
    return ids, df.drop("customer_id")
