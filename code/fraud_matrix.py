"""Penyusunan matriks sementara. Hanya hari 1–180 yang diperbolehkan."""
import json
import zipfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from checks import require
from preprocess_fraud import manifest

SEED = 42
N_DAY = 10000
DAY = 25000
DUPLICATES = {f"acct_{w}_{v}" for w in ("1d", "7d", "30d") for v in ("txn", "value_k")}


def sample_indices(day, n=N_DAY):
    require(1 <= day <= 160, "Sampling hanya di latih")
    rng = np.random.default_rng([SEED, day])
    return np.sort(rng.choice(DAY, n, replace=False))


def prepare(source, features, cache, out):
    require(json.loads((features / "status.json").read_text())["passed"], "Jalankan tahap 2")
    sets = json.loads((features / "feature_sets.json").read_text())
    with (nullcontext(None) if source.is_dir() else zipfile.ZipFile(source)) as archive:
        if archive is None:
            names = [p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()]
            def opener(name):
                return (source / name).open("rb")
        else:
            names = [n for n in archive.namelist() if not n.startswith("__MACOSX/")]
            opener = archive.open
        files, mapping, _ = manifest(names, opener)
        extra = [c for c, r in mapping.items() if r["group"].startswith("Riwayat ")
                 and c not in DUPLICATES]
        wide = sets["B"] + extra
        require(len(set(wide)) == len(wide) == 535, "Set besar tidak lengkap")
        require(not set(wide).intersection({"event_id", "second", "day", "is_fraud",
                                             "account_id", "merchant_id", "device_id"}), "ID atau label")
        require(sets["B"][:96] == sets["A"], "Kolom A dan B berbeda")
        for i, (split, name) in enumerate(files[:18]):
            require(split == ("train" if i < 16 else "validation"), "Split salah")
            sub = Path(split) / Path(name).name
            meta = pl.read_parquet(features / "metadata" / sub, columns=["event_id", "day", "is_fraud"])
            b = pl.read_parquet(features / "B" / sub)
            require(b.columns == ["event_id", *sets["B"]], "Urutan kolom B")
            require(meta["event_id"].equals(b["event_id"]), "ID metadata tidak cocok")
            with opener(name) as stream:
                raw = pl.from_arrow(pq.ParquetFile(stream).read(columns=["event_id", "is_fraud", *extra]))
            require(meta["event_id"].equals(raw["event_id"]) and
                    meta["is_fraud"].equals(raw["is_fraud"]), "Label atau ID berubah")
            require(meta.height == 10*DAY, "Berkas tidak lengkap")
            for j in range(10):
                day = 10*i+j+1
                sl = slice(j*DAY, (j+1)*DAY)
                require((meta["day"][sl] == day).all(), "Batas hari tidak sesuai")
                idx = sample_indices(day) if day <= 140 else slice(None)
                matrix = np.empty((N_DAY if day <= 140 else DAY, len(wide)), dtype=np.float32)
                for offset, frame in ((0, b), (109, raw)):
                    values = frame.slice(j*DAY, DAY).drop("event_id")
                    if offset:
                        values = values.drop("is_fraud")
                    matrix[:, offset:offset+values.width] = values.to_numpy(order="c")[idx]
                np.save(cache / f"x{day}.npy", matrix)
                np.save(cache / f"y{day}.npy", meta["is_fraud"][sl].to_numpy()[idx])
                np.save(cache / f"id{day}.npy", meta["event_id"][sl].to_numpy()[idx])
            del raw, b, matrix
            print("Siap hingga hari", day, flush=True)
    (cache / "wide.json").write_text(json.dumps(wide), encoding="utf-8")
    return wide


def metadata(cache, first, last, train=False):
    require(1 <= first <= last <= (160 if train else 180), "Di luar rentang yang diizinkan")
    blocks = []
    for day in range(first, last+1):
        idx = sample_indices(day) if train and day > 140 else slice(None)
        y = np.load(cache / f"y{day}.npy")[idx]
        ids = np.load(cache / f"id{day}.npy")[idx]
        require(len(y) == len(ids) == (N_DAY if train else DAY), "Jumlah baris salah")
        blocks.append(pl.DataFrame(dict(day=np.full(len(y), day, np.int32), event_id=ids, is_fraud=y)))
    df = pl.concat(blocks, rechunk=True)
    require(df["event_id"].n_unique() == df.height, "ID ganda")
    return df
