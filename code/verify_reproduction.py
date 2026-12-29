"""Bandingkan dua hasil lokal tanpa mengunggah data pelanggan atau transaksi."""
import argparse
import csv
import json
import re
from pathlib import Path

import polars as pl
import numpy as np
from sklearn.manifold import trustworthiness
from threadpoolctl import threadpool_limits

from checks import require
from handoff import customers, fraud_batches, read_json, OUT, SOURCE


def confirm_threads(root, before, after):
    """Uji ulang kedua angka dari input identik. Jangan abaikan selisih tanpa bukti."""
    folder = root / "representations" / after["cutoff"]
    sample = pl.read_parquet(folder / "sample_check.parquet")

    def get(method):
        matrix = pl.read_parquet(folder / f"{after['feature_set']}_{method}.parquet")
        frame = sample.join(matrix, on="customer_id", maintain_order="left", validate="1:1")
        require(frame.height == 2000, "Sampel geometri tidak lengkap")
        return frame.drop("customer_id").to_numpy().astype(np.float64)

    x, y = get("scaled"), get(after["method"])
    trials = {}
    for n in (1, 2, 3, 4, 6, 8, 16):
        with threadpool_limits(limits=n):
            trials[str(n)] = float(trustworthiness(x, y, n_neighbors=15))
    a, b = (float(r["trustworthiness_15"]) for r in (before, after))
    require(a in trials.values() and b in trials.values() and round(a, 4) == round(b, 4),
            "Selisih Trust@15 belum terjelaskan")
    return dict(cutoff=after["cutoff"], feature_set=after["feature_set"], method=after["method"],
                previous=a, current=b, absolute_difference=abs(a-b), scores_by_threads=trials)


def compare(old, new, source):
    require(old.resolve() != new.resolve(), "Gunakan dua folder berbeda")
    log = read_json(new / "pipeline.json")
    require(log["passed"], "Tunggu pipeline baru selesai")
    testlog = (new / "logs/tests.log").read_text(encoding="utf-8")
    require(testlog.rstrip().endswith("OK"), "Periksa log pengujian")
    results = dict(tests=int(re.search(r"Ran (\d+) tests", testlog)[1]), parquet={}, csv={}, json=[], trustworthiness_checks=[])
    # Periksa semua nilai, termasuk ID dan urutan. Abaikan kompresi dan metadata penulis Parquet.
    for area, minimum in (("audit_fraud/signals", 40), ("features_fraud", 60), ("segment", 3),
                          ("comparison", 5), ("representations", 18)):
        def files(root):
            return sorted(f.relative_to(root) for f in (root / area).rglob("*.parquet"))
        paths = files(old)
        require(paths == files(new) and len(paths) >= minimum, f"Daftar berkas {area} berubah")
        for rel in paths:
            a, b = (pl.read_parquet(root / rel) for root in (old, new))
            require(a.schema == b.schema and a.equals(b, null_equal=True), f"Perbedaan pada {rel}")
            del a, b
        results["parquet"][area] = len(paths)
        print("Parquet identik", area, len(paths), flush=True)
    for rel in ("comparison/sets.json", "comparison/selection.json", "features_fraud/feature_sets.json"):
        def stable(root):
            return {k: v for k, v in read_json(root / rel).items()
                    if k not in ("train_seconds", "selection_seconds")}
        require(stable(old) == stable(new), f"Pilihan fitur berubah di {rel}")
        results["json"].append(rel)
    for rel in ("audit_fraud/ringkasan.csv", "audit_fraud/minus_satu.csv", "features_fraud/leakage_100.csv",
                "comparison/scores.csv", "comparison/daily.csv", "comparison/examples.csv",
                "comparison/internal.csv", "comparison/paired.csv", "segment/profiles.csv", "segment/checks.csv",
                "representations/quality.csv", "representations/dictionary.csv",
                "representations/540/matched_pca.csv", "representations/630/matched_pca.csv"):
        def load(path):
            with path.open(encoding="utf-8-sig", newline="") as file:
                return [{k: v for k, v in row.items() if k not in ("train_seconds", "seconds")}
                        for row in csv.DictReader(file)]
        records = load(old / rel)
        current = load(new / rel)
        require(records and len(records) == len(current), f"Jumlah baris berubah di {rel}")
        for before, after in zip(records, current):
            if before != after and rel == "representations/quality.csv":
                diff = {k for k in before if before[k] != after[k]}
                require(diff == {"trustworthiness_15"} and before.keys() == after.keys(),
                        "Metrik geometri lain berubah")
                results["trustworthiness_checks"].append(confirm_threads(new, before, after))
            else:
                require(before == after, f"Nilai CSV berubah di {rel}")
        results["csv"][rel] = len(records)
    # Tes kontrak pembaca, tanpa memprediksi atau mengukur skor pada test.
    results["fraud_first_batch"] = {}
    for feature_set in ("A", "B", "B-kecil", "B-besar"):
        for split in ("train", "validation", "test"):
            meta, x = next(fraud_batches(feature_set, split, root=new, source=source, batch_size=4096))
            require(meta.height == x.height == 4096, "Ukuran batch tidak cocok")
            results["fraud_first_batch"][feature_set + "/" + split] = list(x.shape)
    results["customers"] = {}
    for cutoff in (540, 630):
        for feature_set in ("rfm", "full"):
            for method in ("scaled", "pca", "umap"):
                ids, x = customers(cutoff, feature_set, method, root=new)
                require(len(ids) == x.height and "customer_id" not in x.columns, "Pemisahan ID gagal")
                results["customers"][f"{cutoff}/{feature_set}/{method}"] = list(x.shape)
    results["passed"] = True
    (new / "verification.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Lulus", new / "verification.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--out", default=OUT, type=Path)
    parser.add_argument("--fraud", default=SOURCE, type=Path)
    args = parser.parse_args()
    compare(args.previous, args.out, args.fraud)
