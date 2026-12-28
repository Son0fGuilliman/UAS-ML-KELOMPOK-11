"""Validasi kedua memakai komputasi Arrow terpisah dari agregasi Polars."""
from collections import Counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_counts(files, opener, daily, stats, medians):
    """Baca ulang kolom penting, hitung label dan -1 tanpa memakai hasil transformasi."""
    days, positives, missing = Counter(), Counter(), Counter()
    ids, hist = [], {s: Counter() for s in medians}
    for split, name in files:
        keys = ["event_id", "day", *medians]
        if split != "test":
            keys.append("is_fraud")
        with opener(name) as source:
            data = pq.ParquetFile(source).read(columns=keys)
        ids.extend(data["event_id"].chunks)
        for pair in pc.value_counts(data["day"]).to_pylist():
            days[pair["values"]] += pair["counts"]
        if split != "test":
            fraud_days = pc.filter(data["day"], pc.equal(data["is_fraud"], 1))
            for pair in pc.value_counts(fraud_days).to_pylist():
                positives[pair["values"]] += pair["counts"]
        for col in medians:
            counts = pc.value_counts(data[col]).to_pylist()
            for pair in counts:
                value, count = pair["values"], pair["counts"]
                if value == -1:
                    missing[split, col] += count
                elif split == "train" and value is not None:
                    hist[col][value] += count
    require(pc.count_distinct(pa.chunked_array(ids)).as_py() == 5_000_000,
            "Arrow menemukan masalah keunikan event_id")
    for row in daily:
        day = row["day"]
        require(row["rows"] == days[day], f"Jumlah hari {day} berbeda")
        if row["split"] != "test":
            require(row["fraud"] == positives[day], f"Label hari {day} berbeda")
    for row in stats:
        col = row["column"]
        if col in medians:
            require(row["minus_one"] == missing[row["split"], col], f"Hitungan -1 {col}")
    for col, counts in hist.items():
        # Urutan statistik ke-k dari kumulatif, termasuk kasus median pecahan.
        n = sum(counts.values())
        def kth(k):
            total = 0
            for key, freq in sorted(counts.items()):
                total += freq
                if total > k:
                    return key
            raise ValueError(f"Tidak ada data valid untuk {col}")
        require(medians[col] == (kth((n-1)//2) + kth(n//2)) / 2, f"Median {col}")
