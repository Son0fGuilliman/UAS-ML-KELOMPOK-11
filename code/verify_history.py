"""Pemeriksa independen. Hitung langsung dari catatan mentah, tanpa rolling."""
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from checks import require


def sample_rows():
    """Sampel acak berstrata proporsional tanpa pengembalian, per partisi 10 hari."""
    rng = random.Random(42)
    return [sorted(rng.sample(range(250_000), 5)) for _ in range(20)]


def timestamp(row):
    return row["day"]*86400 + row["second"]


def reference(target, records):
    now = timestamp(target)
    past = [r for r in records if r["account_id"] == target["account_id"] and timestamp(r) < now]
    result = {}
    for key, seconds in [("1h", 3600), ("24h", 24*3600), ("7d", 7*86400), ("30d", 30*86400)]:
        window = [r for r in past if now-timestamp(r) <= seconds]
        result[f"hist_count_{key}"] = len(window)
        result[f"hist_sum_rp_{key}"] = sum(r["amount_rp"] for r in window)
    last = max(map(timestamp, past), default=now)
    result["hist_gap_sec"] = now-last
    result["hist_amount_ratio"] = (target["amount_rp"]*len(past) /
                                   sum(r["amount_rp"] for r in past)) if past else 0
    result["hist_new_merchant"] = int(all(r["merchant_id"] != target["merchant_id"] for r in past))
    result["hist_new_device"] = int(all(r["device_id"] != target["device_id"] for r in past))
    result["hist_no_prior"] = int(not past)
    return result, past


def verify_provided(saved, part, checks):
    """Bandingkan enam agregat dengan sumber dosen, setelah konversi ribuan rupiah."""
    require(saved["event_id"].equals(part["event_id"]), "ID hasil berbeda dari sumber")
    for key, window in (("1d", "24h"), ("7d", "7d"), ("30d", "30d")):
        for official, engineered in (("txn", "count"), ("value_k", "sum_rp")):
            actual_col = f"hist_{engineered}_{window}"
            expected = part[f"acct_{key}_{official}"].cast(pl.Int64)
            if official == "value_k":
                expected = expected * 1000
            require(saved[actual_col].cast(pl.Int64).equals(expected), f"Selisih pada {actual_col}")
            checks[actual_col] += len(saved)


def verify_history(files, opener, selected, out):
    require(len(selected) == len({r["event_id"] for r in selected}) == 100, "Sampel tidak unik")
    accounts = sorted({r["account_id"] for r in selected})
    events = [r["event_id"] for r in selected]
    actual, records = {}, defaultdict(list)
    checks = Counter()
    provided = [f"acct_{w}_{s}" for w in ("1d", "7d", "30d") for s in ("txn", "value_k")]
    cols = ["event_id", "day", "second", "amount_rp", "account_id", "merchant_id", "device_id"]
    for split, name in files:
        with opener(name) as src:
            part = pq.ParquetFile(src).read(columns=cols + provided)
            mask = pc.is_in(part["account_id"], value_set=pa.array(accounts, type=pa.int32()))
            for r in part.select(cols).filter(mask).to_pylist():
                records[r["account_id"]].append(r)
        path = out / "B" / split / Path(name).name
        saved = pl.read_parquet(path, columns=["event_id"] + [
            c for c in pl.read_parquet_schema(path) if c.startswith("hist_")])
        verify_provided(saved, pl.from_arrow(part), checks)
        for r in saved.filter(pl.col("event_id").is_in(events)).to_dicts():
            actual[r.pop("event_id")] = r
    details = []
    for row in selected:
        expected, prior = reference(row, records[row["account_id"]])
        observed = actual[row["event_id"]]
        require(expected.keys() == observed.keys(), "Nama fitur berbeda")
        errors = []
        for k, value in expected.items():
            ok = (math.isclose(value, observed[k], rel_tol=1e-6, abs_tol=1e-7)
                  if k == "hist_amount_ratio" else value == observed[k])
            if not ok:
                errors.append(k)
        start = {"train": 1, "validation": 161, "test": 181}[row["split"]]
        details.append(dict(event_id=row["event_id"], split=row["split"], day=row["day"],
                            prior_count=len(prior), prior_split=any(r["day"] < start for r in prior),
                            checked=len(expected), differences=len(errors), columns=",".join(errors),
                            ratio_abs_error=abs(expected["hist_amount_ratio"]-observed["hist_amount_ratio"])))
    pl.DataFrame(details).write_csv(out / "leakage_100.csv")
    require(not any(d["differences"] for d in details), "Riwayat berbeda, lihat leakage_100.csv")
    return dict(provided_comparisons=sum(checks.values()), sample=dict(Counter(d["split"] for d in details)),
                comparisons=sum(d["checked"] for d in details), mismatches=0,
                cold_start=sum(d["prior_count"] == 0 for d in details),
                across_splits=sum(d["prior_split"] for d in details),
                max_ratio_abs_error=max(d["ratio_abs_error"] for d in details))
