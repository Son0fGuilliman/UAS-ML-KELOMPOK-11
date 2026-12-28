"""Periksa ulang antrean dan AP dari Parquet hasil prediksi."""
import json
from pathlib import Path

import numpy as np
import polars as pl
import lightgbm as lgb

from checks import require


def reference_ap(labels, scores):
    # Kelompokkan probabilitas seri sebelum mengubah ambang.
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    found = np.cumsum(labels[order], dtype=np.int64)
    end = np.flatnonzero(np.r_[ordered[:-1] != ordered[1:], True])
    precision = found[end] / (end+1)
    increment = np.diff(np.r_[0, found[end]])
    return float(np.dot(precision, increment) / found[-1])


def review(out, features):
    scores = pl.read_csv(out / "scores.csv").to_dicts()
    require(len(scores) == 4, "Empat model belum lengkap")
    expected = (pl.read_parquet(sorted((features / "metadata" / "validation").glob("*.parquet")),
                                columns=["day", "event_id", "is_fraud"]).sort("event_id"))
    require(expected.height == expected["event_id"].n_unique() == 500000, "ID validasi salah")
    days = pl.read_csv(out / "daily.csv")
    candidates = json.loads((out / "sets.json").read_text())
    params = json.loads((out / "settings.json").read_text())
    selected = []
    for row in scores:
        name = row["model"]
        model = lgb.Booster(model_file=str(out / f"{name}.txt"))
        require(model.feature_name() == candidates[name] and model.num_trees() == params["rounds"],
                f"Periksa konfigurasi {name}")
        data = pl.read_parquet(out / f"{name}.parquet").sort("event_id")
        require(data.select(expected.columns).equals(expected), f"Validasi {name} berbeda")
        ids, day, prob, y = [data[k].to_numpy() for k in ("event_id", "day", "probability", "is_fraud")]
        order = np.lexsort((ids, -prob, day)).reshape(20, 25000)
        require(np.all(data["rank"].to_numpy()[order] == np.arange(1, 25001)), "Peringkat salah")
        take = order[:, :250]
        hits = y[take].sum(axis=1)
        daily = days.filter(pl.col("model") == name).sort("day")
        require(np.array_equal(hits, daily["tp"].to_numpy()), "TP harian berbeda")
        tp = int(hits.sum())
        require((tp, 5000-tp, int(y.sum())-tp) == (row["tp"], row["fp"], row["fn"]), "TP/FP/FN salah")
        require(abs(tp/y.sum()-row["recall"]) < 1e-12 and
                abs(tp/5000-row["precision"]) < 1e-12, "Precision/recall salah")
        require(abs(reference_ap(y, prob)-row["ap"]) < 1e-12, "AP salah")
        selected.append(data.filter(pl.col("rank") <= 250).with_columns(pl.lit(name).alias("model")))
    pl.concat(selected).sort("model", "day", "rank").write_parquet(out / "queue.parquet")
    return max(scores, key=lambda row: (row["recall"], row["ap"]))["model"]


def compare_days(out):
    daily = pl.read_csv(out / "daily.csv")
    records = []
    for left, right in [("A", "B"), ("B", "B-kecil"), ("B", "B-besar"), ("B-kecil", "B-besar")]:
        base = daily.filter(pl.col("model") == left).sort("day")
        other = daily.filter(pl.col("model") == right).sort("day")
        diff = other["tp"].to_numpy() - base["tp"].to_numpy()
        records.append(dict(baseline=left, candidate=right, delta_tp=int(diff.sum()),
                            delta_pp=float(100*diff.sum()/base["fraud"].sum()),
                            wins=int((diff > 0).sum()), ties=int((diff == 0).sum()),
                            losses=int((diff < 0).sum())))
    pl.DataFrame(records).write_csv(out / "paired.csv")
