"""Dua contoh validasi dekat peringkat 250, tanpa akses ke periode uji."""
import json
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pyarrow.parquet as pq

from checks import require


def inspect_errors(out, features, source, name):
    frame = pl.read_parquet(out / f"{name}.parquet")
    examples = []
    for day in range(161, 181):
        part = frame.filter(pl.col("day") == day)
        fp = part.filter((pl.col("is_fraud") == 0) & (pl.col("rank") <= 250))
        fn = part.filter((pl.col("is_fraud") == 1) & (pl.col("rank") > 250))
        if fp.height and fn.height:
            examples.append((fp.row(-1, named=True), fn.row(0, named=True)))
    require(bool(examples), "Tidak ada contoh dua jenis kesalahan pada hari yang sama")
    pair = min(examples, key=lambda r: r[1]["rank"] - r[0]["rank"])
    day = pair[0]["day"]
    sub = Path("validation") / f"part-{(day-1)//10+1:03}.parquet"
    base = pl.read_parquet(features / "B" / sub)
    cols = json.loads((out / "sets.json").read_text())[name]
    more = [k for k in cols if k not in base.columns]
    if more:
        if source.is_dir():
            path = next(source.rglob(sub.as_posix()))
            extra = pl.read_parquet(path, columns=["event_id", *more])
        else:
            with zipfile.ZipFile(source) as z:
                member = next(n for n in z.namelist() if n.endswith(sub.as_posix()))
                with z.open(member) as f:
                    extra = pl.from_arrow(pq.ParquetFile(f).read(columns=["event_id", *more]))
        require(extra["event_id"].equals(base["event_id"]), "ID tidak sejajar")
        base = base.hstack(extra.select(more))
    model = lgb.Booster(model_file=str(out / f"{name}.txt"))
    start = (day-1) % 10 * 25000
    sample = base.slice(start, 25000)
    pred = model.predict(sample.select(cols).to_numpy(order="c").astype(np.float32), num_threads=6)
    observed = sample.select("event_id").with_columns(pl.Series("score", pred)).sort("event_id")
    original = frame.filter(pl.col("day") == day).sort("event_id")
    require(observed["event_id"].equals(original["event_id"]) and
            np.allclose(observed["score"].to_numpy(), original["probability"].to_numpy(),
                        rtol=0, atol=1e-12), "Prediksi model simpan berubah")
    explanation = []
    for kind, r in zip(["false_alarm", "missed_fraud"], pair):
        x = sample.filter(pl.col("event_id") == r["event_id"]).select(cols).to_numpy().astype(np.float32)
        impact = model.predict(x, pred_contrib=True, num_threads=1)[0]
        require(abs(1/(1+np.exp(-impact.sum()))-r["probability"]) < 1e-9, "Jumlah kontribusi salah")
        for idx in np.argsort(-abs(impact[:-1]))[:6]:
            explanation.append(dict(kind=kind, **r, feature=cols[idx], value=float(x[0, idx]),
                                    contribution=float(impact[idx])))
    pl.DataFrame(explanation).write_csv(out / "examples.csv")
    return pair
