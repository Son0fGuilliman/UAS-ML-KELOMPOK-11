"""Seleksi dan perbandingan LightGBM hanya pada hari 1–180."""
import gc
import json
import platform
import tempfile
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import psutil
from sklearn.metrics import average_precision_score

from checks import require
from fraud_matrix import N_DAY, SEED, metadata, prepare, sample_indices

PARAMS = dict(objective="binary", metric="None", num_leaves=31, learning_rate=0.075,
              max_bin=63, min_data_in_leaf=100, feature_fraction=0.8,
              lambda_l2=2.0, num_threads=6, seed=SEED, data_random_seed=SEED,
              feature_fraction_seed=SEED, deterministic=True, force_col_wise=True,
              bin_construct_sample_cnt=30000, verbosity=-1)
ROUNDS = 160
SMALL = 75


class Day(lgb.Sequence):
    """Satu hari per blok. Satu matriks aktif, termasuk saat sampling bin."""
    batch_size = N_DAY
    active = None
    data = None

    def __init__(self, cache, day, columns):
        self.path = cache / f"x{day}.npy"
        self.columns = columns
        self.indices = sample_indices(day) if 141 <= day <= 160 else None

    def __len__(self):
        return N_DAY

    def __getitem__(self, key):
        if Day.active is not self:
            x = np.load(self.path, mmap_mode="r")
            if self.indices is not None:
                x = x[self.indices]
            Day.data = np.ascontiguousarray(x[:, self.columns])
            Day.active = self
        if isinstance(key, (int, np.integer)):
            return Day.data[key].astype(np.float64)
        return Day.data[key]


def fit(cache, wide, columns, train, end):
    require(end in (140, 160) and train.height == end*N_DAY, "Periode latih tidak sesuai")
    idx = [wide.index(col) for col in columns]
    blocks = [Day(cache, day, idx) for day in range(1, end+1)]
    data = lgb.Dataset(blocks, label=train["is_fraud"].to_numpy(), feature_name=columns)
    start = time.perf_counter()
    model = lgb.train(PARAMS, data, num_boost_round=ROUNDS,
                      callbacks=[progress])
    elapsed = time.perf_counter()-start
    Day.active = Day.data = None
    require(model.num_trees() == ROUNDS, "Pohon tidak lengkap")
    return model, elapsed


def progress(env):
    if (env.iteration+1) % 40 == 0:
        print("Iterasi", env.iteration+1, flush=True)


def predict(cache, wide, columns, model, start_day, checkpoints):
    require(start_day in (141, 161), "Validasi di luar protokol")
    idx = [wide.index(col) for col in columns]
    predictions = {n: [] for n in checkpoints}
    for day in range(start_day, start_day+20):
        x = np.load(cache / f"x{day}.npy", mmap_mode="r")
        batch = np.ascontiguousarray(x[:, idx])
        for n in checkpoints:
            predictions[n].append(model.predict(batch, num_iteration=n, num_threads=6))
    return {n: np.concatenate(p) for n, p in predictions.items()}


def evaluate(valid, pred, limit=250):
    require(len(pred) == valid.height and np.isfinite(pred).all() and
            pred.min() >= 0 and pred.max() <= 1, "Probabilitas di luar batas")
    ranked = (valid.with_columns(pl.Series("probability", pred))
              .sort(["day", "probability", "event_id"], descending=[False, True, False])
              .with_columns(pl.col("event_id").cum_count().over("day").alias("rank")))
    records = []
    for part in ranked.partition_by("day", maintain_order=True):
        y = part["is_fraud"]
        hits = int(y[:limit].sum())
        total = int(y.sum())
        require(len(y) >= limit and total > 0, "Hari validasi tidak lengkap")
        records.append(dict(day=int(part["day"][0]), fraud=total, reviewed=limit, tp=hits,
                            fp=limit-hits, fn=total-hits, precision=hits/limit, recall=hits/total,
                            threshold=part["probability"][limit-1]))
    tp = sum(d["tp"] for d in records)
    budget = len(records)*limit
    positives = int(valid["is_fraud"].sum())
    scores = dict(tp=tp, fp=budget-tp, fn=positives-tp, precision=tp/budget, recall=tp/positives,
                  daily_recall=float(np.mean([d["recall"] for d in records])),
                  ap=float(average_precision_score(valid["is_fraud"].to_numpy(), pred)))
    return scores, records, ranked


def filter_columns(cache, wide, out):
    # Min/max seluruh sampel internal. Korelasi dari 1.000 acak per hari.
    low, high = np.full(len(wide), np.inf), np.full(len(wide), -np.inf)
    sample = np.empty((140000, len(wide)), np.float32)
    for day in range(1, 141):
        x = np.load(cache / f"x{day}.npy", mmap_mode="r")
        low = np.minimum(low, np.nanmin(x, axis=0))
        high = np.maximum(high, np.nanmax(x, axis=0))
        rows = np.random.default_rng([SEED, day, 1]).choice(N_DAY, 1000, replace=False)
        sample[(day-1)*1000:day*1000] = x[rows]
    # Pusatkan per kolom, ganti NaN terpusat dengan 0 hanya untuk korelasi.
    sample -= np.nanmean(sample, axis=0, dtype=np.float64)
    sample[np.isnan(sample)] = 0
    cov = np.zeros((len(wide), len(wide)), np.float64)
    for block in np.split(sample, 20):
        x = block.astype(np.float64)
        cov += x.T @ x
    scale = np.sqrt(np.diag(cov))
    scale[scale == 0] = 1
    corr = np.clip(cov / np.outer(scale, scale), -1, 1)
    keep, details = [], []
    for i, col in enumerate(wide):
        peer = max(keep, key=lambda j: abs(corr[i, j]), default=None)
        r = corr[i, peer] if peer is not None else 0.0
        reason = "constant" if not low[i] < high[i] else "correlated" if abs(r) >= 0.98 else "keep"
        if reason == "keep":
            keep.append(i)
        details.append(dict(feature=col, reason=reason, peer=wide[peer] if peer is not None else "",
                            pearson=float(r)))
    pl.DataFrame(details).write_csv(out / "filter.csv")
    return [wide[i] for i in keep]


def select_small(cache, wide, out):
    started = time.perf_counter()
    kept = filter_columns(cache, wide, out)
    print("Kandidat internal", len(kept), flush=True)
    require(len(kept) >= SMALL, "Terlalu sedikit fitur")
    train = metadata(cache, 1, 140, train=True)
    valid = metadata(cache, 141, 160)
    model, duration = fit(cache, wide, kept, train, 140)
    probs = predict(cache, wide, kept, model, 141, [40, 80, 120, 160])
    trials = [dict(trees=n, **evaluate(valid, prob)[0]) for n, prob in probs.items()]
    best = max(trials, key=lambda r: (r["recall"], r["ap"], -r["trees"]))
    pl.DataFrame(trials).write_csv(out / "internal.csv")
    gain = model.feature_importance(importance_type="gain", iteration=best["trees"])
    order = sorted(zip(kept, gain), key=lambda pair: (-pair[1], pair[0]))
    ranking = [dict(rank=i, feature=c, gain=float(g), selected=i <= SMALL)
               for i, (c, g) in enumerate(order, 1)]
    pl.DataFrame(ranking).write_csv(out / "importance.csv")
    small = [r["feature"] for r in ranking if r["selected"]]
    info = dict(kept=len(kept), best=best, train_seconds=duration, train_positives=int(train["is_fraud"].sum()),
                selection_seconds=time.perf_counter()-started, small=small)
    (out / "selection.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Terpilih", best, flush=True)
    return small


def compare(cache, wide, out, small):
    train = metadata(cache, 1, 160, train=True)
    valid = metadata(cache, 161, 180)
    require(not train["event_id"].is_in(valid["event_id"].implode()).any(), "ID melintasi periode")
    require(valid["is_fraud"].sum() == 5643, "Periksa label validasi terhadap hasil audit")
    sets = {"A": wide[:96], "B": wide[:109], "B-kecil": small, "B-besar": wide}
    (out / "sets.json").write_text(json.dumps(sets, indent=2), encoding="utf-8")
    rows, queues = [], []
    for name, columns in sets.items():
        print("Melatih", name, len(columns), flush=True)
        model, seconds = fit(cache, wide, columns, train, 160)
        values = predict(cache, wide, columns, model, 161, [ROUNDS])[ROUNDS]
        scores, days, ranked = evaluate(valid, values)
        require([r["day"] for r in days] == list(range(161, 181)), "Validasi tidak lengkap")
        model.save_model(str(out / f"{name}.txt"))
        ranked.write_parquet(out / f"{name}.parquet")
        rows.append(dict(model=name, features=len(columns), train_seconds=round(seconds, 3), **scores))
        queues.extend(dict(model=name, **d) for d in days)
        pl.DataFrame(rows).write_csv(out / "scores.csv")
        pl.DataFrame(queues).write_csv(out / "daily.csv")
        print(rows[-1], flush=True)
        del model, ranked, values
        gc.collect()
    info = dict(params=PARAMS, rounds=ROUNDS, train_rows=train.height,
                train_positives=int(train["is_fraud"].sum()), validation_rows=valid.height,
                validation_positives=int(valid["is_fraud"].sum()),
                peak_process_mib=round(getattr(psutil.Process().memory_info(), "peak_wset", 0)/2**20, 1),
                cpu=platform.processor(), os=platform.platform(), python=platform.python_version(),
                lightgbm=lgb.__version__, numpy=np.__version__, polars=pl.__version__)
    (out / "settings.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def experiment(source, features, out):
    out = out.resolve()
    for avoid in (Path(__file__).resolve().parents[1], source.resolve(), features.resolve()):
        require(not out.is_relative_to(avoid), "Pilih folder hasil terpisah")
    out.mkdir(parents=True, exist_ok=True)
    from report_comparison import make_report
    status = out / "status.json"
    status.write_text('{"passed": false}', encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        cache = Path(tmp)
        wide = prepare(source, features, cache, out)
        small = select_small(cache, wide, out)
        compare(cache, wide, out, small)
    best = make_report(out, features, source)
    status.write_text(json.dumps(dict(passed=True, best=best)), encoding="utf-8")
    print("Pemeriksaan lulus. Recall tertinggi", best)
