"""Tugas 1. Classifier kedua, pemakaian semua kasus fraud latih, refit dan prediksi uji.

Baris latih memakai semua fraud dan sebagian transaksi sah (acak per hari). Validasi dan uji
selalu utuh. Probabilitas dikembalikan ke proporsi asli dengan koreksi peluang prior.
"""
import gc
import json
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from checks import require
from compare_fraud import evaluate
from handoff import fraud_batches, read_json

SEED, DAY, KEEP = 42, 25000, 0.12
SETS = ("A", "B", "B-kecil", "B-besar")
BASE = dict(objective="binary", metric="None", max_bin=127, bagging_fraction=0.8, bagging_freq=1,
            feature_fraction=0.3, num_threads=8, seed=SEED, deterministic=True, force_col_wise=True,
            verbosity=-1)
# Kandidat pengaturan. Pilihan hanya memakai hari 141-160 dengan latih hari 1-140.
TRIALS = {
    "31 daun, laju 0,05": dict(num_leaves=31, learning_rate=0.05, min_data_in_leaf=200, lambda_l2=5.0),
    "8 daun, laju 0,08": dict(num_leaves=8, learning_rate=0.08, min_data_in_leaf=200, lambda_l2=5.0),
}
CHECKPOINTS = (100, 200, 300, 400)


# ---------- Matriks di disk ----------

def build(root, source, cache):
    """Simpan sampel latih hari 1-180 dan tiga matriks utuh (141-160, validasi, uji)."""
    columns = read_json(root/"comparison/sets.json")
    wide = columns["B-besar"]
    marker = cache/"ready.json"
    if marker.exists() and read_json(marker)["columns"] == wide and read_json(marker)["keep"] == KEEP:
        return columns
    cache.mkdir(parents=True, exist_ok=True)
    full = {name: np.lib.format.open_memmap(cache/f"{name}.npy", "w+", np.float32, (20*DAY, len(wide)))
            for name in ("internal", "validation", "test")}
    metas = {name: [] for name in full}
    parts, sample_meta = [], []
    for split in ("train", "validation", "test"):
        for meta, x in fraud_batches("B-besar", split, root=root, source=source, batch_size=DAY):
            day = int(meta["day"][0])
            require(meta["day"].n_unique() == 1 and meta.height == DAY, "Satu batch harus satu hari")
            values = x.to_numpy(order="c").astype(np.float32)
            target = "internal" if 141 <= day <= 160 else split if split != "train" else None
            if target:
                start = {"internal": 141, "validation": 161, "test": 181}[target]
                full[target][(day-start)*DAY:(day-start+1)*DAY] = values
                keep = ["event_id", "day"] + (["is_fraud"] if split != "test" else [])
                metas[target].append(meta.select(keep))
            if split != "test":
                y = meta["is_fraud"].to_numpy()
                rows = (np.random.default_rng([SEED, 7, day]).random(DAY) < KEEP) | (y == 1)
                parts.append(values[rows])
                sample_meta.append(meta.filter(pl.Series(rows)).select("event_id", "day", "is_fraud"))
            if day % 20 == 0:
                print("Matriks sampai hari", day, flush=True)
    n = sum(len(p) for p in parts)
    sample = np.lib.format.open_memmap(cache/"sample.npy", "w+", np.float32, (n, len(wide)))
    at = 0
    while parts:
        block = parts.pop(0)
        sample[at:at+len(block)] = block
        at += len(block)
    pl.concat(sample_meta).write_parquet(cache/"sample.parquet")
    for name, blocks in metas.items():
        pl.concat(blocks).write_parquet(cache/f"{name}.parquet")
        full[name].flush()
    sample.flush()
    marker.write_text(json.dumps(dict(columns=wide, keep=KEEP, rows=n)), encoding="utf-8")
    return columns


class Data:
    def __init__(self, cache, columns):
        self.cache, self.columns = cache, columns
        self.position = {c: i for i, c in enumerate(columns["B-besar"])}
        self.meta = pl.read_parquet(cache/"sample.parquet")
        self.y = self.meta["is_fraud"].to_numpy()
        self.day = self.meta["day"].to_numpy()

    def index(self, name):
        return [self.position[c] for c in self.columns[name]]

    def open(self, name):
        return np.load(self.cache/f"{name}.npy", mmap_mode="r")

    def info(self, name):
        return pl.read_parquet(self.cache/f"{name}.parquet")

    def train(self, feature_set, last_day):
        """Baris sampel latih sampai hari tertentu. Hari terurut sehingga cukup potong di akhir."""
        n = int(np.searchsorted(self.day, last_day, side="right"))
        x, idx = self.open("sample"), self.index(feature_set)
        out = np.empty((n, len(idx)), np.float32)
        for lo in range(0, n, 50000):
            out[lo:min(lo+50000, n)] = x[lo:min(lo+50000, n)][:, idx]
        return out, self.y[:n]


def original_scale(p):
    """Peluang pada sampel -> peluang pada proporsi asli. Urutan skor tidak berubah."""
    return p*KEEP/(p*KEEP + (1-p))


# ---------- Dua keluarga model ----------

def fit_tree(data, feature_set, last_day, params, rounds):
    x, y = data.train(feature_set, last_day)
    started = time.perf_counter()
    frame = lgb.Dataset(x, y, feature_name=data.columns[feature_set], free_raw_data=True)
    model = lgb.train({**BASE, **params}, frame, num_boost_round=rounds)
    return model, time.perf_counter()-started, len(y)


class Logistic:
    """Regresi logistik L2 dengan Newton per potongan data sehingga hemat memori."""

    def __init__(self, l2=20.0, steps=12):
        self.l2, self.steps = l2, steps

    def transform(self, x):
        z = np.where(np.isnan(x), self.median, x).astype(np.float64)
        z[:, self.log] = np.log1p(np.maximum(z[:, self.log], 0))
        return np.clip((z-self.mean)/self.scale, -8, 8)

    def fit(self, x, y, chunk=50000):
        # Median, transformasi dan skala dipelajari dari baris latih saja.
        self.median = np.nanmedian(x[::5], axis=0)
        low, high = np.nanmin(x, axis=0), np.nanmax(x, axis=0)
        self.log = np.flatnonzero((low >= 0) & (high > 50))
        self.mean, self.scale = 0.0, 1.0
        total = square = 0
        for lo in range(0, len(x), chunk):
            z = np.where(np.isnan(x[lo:lo+chunk]), self.median, x[lo:lo+chunk]).astype(np.float64)
            z[:, self.log] = np.log1p(z[:, self.log])
            total, square = total+z.sum(0), square+(z**2).sum(0)
        self.mean = total/len(x)
        self.scale = np.sqrt(np.maximum(square/len(x)-self.mean**2, 1e-12))
        self.scale[self.scale < 1e-5] = 1.0
        d = x.shape[1]+1
        beta = np.zeros(d)
        beta[-1] = np.log(y.mean()/(1-y.mean()))
        ridge = np.r_[np.full(d-1, self.l2), 0.0]
        for _ in range(self.steps):
            hessian, gradient = np.diag(ridge), -ridge*beta
            for lo in range(0, len(x), chunk):
                z = np.c_[self.transform(x[lo:lo+chunk]), np.ones(len(x[lo:lo+chunk]))]
                p = 1/(1+np.exp(-(z @ beta)))
                gradient = gradient + z.T @ (y[lo:lo+chunk]-p)
                hessian = hessian + (z*(p*(1-p))[:, None]).T @ z
            step = np.linalg.solve(hessian, gradient)
            beta = beta+step
            if np.abs(step).max() < 1e-6:
                break
        self.beta = beta
        return self

    def predict(self, x):
        return 1/(1+np.exp(-(self.transform(x) @ self.beta[:-1]+self.beta[-1])))


def fit_logistic(data, feature_set, last_day):
    x, y = data.train(feature_set, last_day)
    started = time.perf_counter()
    model = Logistic().fit(x, y)
    return model, time.perf_counter()-started, len(y)


def predict(data, model, feature_set, name, rounds=None):
    x, idx = data.open(name), data.index(feature_set)
    out = []
    for lo in range(0, len(x), DAY):
        block = np.ascontiguousarray(x[lo:lo+DAY][:, idx])
        out.append(model.predict(block) if isinstance(model, Logistic) else
                   model.predict(block, num_iteration=rounds, num_threads=8))
    return np.concatenate(out)


# ---------- Eksperimen ----------

def tune(data, out):
    """Pengaturan pohon dipilih pada hari 141-160. Validasi hari 161-180 tidak disentuh."""
    valid, rows = data.info("internal"), []
    for name, params in TRIALS.items():
        model, seconds, n = fit_tree(data, "B-besar", 140, params, max(CHECKPOINTS))
        for trees in CHECKPOINTS:
            score = evaluate(valid, original_scale(predict(data, model, "B-besar", "internal", trees)))[0]
            rows.append(dict(setting=name, trees=trees, train_rows=n, seconds=round(seconds, 1), **score))
        print(name, max((r["recall"], r["trees"]) for r in rows if r["setting"] == name), flush=True)
        del model
        gc.collect()
    pl.DataFrame(rows).write_csv(out/"tuning.csv")
    # Rerata dua metrik ternormalisasi menahan pilihan yang menang karena derau satu metrik.
    best = max(rows, key=lambda r: (round(r["recall"], 4), r["ap"]))
    return best["setting"], best["trees"]


def quota_table(ranked, limits=(50, 100, 150, 250, 400, 600, 1000)):
    positives = int(ranked["is_fraud"].sum())
    rows, previous = [], (0, 0)
    for k in limits:
        tp = int(ranked.filter(pl.col("rank") <= k)["is_fraud"].sum())
        reviewed = 20*k
        rows.append(dict(quota=k, tp=tp, fp=reviewed-tp, fn=positives-tp, precision=tp/reviewed,
                         recall=tp/positives, marginal_precision=(tp-previous[0])/(reviewed-previous[1])))
        previous = (tp, reviewed)
    return rows


def day_bootstrap(a, b, repeats=5000):
    """Selang 95% selisih temuan per 20 hari. Unit yang diambil ulang adalah hari."""
    diff = np.array([r["tp"] for r in b])-np.array([r["tp"] for r in a])
    rng = np.random.default_rng(SEED)
    total = diff[rng.integers(len(diff), size=(repeats, len(diff)))].sum(1)
    return int(diff.sum()), *np.percentile(total, [2.5, 97.5]).round(1).tolist()


def explain(data, model, feature_set, ranked, out):
    """Satu alarm palsu berperingkat teratas dan satu fraud yang paling jauh dari antrean."""
    false = ranked.filter((pl.col("is_fraud") == 0) & (pl.col("rank") <= 250)).sort(
        ["probability", "event_id"], descending=[True, False]).row(0, named=True)
    missed = ranked.filter(pl.col("is_fraud") == 1).sort(
        ["probability", "event_id"]).row(0, named=True)
    info, x, idx = data.info("validation"), data.open("validation"), data.index(feature_set)
    rows = []
    for kind, case in (("alarm_palsu", false), ("fraud_terlewat", missed)):
        at = info.with_row_index().filter(pl.col("event_id") == case["event_id"])["index"][0]
        values = np.ascontiguousarray(x[at:at+1][:, idx])
        impact = model.predict(values, pred_contrib=True)[0]
        for j in np.argsort(-np.abs(impact[:-1]), kind="stable")[:6]:
            rows.append(dict(kind=kind, day=case["day"], event_id=case["event_id"], rank=case["rank"],
                             probability=case["probability"], feature=data.columns[feature_set][j],
                             value=float(values[0, j]), contribution=float(impact[j])))
    pl.DataFrame(rows).write_csv(out/"examples.csv")


def calibrate(ranked, out):
    p, y = ranked["probability"].to_numpy(), ranked["is_fraud"].to_numpy()
    rows = [dict(bin=i, rows=len(part), predicted=float(p[part].mean()), observed=float(y[part].mean()))
            for i, part in enumerate(np.array_split(np.argsort(p, kind="stable"), 10))]
    pl.DataFrame(rows).write_csv(out/"calibration.csv")


def value_check(data, ranked):
    """Nilai rupiah fraud yang terjaring. Recall menghitung kasus dan tidak melihat nominal."""
    amount = data.open("validation")[:, data.position["amount_rp"]].astype(np.float64)
    table = ranked.join(data.info("validation").select("event_id").with_columns(pl.Series("amount", amount)),
                        on="event_id", how="left", validate="1:1").filter(pl.col("is_fraud") == 1)
    caught, missed = table.filter(pl.col("rank") <= 250), table.filter(pl.col("rank") > 250)
    big = missed.sort(["amount", "event_id"], descending=[True, False]).row(0, named=True)
    return dict(recall_rp=float(caught["amount"].sum()/table["amount"].sum()),
                missed_rp=float(missed["amount"].sum()), median_caught=float(caught["amount"].median()),
                median_missed=float(missed["amount"].median()),
                largest_missed=dict(day=big["day"], event_id=big["event_id"], rank=big["rank"],
                                    amount_rp=big["amount"], probability=big["probability"]))


def run(root, source, out):
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    status = out/"status.json"
    status.write_text('{"passed": false}', encoding="utf-8")
    cache = out/"cache"
    data = Data(cache, build(root, source, cache))
    setting, trees = tune(data, out)
    print("Pengaturan terpilih", setting, trees, flush=True)
    valid = data.info("validation")
    require(valid["is_fraud"].sum() == 5643 and valid.height == 500000, "Validasi harus utuh")
    rows, daily, scores = [], {}, {}

    def record(model, feature_set, setting_text, seconds, n, probability):
        name = f"{model} {feature_set}"
        result, days, ranked = evaluate(valid, probability)
        rows.append(dict(model=model, feature_set=feature_set,
                         features=len(data.columns[feature_set]), setting=setting_text, train_rows=n,
                         train_seconds=round(seconds, 1), **result))
        daily[name], scores[name] = days, probability
        print(name, round(result["recall"], 4), round(result["ap"], 5), round(seconds, 1), flush=True)
        return ranked

    ranks, models = {}, {}
    for feature_set in SETS:
        model, seconds, n = fit_logistic(data, feature_set, 160)
        p = original_scale(predict(data, model, feature_set, "validation"))
        ranks["Regresi logistik "+feature_set] = record("Regresi logistik", feature_set, "L2 20, Newton",
                                                         seconds, n, p)
        model, seconds, n = fit_tree(data, feature_set, 160, TRIALS[setting], trees)
        p = original_scale(predict(data, model, feature_set, "validation"))
        ranks["LightGBM "+feature_set] = record("LightGBM", feature_set, f"{setting}, {trees} pohon",
                                                 seconds, n, p)
        models[feature_set] = model
        gc.collect()
    # Gabungan pada skala log-odds dengan bobot sama, tanpa parameter yang dipelajari di validasi.
    for feature_set in SETS:
        parts = [np.log(p/(1-p)) for p in (np.clip(scores[f"{m} {feature_set}"], 1e-9, 1-1e-9)
                                           for m in ("LightGBM", "Regresi logistik"))]
        ranks["Gabungan "+feature_set] = record("Gabungan", feature_set, "rerata log-odds", sum(
            r["train_seconds"] for r in rows if r["feature_set"] == feature_set), n,
            1/(1+np.exp(-np.mean(parts, axis=0))))
    pl.DataFrame(rows).write_csv(out/"scores.csv")
    best = max(rows, key=lambda r: (r["recall"], r["ap"], -r["features"]))
    name = f"{best['model']} {best['feature_set']}"
    pl.DataFrame([dict(model=k, **d) for k, days in daily.items() for d in days]).write_csv(out/"daily.csv")
    pl.DataFrame(quota_table(ranks[name])).write_csv(out/"quota.csv")
    ranks[name].write_parquet(out/"validation.parquet")
    gaps = []
    for a, b in (("LightGBM A", "LightGBM B"), ("LightGBM B", "LightGBM B-besar"),
                 ("LightGBM B-kecil", "LightGBM B-besar"),
                 ("Regresi logistik B-besar", "LightGBM B-besar"),
                 ("LightGBM B-besar", "Gabungan B-besar"),
                 ("Regresi logistik B", "LightGBM B"), ("LightGBM B", "Gabungan B")):
        gap, low, high = day_bootstrap(daily[a], daily[b])
        gaps.append(dict(first=a, second=b, tp_gap=gap, low=low, high=high))
    pl.DataFrame(gaps).write_csv(out/"gaps.csv")
    tree_set = best["feature_set"]
    explain(data, models[tree_set], tree_set, ranks["LightGBM "+tree_set], out)
    calibrate(ranks[name], out)
    amount = value_check(data, ranks[name])
    # Recall tertinggi yang mungkin karena sebagian hari memiliki lebih dari 250 fraud.
    ceiling = sum(min(d["fraud"], 250) for d in daily[name])/sum(d["fraud"] for d in daily[name])
    del models
    gc.collect()

    # Refit hari 1-180 dengan rancangan yang sudah dikunci, lalu prediksi hari 181-200 satu kali.
    parts, refit = [], 0.0
    if best["model"] != "Regresi logistik":
        model, seconds, n = fit_tree(data, tree_set, 180, TRIALS[setting], trees)
        model.save_model(str(out/"model_fraud.txt"))
        parts.append(original_scale(predict(data, model, tree_set, "test")))
        refit += seconds
    if best["model"] != "LightGBM":
        model, seconds, n = fit_logistic(data, tree_set, 180)
        np.savez(out/"model_logistik.npz", **{k: getattr(model, k) for k in
                                                ("median", "log", "mean", "scale", "beta")})
        parts.append(original_scale(predict(data, model, tree_set, "test")))
        refit += seconds
    if len(parts) == 2:
        logits = [np.log(q/(1-q)) for q in (np.clip(p, 1e-9, 1-1e-9) for p in parts)]
        final = 1/(1+np.exp(-np.mean(logits, axis=0)))
    else:
        final = parts[0]
    test = data.info("test")
    require("is_fraud" not in test.columns and len(final) == 500000, "Uji tidak boleh berlabel")
    pl.DataFrame(dict(event_id=test["event_id"], probability=final)).sort("event_id").write_csv(
        out/"prediksi_klasifikasi.csv")
    summary = dict(passed=True, best=best, amount=amount, ceiling=ceiling, setting=setting, trees=trees, refit_rows=n,
                   refit_seconds=round(refit, 1), keep=KEEP, seed=SEED,
                   train_positives=int(data.y[data.day <= 160].sum()), test_mean=float(final.mean()),
                   python=platform.python_version(), cpu=platform.processor(), lightgbm=lgb.__version__,
                   seconds=round(time.perf_counter()-started, 1))
    status.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Model Fraud", name, "selesai", summary["seconds"], "detik", flush=True)


if __name__ == "__main__":
    from handoff import OUT, SOURCE
    run(OUT, SOURCE, Path(OUT).parent/"hasil_kelompok"/"fraud")
