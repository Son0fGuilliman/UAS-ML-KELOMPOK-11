"""Tugas 2. Pembanding rata-rata empat pekan, dua regresor, ablasi, analisis kesalahan dan refit.

Metrik utama WAPE = 100 x jumlah |aktual - ramalan| / jumlah aktual pada 128.000 baris validasi.
Model belajar koreksi terhadap `dasar` (level x musim x promosi) dengan bobot dasar, sehingga
jumlah galat absolut yang diminimalkan sama dengan pembilang WAPE.
"""
import gc
import io
import json
import platform
import time
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from checks import require
from retail_features import (CATEGORICAL, DISCOUNTS, FEATURES, GROUPS, HORIZON, PAIRS, TRAIN_END,
                             VALID_END, History, Panel, forecast_rows, training)

SEED = 42
FIRST_TARGET = 64
PARAMS = dict(objective="l1", learning_rate=0.05, feature_fraction=0.7, bagging_fraction=0.6,
              bagging_freq=1, lambda_l2=5.0, max_bin=127, num_threads=8, seed=SEED,
              deterministic=True, force_col_wise=True, verbosity=-1)
TRIALS = {"31 daun": dict(num_leaves=31, min_data_in_leaf=500),
          "63 daun": dict(num_leaves=63, min_data_in_leaf=500)}
CHECKPOINTS = (100, 200, 300, 400)
SHARE = 0.5         # Setengah pasangan per pekan sasaran, diacak ulang tiap pekan.


def wape(actual, forecast):
    return float(100*np.abs(actual-forecast).sum()/actual.sum())


def scores(actual, forecast):
    error = forecast-actual
    return dict(wape=wape(actual, forecast), mae=float(np.abs(error).mean()),
                rmse=float(np.sqrt((error**2).mean())), bias=float(100*error.sum()/actual.sum()))


def fit_tree(x, y, base, setting, rounds, columns):
    idx = [FEATURES.index(c) for c in columns]
    started = time.perf_counter()
    data = lgb.Dataset(x[:, idx], y/base, weight=base, feature_name=list(columns),
                       categorical_feature=[c for c in CATEGORICAL if c in columns])
    model = lgb.train({**PARAMS, **TRIALS[setting]}, data, rounds)
    return model, time.perf_counter()-started


def tree_forecast(model, x, base, columns, rounds=None):
    idx = [FEATURES.index(c) for c in columns]
    return np.stack([np.maximum(model.predict(np.ascontiguousarray(a[:, idx]), num_iteration=rounds,
                                              num_threads=8), 0)*b for a, b in zip(x, base)])


class Ridge:
    """Regresi linear L2 pada log rasio. Median rasio dipakai agar tebakan tidak bias ke bawah."""

    def __init__(self, columns, l2=100.0):
        self.columns, self.l2 = columns, l2

    def design(self, x):
        parts = []
        for name in self.columns:
            value = x[:, FEATURES.index(name)].astype(np.float64)
            if name in CATEGORICAL:
                size = 6 if name == "category_code" else 32
                parts += [value == i for i in range(1, size)]
            elif name == "horizon":
                parts += [value == i for i in range(2, 5)]
            elif name == "discount":
                parts += [value == d for d in DISCOUNTS[1:]]
            elif name == "season_2y":
                parts += [np.where(np.isnan(value), 1, value), np.isnan(value)]
            elif "ratio" in name or name in ("product_momentum", "branch_momentum", "pair_last_year",
                                            "category_momentum", "promo_effect", "product_uplift"):
                parts.append(np.log(np.maximum(value, 1e-3)))
            else:
                parts.append(value)
        return np.column_stack(parts).astype(np.float64)

    def fit(self, x, y, base, chunk=100000):
        """Persamaan normal dihitung per potongan agar matriks rancangan tidak memenuhi RAM."""
        started = time.perf_counter()
        target, weight = np.log((y+.5)/(base+.5)), base/base.mean()
        parts = [slice(lo, lo+chunk) for lo in range(0, len(y), chunk)]
        total = square = 0
        for part in parts:
            z, w = self.design(x[part]), weight[part]
            total, square = total+w @ z, square+w @ z**2
        self.mean = total/weight.sum()
        self.scale = np.maximum(np.sqrt(np.maximum(square/weight.sum()-self.mean**2, 0)), 1e-9)
        self.start = np.average(target, weights=weight)
        gram, moment = self.l2*np.eye(len(self.mean)), 0
        for part in parts:
            z = (self.design(x[part])-self.mean)/self.scale
            gram += z.T @ (z*weight[part][:, None])
            moment = moment+z.T @ (weight[part]*(target[part]-self.start))
        self.beta = np.linalg.solve(gram, moment)
        # Pengali tunggal peminim galat absolut pada data latih (median berbobot rasio).
        raw = np.concatenate([np.exp(self.start+((self.design(x[p])-self.mean)/self.scale) @ self.beta)
                              * base[p] for p in parts])
        order = np.argsort(y/raw)
        cumulative = np.cumsum(raw[order])
        self.factor = float((y/raw)[order][np.searchsorted(cumulative, cumulative[-1]/2)])
        return time.perf_counter()-started

    def forecast(self, x, base):
        return np.stack([np.exp(self.start+((self.design(a)-self.mean)/self.scale) @ self.beta)*b*self.factor
                         for a, b in zip(x, base)])


def tune(panel, out):
    """Pilih daun dan jumlah pohon pada titik asal 6 Oktober 2024. Target November belum dibuka."""
    origin = TRAIN_END-HORIZON
    history = History(panel, origin)
    x, y, base = training(history, FIRST_TARGET, origin, SHARE)
    xv, bv = forecast_rows(history, origin)
    actual, rows = panel.unit[:, origin+1:origin+5].T.astype(np.float64), []
    for name in TRIALS:
        model, seconds = fit_tree(x, y, base, name, max(CHECKPOINTS), FEATURES)
        for trees in CHECKPOINTS:
            rows.append(dict(setting=name, trees=trees, seconds=round(seconds, 1),
                             **scores(actual, tree_forecast(model, xv, bv, FEATURES, trees))))
        print(name, min((round(r["wape"], 3), r["trees"]) for r in rows if r["setting"] == name), flush=True)
    pl.DataFrame(rows).write_csv(out/"tuning.csv")
    best = min(rows, key=lambda r: r["wape"])
    return best["setting"], best["trees"]


def slices(panel, actual, forecasts, slow):
    """Kesalahan terpisah untuk produk lambat, pekan promo, kategori dan pekan."""
    window = slice(TRAIN_END+1, VALID_END+1)
    promo = ((panel.discount[:, window] > 0) | (panel.display[:, window] > 0)).T
    slow = np.repeat(slow[None], HORIZON, 0)
    groups = {"Lambat": slow, "Tidak lambat": ~slow, "Promo": promo, "Tanpa promo": ~promo,
              "Lambat dan promo": slow & promo}
    for h in range(HORIZON):
        groups["Pekan "+str(panel.weeks[TRAIN_END+1+h])] = np.arange(HORIZON)[:, None] == h
    for i, name in enumerate(panel.kategori_names):
        groups["Kategori "+str(name)] = np.repeat((panel.kategori == i)[None], HORIZON, 0)
    rows = []
    for name, mask in groups.items():
        mask = np.broadcast_to(mask, actual.shape)
        for model, forecast in forecasts.items():
            rows.append(dict(group=name, model=model, rows=int(mask.sum()),
                             mean_unit=float(actual[mask].mean()), **scores(actual[mask], forecast[mask])))
    return rows


def restock(panel, source, forecast, errors, out):
    """Latihan opsional. Satu pesanan karton penuh, dinilai dengan skenario galat validasi."""
    with zipfile.ZipFile(source) as archive:
        stock = pl.read_csv(io.BytesIO(archive.read("stok.csv")))
    table = panel.pairs.select("cabang", "produk").join(stock, on=["cabang", "produk"], how="left",
                                                          validate="1:1", maintain_order="left")
    require(not table["stok_awal"].null_count(), "Stok tidak lengkap")
    start, box = (table[c].to_numpy().astype(np.float64) for c in ("stok_awal", "isi_karton"))
    total = forecast.sum(0)
    # Rasio permintaan aktual terhadap ramalan pada validasi, menurut kelompok volume.
    bins = np.digitize(total, np.quantile(total, [.2, .4, .6, .8]))
    scale_bins = np.digitize(errors[1], np.quantile(errors[1], [.2, .4, .6, .8]))
    rng, rows, orders = np.random.default_rng(SEED), [], {}
    draws = 40
    demand = np.empty((draws, PAIRS))
    for b in range(5):
        ratio = errors[0][scale_bins == b]/np.maximum(errors[1][scale_bins == b], .5)
        demand[:, bins == b] = rng.choice(ratio, (draws, int((bins == b).sum())))*total[bins == b]
    # Rasio biaya 4.000 : 1.000 menempatkan target layanan pada kuantil 0,8.
    safety = np.array([np.quantile(errors[0][scale_bins == b]/np.maximum(errors[1][scale_bins == b], .5), .8)
                       for b in range(5)])[bins]
    for name, need in (("Tanpa stok pengaman", total), ("Kuantil 0,8 galat validasi", total*safety)):
        order = np.ceil(np.maximum(need-start, 0)/box)*box
        left = start+order-demand
        cost = np.where(left > 0, 1000*left, -4000*left).sum(1)
        rows.append(dict(policy=name, ordered_units=float(order.sum()), cost_mean=float(cost.mean()),
                         cost_p95=float(np.quantile(cost, .95)), leftover=float(np.maximum(left, 0).sum(1).mean()),
                         unmet=float(np.maximum(-left, 0).sum(1).mean())))
        orders[name] = order
    pl.DataFrame(rows).write_csv(out/"restock.csv")
    table.with_columns(pl.Series("ramalan_4_pekan", total),
                       pl.Series("pesanan", orders["Kuantil 0,8 galat validasi"])).write_csv(out/"pesanan.csv")


def run(source, out):
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    status = out/"status.json"
    status.write_text('{"passed": false}', encoding="utf-8")
    panel = Panel(source)
    setting, trees = tune(panel, out)
    gc.collect()
    history = History(panel, TRAIN_END)
    xv, bv = forecast_rows(history, TRAIN_END)
    actual = panel.unit[:, TRAIN_END+1:VALID_END+1].T.astype(np.float64)
    baseline = np.repeat(panel.unit[:, TRAIN_END-3:TRAIN_END+1].mean(1, dtype=np.float64)[None], HORIZON, 0)
    x, y, base = training(history, FIRST_TARGET, TRAIN_END, SHARE)
    print("Baris latih", len(y), flush=True)
    forecasts, rows = {"Rerata 4 pekan": baseline, "Level x musim x promo": bv}, []

    def add(name, features, setting_text, seconds, n, forecast):
        forecasts[name] = forecast
        rows.append(dict(model=name, features=features, setting=setting_text, train_rows=n,
                         train_seconds=round(seconds, 1), **scores(actual, forecast)))
        print(name, round(rows[-1]["wape"], 3), round(seconds, 1), flush=True)

    add("Rerata 4 pekan", 1, "pembanding wajib", 0, 0, baseline)
    add("Level x musim x promo", 0, "rumus, tanpa pembelajaran koreksi", 0, 0, bv)
    ridge = Ridge(FEATURES)
    seconds = ridge.fit(x, y, base)
    add("Ridge log", len(FEATURES), "L2 100", seconds, len(y), ridge.forecast(xv, bv))
    text = f"L1, {setting}, {trees} pohon"
    model, seconds = fit_tree(x, y, base, setting, trees, FEATURES)
    add("LightGBM", len(FEATURES), text, seconds, len(y), tree_forecast(model, xv, bv, FEATURES))
    gain = sorted(zip(FEATURES, model.feature_importance("gain")), key=lambda r: -r[1])
    pl.DataFrame([dict(feature=f, gain=float(g)) for f, g in gain]).write_csv(out/"importance.csv")

    # Ablasi. Dasar ikut dibangun tanpa kelompok itu agar informasinya benar-benar hilang.
    ablation = []
    for group in ("rencana", "musim", "agregat"):
        columns = [f for f in FEATURES if f not in GROUPS[group]]
        xa, ba, xb, bb = x, base, xv, bv
        if group in ("rencana", "musim"):
            key = "promo_effect" if group == "rencana" else "season_ratio"
            j = FEATURES.index(key)
            ba, bb = base/x[:, j], bv/xv[:, :, j]
        m, seconds = fit_tree(xa, y, ba, setting, trees, columns)
        result = scores(actual, tree_forecast(m, xb, bb, columns))
        ablation.append(dict(removed=group, features=len(columns), train_seconds=round(seconds, 1), **result,
                             wape_change=result["wape"]-rows[-1]["wape"]))
        print("Tanpa", group, round(result["wape"], 3), flush=True)
    pl.DataFrame(ablation).write_csv(out/"ablation.csv")
    pl.DataFrame(rows).write_csv(out/"scores.csv")
    candidates = {r["model"]: r["wape"] for r in rows if r["model"] in ("Ridge log", "LightGBM")}
    best = min(candidates, key=candidates.get)
    forecast = forecasts[best]

    # Produk lambat: rerata penjualan 52 pekan terakhir data latih paling banyak lima unit per pekan.
    yearly = panel.unit[:, TRAIN_END-51:TRAIN_END+1].mean(1)
    slow = yearly <= 5
    pl.DataFrame(slices(panel, actual, {k: forecasts[k] for k in ("Rerata 4 pekan", best)}, slow)).write_csv(
        out/"slices.csv")
    error = np.abs(forecast-actual)
    h, i = np.unravel_index(error.argmax(), error.shape)
    t = TRAIN_END+1+h
    share = np.sort(error.ravel())[::-1]
    miss = dict(week=str(panel.weeks[t]), branch=str(panel.cabang_names[panel.cabang[i]]),
                product=str(panel.produk_names[panel.produk[i]]), category=str(panel.kategori_names[panel.kategori[i]]),
                actual=float(actual[h, i]), forecast=float(forecast[h, i]), baseline=float(baseline[h, i]),
                discount=float(panel.discount[i, t]), display=int(panel.display[i, t]), event=int(panel.event[i, t]),
                recent=panel.unit[i, TRAIN_END-7:TRAIN_END+1].tolist(), week_wape=wape(actual[h], forecast[h]),
                share_of_error=float(error.max()/error.sum()), top1pct_share=float(
                    share[:len(share)//100].sum()/share.sum()),
                wape_without=float(100*(error.sum()-error.max())/(actual.sum()-actual[h, i])),
                rmse_without=float(np.sqrt(((error**2).sum()-error.max()**2)/(error.size-1))))
    # Kasus ketika WAPE tampak baik karena kesalahan produk kecil tenggelam.
    low = np.repeat(slow[None], HORIZON, 0)
    miss.update(slow_pairs=int(slow.sum()), slow_wape=wape(actual[low], forecast[low]),
                slow_unit_share=float(actual[low].sum()/actual.sum()), zero_rows=int((actual == 0).sum()),
                zero_forecast_mean=float(forecast[actual == 0].mean()))
    (out/"miss.json").write_text(json.dumps(miss, indent=2, ensure_ascii=False), encoding="utf-8")
    pl.DataFrame(dict(id=panel.id[:, :HORIZON].T.ravel(), actual=actual.ravel(),
                      forecast=forecast.ravel(), baseline=baseline.ravel())).write_parquet(out/"validation.parquet")
    del x, y, base
    gc.collect()

    # Refit sampai 1 Desember. Fitur dan level memakai batas waktu yang sama untuk keempat pekan.
    history = History(panel, VALID_END)
    xt, bt = forecast_rows(history, VALID_END)
    x, y, base = training(history, FIRST_TARGET, VALID_END, SHARE)
    if best == "LightGBM":
        model, refit = fit_tree(x, y, base, setting, trees, FEATURES)
        model.save_model(str(out/"model_ritel.txt"))
        final = tree_forecast(model, xt, bt, FEATURES)
    else:
        ridge = Ridge(FEATURES)
        refit = ridge.fit(x, y, base)
        final = ridge.forecast(xt, bt)
    require(np.isfinite(final).all() and final.min() >= 0, "Ramalan tidak sah")
    answer = pl.DataFrame(dict(id=panel.id[:, HORIZON:].T.ravel(), unit=final.ravel().round(4)))
    ordered = panel.template.select("id").join(answer, on="id", how="left", validate="1:1", maintain_order="left")
    require(not ordered["unit"].null_count() and ordered.height == 128000, "ID uji tidak lengkap")
    ordered.write_csv(out/"prediksi_regresi.csv")
    restock(panel, source, final, (actual.sum(0), forecast.sum(0)), out)
    summary = dict(passed=True, best=best, setting=setting, trees=trees, refit_rows=len(y),
                   refit_seconds=round(refit, 1), promo_multipliers=np.exp(history.beta).round(4).tolist(),
                   test_week_totals=final.sum(1).round(0).tolist(), valid_week_totals=actual.sum(1).tolist(),
                   season_last_week=float(history.season(155, VALID_END).mean()), seed=SEED, share=SHARE,
                   python=platform.python_version(), cpu=platform.processor(), lightgbm=lgb.__version__,
                   seconds=round(time.perf_counter()-started, 1))
    status.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Ritel selesai", summary["seconds"], "detik", flush=True)


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[2]
    run(base_dir/"datasets/Ritel_Mahasiswa.zip", base_dir/"hasil_kelompok/retail")
