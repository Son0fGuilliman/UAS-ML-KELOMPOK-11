"""Tugas 3. Clustering, stabilitas, validasi hari 541-630, profil dan cluster.csv.

Metrik utama adalah R2 masa depan gabungan. Lihat `future_score`. Resep dan jumlah segmen dipilih
dari hari 1-450 dengan penilaian hari 451-540, lalu ditulis ke selection.json. Hari 541-630 baru
dibaca setelah itu untuk menilai segmen yang dibentuk dari hari 1-540. Semua kandidat dinilai pada
60.000 pelanggan yang sama sehingga representasi yang berbeda skala tetap dapat dibandingkan.
"""
import gc
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from checks import require
from handoff import customers, read_json
from segment_actions import action_table
from segment_habits import (ACTIVITY, FUTURE_HABITS, HABITS, ID, N, NAMES, future_habits, habit_table,
                            order_counts, standardize)
from segment_past import OUTCOMES, PAST, build
from segment_reduce import umap_matrix
from segment_variables import RFM, derive, preprocess

SEED = 42
SAMPLE, GMM_FIT, WARD_FIT, UMAP_FIT, SILHOUETTE = 60000, 20000, 6000, 12000, 5000
COUNTS, FINE_COUNTS = (4, 8, 12), (5, 6, 7, 8, 9, 10, 11, 12)
# Stabilitas diukur pada REPEATS subsampel acak SHARE dari seluruh pelanggan. Syaratnya memakai ARI
# terendah karena dua solusi yang bergantian muncul tersembunyi di balik rerata.
MIN_SHARE, MIN_STABILITY, REPEATS, SHARE = 0.02, 0.80, 8, 0.5
# Banyak titik awal pada sampel kecil mencegah optimum lokal terbaca sebagai segmen yang tidak stabil.
STARTS, START_ROWS = 30, 40000
# Bobot blok menyamakan total varians tujuh fitur aktivitas dan enam belas fitur kebiasaan.
BLOCK = np.r_[np.full(len(ACTIVITY), np.sqrt(len(HABITS)/len(ACTIVITY))), np.ones(len(HABITS))]


def segment_r2(labels, target, seed=SEED):
    """Rerata segmen dipelajari di separuh pelanggan dan diuji pada separuh lain, lalu ditukar."""
    half = np.random.default_rng(seed).random(len(labels)) < .5
    k, scores = labels.max()+1, []
    for fit in (half, ~half):
        test = ~fit
        size = np.bincount(labels[fit], minlength=k)
        mean = np.stack([np.bincount(labels[fit], y[fit], minlength=k) for y in target.T], axis=1)
        mean = np.where(size[:, None] > 0, mean/np.maximum(size, 1)[:, None], target[fit].mean(0))
        error = ((target[test]-mean[labels[test]])**2).sum(0)
        scores.append(1-error/((target[test]-target[fit].mean(0))**2).sum(0))
    return np.mean(scores, axis=0)


def future_score(labels, spending, habit_rows, habits):
    """Rerata dua kelompok hasil. Belanja mencakup semua orang, kebiasaan hanya yang cukup teramati."""
    a, b = segment_r2(labels, spending), segment_r2(labels[habit_rows], habits[habit_rows])
    return dict(score=float((a.mean()+b.mean())/2), r2_spending=float(a.mean()), r2_habits=float(b.mean()),
                **{"r2_"+k: float(v) for k, v in zip(OUTCOMES, a)},
                **{"r2_"+k: float(v) for k, v in zip(FUTURE_HABITS, b)})


def together(first, second):
    """Porsi pasangan yang satu segmen pada `first` dan tetap satu segmen pada `second`."""
    table = np.zeros((first.max()+1, second.max()+1))
    np.add.at(table, (first, second), 1)
    pairs = (table*(table-1)).sum()
    size = table.sum(1)
    return float(pairs/(size*(size-1)).sum())


def nearest(x, centers):
    out = np.empty(len(x), np.int32)
    for lo in range(0, len(x), 100000):
        block = x[lo:lo+100000]
        out[lo:lo+100000] = ((block**2).sum(1)[:, None]-2*block @ centers.T+(centers**2).sum(1)).argmin(1)
    return out


def cluster(x, algorithm, k, seed=SEED):
    """Latih satu algoritme. GMM dan Ward memakai sampel, lalu semua baris diberi label."""
    x = np.asarray(x, np.float64)
    if algorithm == "KMeans":
        return KMeans(k, n_init=3, random_state=seed).fit_predict(x)
    rows = np.random.default_rng(seed).permutation(len(x))
    if algorithm == "GMM":
        model = GaussianMixture(k, covariance_type="full", reg_covar=1e-3, max_iter=300, random_state=seed)
        return model.fit(x[rows[:GMM_FIT]]).predict(x)
    fit = x[rows[:WARD_FIT]]
    labels = AgglomerativeClustering(k, linkage="ward").fit_predict(fit)
    return nearest(x, np.stack([fit[labels == i].mean(0) for i in range(k)]))


class Axes:
    """Sumbu ruang clustering. Tanpa `components` sumbunya tetap fitur berskala, selain itu PCA."""

    def __init__(self, x, components=None):
        self.pca = None if components is None else PCA(components, svd_solver="full").fit(x.astype(np.float64))

    def forward(self, x):
        return x if self.pca is None else self.pca.transform(x).astype(np.float32)

    def back(self, centers):
        """Pusat pada ruang ini ditulis kembali sebagai nilai fitur berskala."""
        return centers if self.pca is None else self.pca.inverse_transform(centers)


def experiments(x, z, future, out):
    """Semua kandidat pada snapshot hari 450, dinilai dengan hari 451-540.

    `x` matriks tahap 5 (tiga kolom pertama RFM) dan `z` fitur kebiasaan, keduanya untuk semua pelanggan.
    """
    rng = np.random.default_rng(SEED)
    rows = np.sort(rng.choice(len(z), SAMPLE, replace=False))
    judge = rng.choice(SAMPLE, SILHOUETTE, replace=False)
    fit = rng.choice(SAMPLE, UMAP_FIT, replace=False)
    spending, use, habits = (f[rows] for f in future)
    spaces, sizes = {}, {}
    for name, block, share, dims in (("RFM", x[:, :3], 2, 2), ("Lengkap", x, .90, 5),
                                     ("Kebiasaan", z*BLOCK.astype(np.float32), .90, 5)):
        spaces[name, "Berskala"] = block[rows]
        flat = Axes(block, share).forward(block)
        spaces[name, "PCA"], sizes[name] = flat[rows], flat.shape[1]
        tick = time.perf_counter()
        spaces[name, "UMAP"] = umap_matrix(np.ascontiguousarray(block[rows]), fit, dims, name)[0]
        print("UMAP", name, round(time.perf_counter()-tick, 1), "detik", flush=True)
        del block, flat
    records = []

    def evaluate(feature_set, method, algorithm, k):
        x = spaces[feature_set, method]
        started = time.perf_counter()
        labels = cluster(x, algorithm, k)
        seconds = time.perf_counter()-started
        size = np.bincount(labels, minlength=k)
        found = len(np.unique(labels[judge]))
        records.append(dict(
            feature_set=feature_set, method=method, dimensions=x.shape[1], algorithm=algorithm, k=k,
            **future_score(labels, spending, use, habits),
            silhouette=float(silhouette_score(x[judge], labels[judge])) if found > 1 else None,
            smallest=float(size.min()/len(labels)), largest=float(size.max()/len(labels)),
            seconds=round(seconds, 2)))

    for feature_set, method in spaces:
        for algorithm, k in itertools.product(("KMeans", "GMM", "Ward"), COUNTS):
            evaluate(feature_set, method, algorithm, k)
        top = max((r for r in records if (r["feature_set"], r["method"]) == (feature_set, method)),
                  key=lambda r: r["score"])
        print(feature_set, method, top["algorithm"], top["k"], round(top["score"], 4), flush=True)
    best = max(records, key=lambda r: r["score"])
    recipe = best["feature_set"], best["method"], best["algorithm"]
    # Jumlah segmen diperhalus pada resep terbaik. Batas 12 menjaga jumlah tindakan tetap terkelola.
    fine = []
    for k in FINE_COUNTS:
        if not any((r["feature_set"], r["method"], r["algorithm"], r["k"]) == (*recipe, k) for r in records):
            evaluate(*recipe, k)
        fine.append(dict(next(r for r in records if (r["feature_set"], r["method"], r["algorithm"], r["k"])
                              == (*recipe, k))))
    pl.DataFrame(records, infer_schema_length=None).write_csv(out/"experiments.csv")
    return recipe, fine, int(sizes[recipe[0]])


class Final:
    """Resep terpilih pada seluruh pelanggan satu batas waktu."""

    def __init__(self, recipe, components):
        require(recipe[0] == "Kebiasaan" and recipe[1] in ("Berskala", "PCA") and recipe[2] == "KMeans",
                f"Model penuh untuk resep {recipe} belum dibuat")
        self.components = components if recipe[1] == "PCA" else None

    def space(self, z, axes=None):
        """Matriks clustering dan sumbunya. Berikan `axes` lama untuk memakai sumbu yang dibekukan."""
        block = z*BLOCK.astype(np.float32)
        axes = Axes(block, self.components) if axes is None else axes
        return axes.forward(block), axes

    def repeats(self, x, k):
        """REPEATS model dari subsampel berbeda, masing-masing memberi label semua pelanggan."""
        found = []
        for i in range(REPEATS):
            rows = np.random.default_rng(SEED+i).permutation(len(x))[:int(len(x)*SHARE)]
            model = KMeans(k, init=best_start(x[rows], k, SEED+i), n_init=1).fit(x[rows])
            centers, loss = model.cluster_centers_, model.inertia_
            found.append((loss, centers, nearest(x, centers)))
        return found

    def fit(self, x, k, start):
        """Model akhir memakai semua baris dan dimulai dari pusat `start`."""
        centers = KMeans(k, init=start, n_init=1).fit(x).cluster_centers_
        return nearest(x, centers), centers


def best_start(x, k, seed):
    """Pusat awal terbaik dari STARTS percobaan pada sampel kecil."""
    rows = np.random.default_rng(seed).permutation(len(x))[:START_ROWS]
    return KMeans(k, n_init=STARTS, random_state=seed).fit(x[rows]).cluster_centers_


def with_trend(raw, z):
    """Ruang fitur yang sama ditambah orders_trend, untuk menunjukkan akibat fitur itu."""
    trend, _ = standardize(raw["orders_trend"].to_numpy()[:, None])
    weight = np.float32(np.sqrt(len(HABITS)/(len(ACTIVITY)+1)))
    return np.column_stack([z[:, :len(ACTIVITY)]*weight, trend*weight, z[:, len(ACTIVITY):]])


def pairwise(runs):
    return [dict(first=a, second=b, ari=float(adjusted_rand_score(runs[a], runs[b])),
                 together=together(runs[a], runs[b])) for a, b in itertools.combinations(range(len(runs)), 2)]


FAVOURITE = NAMES.index("top_category_share")   # Porsi yang sudah dihaluskan ke pangsa populasi.
PROFILE = dict(orders_30d="Pesanan per 30 hari", spend_30d="Belanja per 30 hari (Rp)", recency="Hari sejak pesanan",
               avg_bill="Nilai per pesanan (Rp)", voucher_share="Porsi voucher", night_share="Porsi malam 00-06",
               avg_units="Unit per pesanan", sessions_30d="Sesi per 30 hari", no_orders="Tanpa pesanan",
               orders_trend="Tren pesanan", age_days="Lama teramati (hari)",
               cart_view_ratio="Keranjang per tampilan", top_category_share="Porsi kategori favorit")


def profile(labels, raw, z, k):
    """Median atau rerata ukuran mentah, serta rerata z tiap fitur untuk penamaan."""
    frame = raw.select(ID, *PROFILE).with_columns(pl.Series("cluster", labels))
    means = {"voucher_share", "night_share", "no_orders", "orders_trend"}
    agg = [(pl.col(c).mean() if c in means else pl.col(c).median()).alias(c) for c in PROFILE]
    table = frame.group_by("cluster").agg(pl.len().alias("customers"), *agg).sort("cluster")
    whole = frame.select(pl.lit(-1, pl.Int64).alias("cluster"), pl.len().alias("customers"), *agg)
    table = pl.concat([whole, table.with_columns(pl.col("cluster").cast(pl.Int64))])
    centers = np.stack([z[labels == i].mean(0) for i in range(k)])
    return table, centers


def rfm_twins(raw, labels, k):
    """Dua segmen dengan pusat RFM paling dekat, untuk menunjukkan apa yang tidak dilihat RFM."""
    rfm, _ = standardize(np.log1p(raw.select("recency", "frequency", "monetary").to_numpy().astype(np.float64)))
    centers = np.stack([rfm[labels == i].mean(0) for i in range(k)])
    distance = ((centers[:, None]-centers[None])**2).sum(2)**.5+np.eye(k)*1e9
    return [int(v) for v in np.unravel_index(distance.argmin(), distance.shape)], float(distance.min())


def carry(first, second, shared, k, components):
    """Latih pada snapshot pertama, bangun ulang pada snapshot kedua, hitung porsi yang tetap."""
    old, new = Axes(first, components), Axes(second, components)
    first, second = old.forward(first), new.forward(second)
    a = KMeans(k, init=best_start(first, k, SEED), n_init=1).fit(first).cluster_centers_
    b = KMeans(k, init=new.forward(old.back(a)), n_init=1).fit(second).cluster_centers_
    labels = nearest(first, a)
    return labels, float((labels == nearest(second, b)[shared]).mean())


def outcomes(table, counts, ids):
    """Tiga hasil belanja (log1p) dan empat kebiasaan pada jendela 90 hari berikutnya."""
    require(np.array_equal(table[ID].to_numpy(), ids), "Kohor evaluasi berbeda")
    raw = table.select("future_"+c for c in OUTCOMES).to_numpy()
    use, habit = future_habits(counts, ids)
    return raw, (np.log1p(raw.astype(np.float64)), use, np.column_stack([habit[k] for k in FUTURE_HABITS]))


def add_counts(a, b):
    return a[0]+b[0], {key: a[1][key]+b[1][key] for key in a[1]}


def choose(root, source, early, middle, later, out):
    """Pilih resep dan k. Fungsi ini hanya menerima data sampai hari 540."""
    table, _ = build(source, root/"segment/customers_540.parquet", out/"past")
    raw, specs = derive(table, PAST)
    ids = raw[ID].to_numpy()
    x, names, _ = preprocess(raw, specs)
    require(names[:3] == RFM, "Urutan fitur RFM berubah")
    z, _ = standardize(habit_table(raw, early)[0])
    _, future = outcomes(pl.read_parquet(out/"past/evaluation_451_540.parquet"), middle, ids)
    recipe, fine, components = experiments(x, z, future, out)
    del x
    final = Final(recipe, components)
    space, _ = final.space(z)
    for row in fine:
        k = row["k"]
        pairs = pairwise([labels for _, _, labels in final.repeats(space, k)])
        row.update(ari=float(np.mean([p["ari"] for p in pairs])), ari_min=min(p["ari"] for p in pairs),
                   together=float(np.mean([p["together"] for p in pairs])))
        print("k", k, round(row["score"], 4), "ARI", round(row["ari"], 3), "terendah", round(row["ari_min"], 3),
              flush=True)
    pl.DataFrame(fine).write_csv(out/"counts.csv")
    allowed = [r for r in fine if r["ari_min"] >= MIN_STABILITY and r["smallest"] >= MIN_SHARE]
    require(bool(allowed), "Tidak ada jumlah segmen yang stabil")
    best = max(allowed, key=lambda r: r["score"])
    # Uji fitur tren dengan data yang sama. Kedua varian memakai resep dan k terpilih.
    raw540, z540 = later
    shared = np.isin(raw540[ID].to_numpy(), ids)
    trend = {}
    for name, first, second in (("without", z*BLOCK.astype(np.float32), z540*BLOCK.astype(np.float32)),
                                ("with", with_trend(raw, z), with_trend(raw540, z540))):
        labels, same = carry(first, second, shared, best["k"], .90 if recipe[1] == "PCA" else None)
        trend[name] = dict(**future_score(labels, *future), same=same)
        print("Tren", name, round(trend[name]["score"], 4), round(same, 3), flush=True)
    lock = dict(selected_on=f"hari 1-{PAST} dinilai pada hari {PAST+1}-540", feature_set=recipe[0], method=recipe[1],
                algorithm=recipe[2], k=int(best["k"]), components=components, score=float(best["score"]),
                customers=len(ids), habit_customers=int(future[1].sum()), trend=trend)
    (out/"selection.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print("Terkunci", recipe, best["k"], flush=True)
    return lock


def run(root, source, out):
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    status = out/"status.json"
    status.write_text('{"passed": false}', encoding="utf-8")
    require(read_json(root/"segment/status.json")["passed"], "Agregasi tahap 4 belum lulus")
    past, middle = order_counts(source, 1, PAST//30), order_counts(source, PAST//30+1, 18)
    early = add_counts(past, middle)
    raw = pl.read_parquet(root/"representations/540/raw.parquet")
    ids = raw[ID].to_numpy()
    habits, population = habit_table(raw, early)
    raw = raw.with_columns(top_category_share=habits[:, FAVOURITE])
    z, scale = standardize(habits)
    lock = choose(root, source, past, middle, (raw, z), out)
    gc.collect()

    # Konfigurasi sudah terkunci. Mulai di sini hari 541-630 dibaca, hanya untuk menilai.
    recipe, k = (lock["feature_set"], lock["method"], lock["algorithm"]), lock["k"]
    final = Final(recipe, lock["components"])
    x, axes = final.space(z)
    repeated = final.repeats(x, k)
    stability = pairwise([labels for _, _, labels in repeated])
    pl.DataFrame(stability).write_csv(out/"stability.csv")
    tick = time.perf_counter()
    # Titik awal adalah pusat dari ulangan dengan galat terkecil.
    labels, base = final.fit(x, k, min(repeated, key=lambda r: r[0])[1])
    fit_seconds = time.perf_counter()-tick
    del repeated
    late = order_counts(source, 19, 21)
    outcome, future = outcomes(pl.read_parquet(root/"segment/evaluation_541_630.parquet"), late, ids)
    use = future[1]
    score = future_score(labels, *future)
    rfm = cluster(customers(540, "rfm", "scaled", root=root)[1].to_numpy(), "KMeans", k)
    rfm_score = future_score(rfm, *future)
    pl.DataFrame([dict(model="Terpilih", **score), dict(model=f"RFM KMeans {k}", **rfm_score)]).write_csv(
        out/"holdout.csv")
    print("Holdout", round(score["score"], 4), "RFM", round(rfm_score["score"], 4), flush=True)
    early_profile, _ = profile(labels, raw, z, k)
    future_rows = pl.DataFrame(dict(cluster=labels, orders=outcome[:, 0], paid=outcome[:, 1],
                                    days=outcome[:, 2])).group_by("cluster").agg(
        pl.len().alias("customers"), pl.col("orders").mean(), pl.col("paid").mean(), pl.col("days").mean(),
        (pl.col("orders") > 0).mean().alias("active")).sort("cluster")
    future_rows.write_csv(out/"future_profile.csv")
    early_profile.write_csv(out/"profile_540.csv")
    del x, raw
    gc.collect()

    # Bangun ulang untuk 500.000 pelanggan. Transformasi dan pusat dipelajari ulang pada hari 630.
    counts = add_counts(early, late)
    raw = pl.read_parquet(root/"representations/630/raw.parquet")
    late_ids = raw[ID].to_numpy()
    # Model beku: rerata penghalusan, batas ekor, skala, sumbu PCA dan pusat semuanya dari hari 540.
    still = nearest(final.space(standardize(habit_table(raw, counts, population)[0], scale)[0], axes)[0], base)
    habits, _ = habit_table(raw, counts)
    raw = raw.with_columns(top_category_share=habits[:, FAVOURITE])
    z6, _ = standardize(habits)
    x6, axes6 = final.space(z6)
    # Pusat hari 540 dipindahkan ke sumbu hari 630 sebagai titik awal agar nomor segmen tetap berarti sama.
    fresh, _ = final.fit(x6, k, axes6.forward(axes.back(base)))
    shared = np.isin(late_ids, ids)
    frozen = still[shared]
    table, centers = profile(fresh, raw, z6, k)
    table.write_csv(out/"profile_630.csv")
    moved = fresh[shared]
    drift = dict(ari=float(adjusted_rand_score(labels, moved)), same=float((labels == moved).mean()),
                 frozen_same=float((labels == frozen).mean()),
                 frozen_ari=float(adjusted_rand_score(labels, frozen)),
                 agree=float((still == fresh).mean()))
    pl.DataFrame([dict(cluster=i, customers=int((labels == i).sum()), same=float((moved[labels == i] == i).mean()),
                       frozen_same=float((frozen[labels == i] == i).mean()))
                  for i in range(k)]).write_csv(out/"moves.csv")
    twins, twin_distance = rfm_twins(raw, fresh, k)
    pl.DataFrame(centers, schema=NAMES, orient="row").with_columns(
        pl.Series("cluster", range(k))).write_csv(out/"centers_630.csv")
    pl.DataFrame({ID: ids, "cluster": labels}).write_parquet(out/"labels_540.parquet")
    submission = pl.DataFrame({ID: late_ids, "cluster": fresh}).sort(ID)
    require(submission.height == N and submission["cluster"].n_unique() == k, "Label tidak lengkap")
    submission.write_csv(out/"cluster.csv")
    size = np.bincount(fresh, minlength=k)
    print(action_table(out).select("cluster", "name", "customers", "action"), flush=True)
    summary = dict(passed=True, feature_set=recipe[0], method=recipe[1], algorithm=recipe[2], k=int(k),
                   score=score, rfm=rfm_score, ari=float(np.mean([r["ari"] for r in stability])),
                   ari_min=float(np.min([r["ari"] for r in stability])),
                   together=float(np.mean([r["together"] for r in stability])), drift=drift, trend=lock["trend"],
                   selection=lock,
                   twins=twins, twin_distance=twin_distance,
                   habit_customers=int(use.sum()), smallest=float(size.min()/N), sample=SAMPLE,
                   fit_seconds=round(fit_seconds, 1), seed=SEED, python=platform.python_version(),
                   cpu=platform.processor(), seconds=round(time.perf_counter()-started, 1))
    status.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Segmentasi selesai", summary["seconds"], "detik", flush=True)


if __name__ == "__main__":
    from handoff import BASE, OUT
    run(OUT, BASE/"datasets/Segmentasi_Mahasiswa.zip", Path(BASE)/"hasil_kelompok"/"segment")
