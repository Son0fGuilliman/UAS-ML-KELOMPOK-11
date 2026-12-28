"""Validasi matriks dan kualitas geometri pada sampel di luar fit UMAP."""
import json

import numpy as np
import polars as pl
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness

from checks import require
from segment_reduce import CHECK_SIZE, FIT_SIZE, SEED, samples, unique_rows
from segment_variables import ID, RFM, derive, preprocess


def geometry(original, reduced, k=15):
    """Kepercayaan tetangga, irisan k-NN dan urutan jarak pasangan acak."""
    require(len(original) == len(reduced), "Ukuran sampel tidak cocok")
    x = np.asarray(original, np.float64)
    y = np.asarray(reduced, np.float64)
    score = float(trustworthiness(x, y, n_neighbors=k))

    def neighbors(matrix):
        dist = cdist(matrix, matrix)
        np.fill_diagonal(dist, np.inf)
        return np.argsort(dist, kind="stable", axis=1)[:, :k].copy()

    ref, target = neighbors(x), neighbors(y)
    shared = (ref[:, :, None] == target[:, None, :]).any(axis=2).mean()
    rng = np.random.default_rng(SEED)
    a = rng.integers(len(x), size=50000)
    b = (a + rng.integers(1, len(x), size=len(a))) % len(x)
    dx = np.linalg.norm(x[a]-x[b], axis=1)
    dy = np.linalg.norm(y[a]-y[b], axis=1)
    rho = float(spearmanr(dx, dy).statistic)
    require(np.isfinite([score, shared, rho]).all(), "Skor geometri tidak valid")
    return dict(trustworthiness_15=score, overlap_15=float(shared), spearman=rho)


def verify_snapshot(source, folder, cutoff):
    info = json.loads((folder / "run.json").read_text())
    table = pl.read_parquet(source / f"customers_{cutoff}.parquet")
    raw = pl.read_parquet(folder / "raw.parquet")
    ids = table[ID]
    require(raw[ID].equals(ids) and ids.n_unique() == info["rows"], "ID berubah")
    require(raw["frequency"].equals(table["orders"]) and raw["monetary"].equals(table["paid_rp"]),
            "F atau M berubah")
    recency = np.where(table["orders"].to_numpy() == 0, cutoff+1,
                       cutoff-table["last_order_day"].to_numpy())
    require(np.array_equal(raw["recency"].to_numpy(), recency), "Recency salah")
    require((raw["no_orders"] == 1).equals(table["orders"] == 0), "Flag tanpa pesanan salah")
    require((raw["no_sessions"] == 1).equals(table["sessions"] == 0), "Flag tanpa sesi salah")
    require((raw["no_reviews"] == 1).equals(table["reviews"] == 0), "Flag ulasan salah")
    for c in ("orders_trend", "spend_trend", "sessions_trend"):
        require(raw[c].is_between(-1, 1).all() and
                (raw[c].filter(table["observed_days"] < 180) == 0).all(), f"Tren salah {c}")
    records = json.loads((folder / "parameters.json").read_text(encoding="utf-8"))
    rebuilt, specs = derive(table, cutoff)
    require(raw.equals(rebuilt), "Fitur mentah berubah")
    del rebuilt, table
    fit, test = samples(len(raw))
    require(len(np.intersect1d(fit, test)) == 0 and len(fit) == FIT_SIZE and
            len(test) == CHECK_SIZE, "Pemisahan sampel gagal")
    for name, index in [("sample_fit", fit), ("sample_check", test)]:
        require(ids.gather(index).equals(pl.read_parquet(folder / f"{name}.parquet")[ID]),
                "ID sampel salah")
    restored, cols, _ = preprocess(raw, specs, frozen=records)
    del raw
    metrics = []
    for key in ("rfm", "full"):
        group = info[key]
        chosen = RFM if key == "rfm" else cols
        scaled = pl.read_parquet(folder / f"{key}_scaled.parquet")
        require(scaled.columns == [ID, *chosen] and scaled[ID].equals(ids), "Kolom scaled salah")
        x = scaled.select(chosen).to_numpy()
        require(np.array_equal(x, restored[:, :len(chosen)]), "Parameter tidak mereproduksi hasil")
        require(np.isfinite(x).all() and not sum(scaled.null_count().row(0)), "Matriks scaled invalid")
        unique, inverse = unique_rows(x)
        require(group["umap"]["unique_inputs"] == len(unique), "Jumlah profil unik berbeda")
        for method in ("pca", "umap"):
            frame = pl.read_parquet(folder / f"{key}_{method}.parquet")
            require(frame[ID].equals(ids) and frame.width == 1+group[method+"_dim"], "ID/dimensi berubah")
            y = frame.drop(ID).to_numpy()
            require(y.dtype == np.float32 and np.isfinite(y).all(), "Nilai reduksi salah")
            require(np.allclose(y, y[unique][inverse], rtol=1e-6, atol=1e-6),
                    "Profil identik mendapat koordinat berbeda")
            if method == "pca":
                with np.load(folder / f"{key}_pca.npz") as p:
                    for start in range(0, len(x), 25000):
                        sl = slice(start, start+25000)
                        direct = (x[sl]-p["mean"]) @ p["components"].T
                        require(np.allclose(direct, y[sl], atol=1e-5, rtol=1e-6), "PCA berbeda")
            quality = geometry(x[test], y[test])
            if key == "full" and method == "pca":
                count = group["umap_dim"]
                diagnostic = geometry(x[test], y[test, :count])
                with np.load(folder / "full_pca.npz") as params:
                    share = float(params["explained_variance_ratio"][:count].sum())
                pl.DataFrame([dict(cutoff=cutoff, pca_dimensions=count, variance=share,
                                   **diagnostic)]).write_csv(folder / "matched_pca.csv")
            metrics.append(dict(cutoff=cutoff, feature_set=key, method=method,
                                rows=len(y), inputs=x.shape[1], dimensions=y.shape[1],
                                variance=group["pca_variance"] if method == "pca" else None,
                                train_rows=len(y) if method == "pca" else group["umap"]["fit_rows"],
                                seconds=group["pca_seconds"] if method == "pca" else group["umap"]["seconds"],
                                **quality))
            print(metrics[-1], flush=True)
    return metrics


def verify_all(source, out):
    metrics = []
    for cutoff in (540, 630):
        metrics += verify_snapshot(source, out / str(cutoff), cutoff)
    pl.DataFrame(metrics).write_csv(out / "quality.csv")
    return metrics
