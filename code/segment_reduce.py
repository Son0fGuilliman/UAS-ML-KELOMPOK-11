"""Tahap 5. Fit terpisah pada snapshot pelanggan tanpa memakai tabel evaluasi."""
import gc
import json
import platform
import time
from pathlib import Path

import numpy as np
import polars as pl
import psutil
import sklearn
from sklearn.decomposition import PCA

from checks import require
from segment_variables import ID, RFM, derive, preprocess

SEED = 42
FIT_SIZE, CHECK_SIZE, BATCH = 12000, 2000, 25000


def write_matrix(path, ids, x, names):
    require(x.shape == (len(ids), len(names)) and np.isfinite(x).all(), "Dimensi atau nilai salah")
    require(ID not in names and len(set(names)) == len(names), "Nama kolom tidak sah")
    frame = pl.DataFrame(np.asarray(x, dtype=np.float32), schema=names, orient="row")
    frame.insert_column(0, ids)
    frame.write_parquet(path, compression="zstd")
    check = pl.read_parquet(path)
    require(check.schema == frame.schema and frame.equals(check), f"Parquet berubah {path}")


def samples(n):
    perm = np.random.default_rng(SEED).permutation(n)
    return perm[:FIT_SIZE], perm[FIT_SIZE:FIT_SIZE+CHECK_SIZE]


def unique_rows(x):
    # Input identik harus menerima koordinat yang identik, termasuk RFM tanpa pesanan.
    values = np.ascontiguousarray(x)
    keys = values.view(np.dtype((np.void, values.dtype.itemsize*values.shape[1]))).ravel()
    _, idx, inverse = np.unique(keys, return_index=True, return_inverse=True)
    return idx, inverse.ravel()


def umap_matrix(x, fit_idx, dimensions, label):
    from umap import UMAP
    indices, inverse = unique_rows(x)
    # Satu wakil per vektor identik di antara akun yang terambil.
    train = x[fit_idx]
    chosen = np.sort(unique_rows(train)[0])
    reducer = UMAP(n_components=dimensions, n_neighbors=20, min_dist=0.1, metric="euclidean",
                   n_epochs=90, random_state=SEED, transform_seed=SEED, n_jobs=1,
                   low_memory=True, compatibility_layout=True)
    started = time.perf_counter()
    reducer.fit(train[chosen])
    elapsed = time.perf_counter()-started
    require(np.isfinite(reducer.embedding_).all(), "Embedding latih UMAP tidak valid")
    print(label, "fit UMAP", len(chosen), round(elapsed, 2), "detik", flush=True)
    y = np.empty((len(indices), dimensions), np.float32)
    for start in range(0, len(indices), BATCH):
        sl = slice(start, start+BATCH)
        y[sl] = reducer.transform(x[indices[sl]])
        require(np.isfinite(y[sl]).all(), "Transform UMAP tidak valid")
        if (start//BATCH+1) % 4 == 0 or start+BATCH >= len(indices):
            print(label, "transform", min(start+BATCH, len(indices)), "/", len(indices), flush=True)
    return y[inverse], dict(fit_rows=len(chosen), unique_inputs=len(indices),
                            fit_seconds=round(elapsed, 3), seconds=round(time.perf_counter()-started, 3))


def snapshot(source, out, cutoff):
    folder = out / str(cutoff)
    folder.mkdir(exist_ok=True)
    started = time.perf_counter()
    table = pl.read_parquet(source / f"customers_{cutoff}.parquet")
    require(table.height == (477031 if cutoff == 540 else 500000), "Jumlah pelanggan tidak sesuai")
    raw, specs = derive(table, cutoff)
    ids = raw[ID]
    require(ids.is_sorted(), "Urutan customer_id berubah")
    raw.write_parquet(folder / "raw.parquet", compression="zstd")
    x, names, records = preprocess(raw, specs)
    require(names[:3] == RFM and len(names) >= 23, "Fitur lengkap kurang")
    require(np.max(np.abs(x.mean(axis=0, dtype=np.float64))) < 1e-5 and
            np.max(np.abs(x.std(axis=0, dtype=np.float64)-1)) < 1e-5, "Skala tidak valid")
    pl.DataFrame(records, infer_schema_length=None).write_csv(folder / "preprocess.csv")
    (folder / "parameters.json").write_text(json.dumps(records, ensure_ascii=False, indent=2,
                                                        allow_nan=False), encoding="utf-8")
    del raw, table
    fit, check = samples(len(ids))
    for label, rows in [("sample_fit", fit), ("sample_check", check)]:
        ids.gather(rows).to_frame().write_parquet(folder / f"{label}.parquet")
    prep_time = round(time.perf_counter()-started, 3)
    info = {"cutoff": cutoff, "rows": len(ids), "preprocess_seconds": prep_time}
    for key, data, cols in [("rfm", np.ascontiguousarray(x[:, :3]), RFM), ("full", x, names)]:
        label = f"{cutoff}/{key}"
        write_matrix(folder / f"{key}_scaled.parquet", ids, data, cols)
        tick = time.perf_counter()
        pca = PCA(n_components=2 if key == "rfm" else .90, svd_solver="full", random_state=SEED)
        pca.fit(data.astype(np.float64))
        projected = pca.transform(data)
        pcols = [f"pc{i+1:02}" for i in range(projected.shape[1])]
        write_matrix(folder / f"{key}_pca.parquet", ids, projected, pcols)
        pl.DataFrame(pca.components_, schema=cols, orient="row").with_columns(
            pl.Series("component", pcols), pl.Series("variance_ratio", pca.explained_variance_ratio_)
        ).write_csv(folder / f"{key}_loadings.csv")
        np.savez(folder / f"{key}_pca.npz", mean=pca.mean_, components=pca.components_,
                 explained_variance_ratio=pca.explained_variance_ratio_)
        elapsed = round(time.perf_counter()-tick, 3)
        info[key] = dict(scaled_dim=len(cols), pca_dim=len(pcols), pca_seconds=elapsed,
                         pca_variance=float(pca.explained_variance_ratio_.sum()))
        print(label, "PCA", info[key], flush=True)
        del projected, pca
        gc.collect()
        dim = 2 if key == "rfm" else 5
        y, metrics = umap_matrix(data, fit, dim, label)
        write_matrix(folder / f"{key}_umap.parquet", ids, y, [f"umap{i+1}" for i in range(dim)])
        info[key].update(umap_dim=dim, umap=metrics)
        (folder / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        del y
        gc.collect()
    return info


def generate(source, out):
    started = time.perf_counter()
    require(not out.resolve().is_relative_to(Path(__file__).resolve().parents[1]) and
            not out.resolve().is_relative_to(source.resolve()), "Simpan di luar repo dan input")
    require(json.loads((source / "status.json").read_text())["passed"], "Agregasi belum lulus")
    out.mkdir(parents=True, exist_ok=True)
    (out / "status.json").write_text('{"passed": false}', encoding="utf-8")
    print("Inisialisasi UMAP", flush=True)
    import umap
    status = dict(seed=SEED, fit_sample=FIT_SIZE, check_sample=CHECK_SIZE, batch_size=BATCH,
                  python=platform.python_version(), cpu=platform.processor(), os=platform.platform(),
                  numpy=np.__version__, polars=pl.__version__, sklearn=sklearn.__version__,
                  umap=umap.__version__)
    for cutoff in (540, 630):
        snapshot(source, out, cutoff)
    status.update(seconds=round(time.perf_counter()-started, 3),
                  peak_mib=round(getattr(psutil.Process().memory_info(), "peak_wset", 0)/2**20, 1))
    (out / "runtime.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(status, flush=True)
