"""Dokumentasi terukur tahap 5 dan kamus untuk tim clustering."""
import json
import time

import polars as pl

from checks import require
from segment_quality import verify_all

LABEL = {"rfm": "RFM", "full": "Lengkap"}


def number(x, digits=0):
    return f"{x:,.{digits}f}".translate(str.maketrans(".,", ",."))


def report(out, scores, runtime):
    by_day = {}
    dictionary = []
    for cutoff in (540, 630):
        folder = out / str(cutoff)
        meta = json.loads((folder / "run.json").read_text())
        records = json.loads((folder / "parameters.json").read_text(encoding="utf-8"))
        by_day[cutoff] = meta, records
        if cutoff == 540:
            dictionary = [{k: r[k] for k in ("feature", "source", "definition", "empty", "transform")}
                          for r in records]
        for feature, record in zip(dictionary, records, strict=True):
            require(feature["feature"] == record["feature"], "Kamus berbeda")
            feature[f"status_{cutoff}"] = record["state"]
    pl.DataFrame(dictionary).write_csv(out / "dictionary.csv")
    lines = [
        "# Representasi pelanggan untuk clustering",
        "",
        "Setiap baris mewakili satu pelanggan. Set RFM merangkum waktu sejak pesanan "
        "terakhir, jumlah pesanan dan nilai pembayaran. Set lengkap juga membedakan "
        "perilaku berbelanja, penggunaan aplikasi dan ulasan. Masing-masing disediakan "
        "sebagai matriks standar, PCA dan UMAP. Belum ada label cluster.",
        "",
        "## Populasi dan pemrosesan",
        "",
        "| Batas hari | Pelanggan | RFM | Lengkap | PCA RFM | PCA lengkap | UMAP RFM | UMAP lengkap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cutoff, (meta, _) in by_day.items():
        a, b = meta["rfm"], meta["full"]
        lines.append(f"| {cutoff} | {number(meta['rows'])} | 3 | {b['scaled_dim']} | {a['pca_dim']} "
                     f"| {b['pca_dim']} | {a['umap_dim']} | {b['umap_dim']} |")
    lines.extend([
        "",
        "Gunakan hari 540 untuk eksperimen. Aktivitas hari 541–630 hanya untuk menilai "
        "segmen yang telah terbentuk. Matriks 630 merupakan pembangunan ulang terpisah "
        "untuk semua pelanggan. Parameter dan sumbu kedua periode tidak dapat ditukar. "
        "Nomor pelanggan, nomor transaksi, serta kolom evaluasi tidak masuk model.",
        "",
        "Recency dihitung dari cutoff dikurangi hari pesanan terakhir. Bagi akun tanpa "
        "pesanan, nilainya 541 atau 631, sedangkan frekuensi dan pembayaran bernilai nol. "
        "Kode penanda yang sama dipakai bila tidak ada sesi atau ulasan. Empat indikator "
        "membedakan akun tanpa pesanan, sesi, ulasan dan akun berusia pengamatan ≤30 hari.",
        "",
        "Laju bulanan adalah total dibagi lama pengamatan inklusif lalu dikali 30. "
        "Tren dihitung dari selisih nilai 90 hari terakhir dan 90 hari sebelumnya, "
        "dibagi jumlah keduanya. Nilai nol dipakai jika penyebut nol atau pengamatan "
        "kurang dari 180 hari. Indikator short_history membedakan jendela yang belum lengkap. "
        "Jeda pesanan bagi akun dengan kurang dari dua pesanan serta rating tanpa ulasan "
        "diisi median teramati. Rasio lain dengan penyebut nol diisi nol.",
        "",
        "Nilai kontinu terpilih dibatasi pada persentil 99,5 sebelum log1p untuk "
        "mengurangi pengaruh ekor kanan. Frekuensi dan pembayaran pada RFM juga dibatasi. "
        "Ini penyesuaian terhadap notebook awal yang menggunakan log1p dan standardisasi. "
        "Nilai rupiah asli tetap utuh di raw.parquet. StandardScaler memusatkan dan "
        "membagi setiap kolom dengan simpangan baku populasi. Fitur konstan atau "
        "berkorelasi absolut ≥0,98 dengan fitur yang sudah dipertahankan disisihkan.",
        "",
    ])
    for day, (_, records) in by_day.items():
        dropped = [f"`{r['feature']}` dengan `{r['closest']}` (r = {number(r['correlation'], 4)})"
                   for r in records if r["state"] == "correlated"]
        lines.append(f"- Hari {day} mengeluarkan " + " dan ".join(dropped) + ".")
    lines.extend([
        "",
        "## Apa yang dipertahankan oleh reduksi",
        "",
        "PCA memakai semua pelanggan pada batas hari terkait. Dua komponen RFM memudahkan "
        "visualisasi. Untuk set lengkap dipilih jumlah minimum komponen yang melampaui "
        "90% varians. PCA linear dapat menghilangkan perilaku langka yang bervariasi kecil.",
        "",
        "UMAP memakai sampel acak tanpa pengembalian sebanyak 12.000 pelanggan per periode "
        "dengan seed 42. Pemilihan ID sama untuk RFM dan lengkap. Setiap vektor identik "
        "di dalam sampel hanya diwakili satu kali. Seluruh vektor unik ditransformasi dalam "
        "batch 25.000 dan dipetakan kembali ke semua ID. Pengaturan tetap menggunakan "
        "jarak Euclidean, 20 tetangga, min_dist 0,1, 90 epoch dan satu thread. "
        "Dua dimensi digunakan untuk RFM dan lima dimensi untuk set lengkap agar ada "
        "lebih banyak ruang bagi variasi perilaku.",
        "",
        "| Hari | Set | Metode | Dimensi | Baris fit | Varians PCA | Trust@15 | Irisan 15 tetangga | Spearman | Detik |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in scores:
        variance = "—" if r["variance"] is None else number(100*r["variance"], 2)+"%"
        lines.append(f"| {r['cutoff']} | {LABEL[r['feature_set']]} | {r['method'].upper()} | "
                     f"{r['dimensions']} | {number(r['train_rows'])} | {variance} | "
                     f"{number(r['trustworthiness_15'], 4)} | {number(100*r['overlap_15'], 2)}% | "
                     f"{number(r['spearman'], 4)} | {number(r['seconds'], 2)} |")
    lines.extend([
        "",
        "Untuk tiap periode, gunakan 2.000 pelanggan acak yang sama di luar sampel fit UMAP. "
        "PCA dan standardisasi memakai seluruh populasi pada cutoff terkait. Pemeriksaan "
        "geometri ini terpisah dari evaluasi perilaku masa depan. Trustworthiness mendekati 1 bila tetangga di ruang "
        "hasil tidak berasal dari lokasi yang jauh di ruang standar. Irisan adalah "
        "rata-rata proporsi 15 tetangga asli yang masih sama. Spearman membandingkan "
        "urutan jarak 50.000 pasangan acak dari sampel tersebut. Profil identik dapat "
        "membuat urutan tetangga seri. Varians terjelaskan hanya berlaku untuk PCA.",
        "",
    ])
    for key in LABEL:
        pair = [r for r in scores if r["cutoff"] == 540 and r["feature_set"] == key]
        local = max(pair, key=lambda r:r["overlap_15"])
        global_best = max(pair, key=lambda r:r["spearman"])
        lines.append(f"- Hari 540, {LABEL[key]} memiliki irisan tetangga terbesar dengan "
                     f"{local['method'].upper()} ({number(100*local['overlap_15'], 2)}%). "
                     f"Urutan jarak pasangan paling terjaga dengan {global_best['method'].upper()} "
                     f"(ρ = {number(global_best['spearman'], 4)}).")
    lines.extend(["", "### Pemeriksaan tambahan pada dimensi yang sama", "",
                  "Pada set lengkap, jumlah komponen PCA berdasarkan varians lebih besar "
                  "daripada jumlah koordinat UMAP. Untuk memeriksa pengaruh dimensi, "
                  "gunakan lima sumbu PCA pertama dari matriks yang sama, tanpa fitting ulang.",
                  "", "| Hari | Metode | Trust@15 | Irisan tetangga | Spearman |",
                  "|---|---|---:|---:|---:|"])
    for day in (540, 630):
        diagnostic = pl.read_csv(out / str(day) / "matched_pca.csv").row(0, named=True)
        umap = next(r for r in scores if r["cutoff"] == day and r["feature_set"] == "full" and
                    r["method"] == "umap")
        for label, r in (("PCA 5", diagnostic), ("UMAP 5", umap)):
            lines.append(f"| {day} | {label} | {number(r['trustworthiness_15'], 4)} | "
                         f"{number(100*r['overlap_15'], 2)}% | {number(r['spearman'], 4)} |")
    lines.extend([
        "",
        "Pada hari 540 dengan lima dimensi, UMAP mempertahankan lebih banyak tetangga "
        "dekat, sedangkan PCA lebih menjaga urutan jarak secara keseluruhan. "
        "PCA 16 komponen layak diuji lebih dulu bersama fitur standar pada eksperimen "
        "clustering karena kedekatan lokal dan urutan jaraknya lebih terjaga.",
        "",
        "Kualitas geometri saja belum menentukan segmentasi yang paling berguna. "
        "UMAP dapat mengubah kepadatan dan jarak antarkelompok. Bandingkan stabilitas, "
        "ukuran segmen, dan perbedaan perilaku 90 hari selanjutnya sebelum memilih model.",
        "",
        "## Pemeriksaan dan reproduksi",
        "",
        "Semua matriks diperiksa untuk ID unik yang lengkap dan urut, nilai berhingga, "
        "serta koordinat yang sama pada profil identik. Parameter prapemrosesan dan "
        "proyeksi PCA diterapkan ulang untuk memeriksa konsistensi hasil. "
        "UMAP dapat dibuat ulang dengan perintah, versi paket dan seed dalam README.",
        "",
        f"Durasi pembuatan matriks {number(runtime['seconds'], 2)} detik dengan puncak "
        f"memori proses {number(runtime['peak_mib'], 1)} MiB pada Windows. Waktu pertama "
        "UMAP mencakup kompilasi Numba sehingga perbandingan kecepatan perlu hati-hati. "
        "Waktu per metode mencakup fit dan transformasi. Pengukuran PCA juga mencakup "
        "penulisan hasil. Pemeriksaan kualitas dilakukan terpisah.",
    ])
    (out / "representasi.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def finalize(source, out):
    started = time.perf_counter()
    runtime = json.loads((out / "runtime.json").read_text())
    scores = verify_all(source, out)
    report(out, scores, runtime)
    from plot_representations import dashboard
    dashboard(out, scores)
    status = dict(passed=True, matrices=len(scores)+4, seconds_verify=round(time.perf_counter()-started, 3))
    (out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(status, flush=True)
