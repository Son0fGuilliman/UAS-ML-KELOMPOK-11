"""Tabel audit dan draf laporan. Tidak membaca prediksi atau label test."""
from collections import Counter

import polars as pl


def number(x, places=0):
    return f"{x:,.{places}f}".translate(str.maketrans(".,", ",."))


def write_report(out, daily, stats, meta, mapping):
    summary, signals = {}, []
    by_key = {(r["split"], r["column"]): r for r in stats}
    for split in ("train", "validation", "test"):
        days = [r for r in daily if r["split"] == split]
        columns = [r for r in stats if r["split"] == split]
        n = sum(r["rows"] for r in days)
        fraud = None if split == "test" else sum(r["fraud"] for r in days)
        affected = sum(r["rows_with_missing_signal"] for r in days)
        summary[split] = dict(split=split, first_day=days[0]["day"], last_day=days[-1]["day"],
                              rows=n, fraud=fraud, fraud_pct=None if fraud is None else 100*fraud/n,
                              columns=len(columns), nulls=sum(r["nulls"] for r in columns),
                              constant=sum(r["constant"] for r in columns),
                              all_missing=sum(r["all_missing"] for r in columns),
                              minus_one=sum(r["minus_one"] for r in columns),
                              rows_with_missing_signal=affected, affected_pct=100*affected/n)
    a, b, t = summary.values()
    delta = b["fraud_pct"] - a["fraud_pct"]
    valid_days = [r for r in daily if r["split"] == "validation"]
    capacity = sum(min(250, r["fraud"]) for r in valid_days)
    roles = Counter(r["role"] for r in stats if r["split"] == "train" and r["column"] in mapping)
    for col, median in meta["train_medians"].items():
        row = {"column": col}
        for split in summary:
            r = by_key[split, col]
            row[split + "_minus_one"] = r["minus_one"]
            row[split + "_pct"] = 100*r["minus_one"]/r["rows"]
        row.update(train_median=median, lightgbm="NaN + indikator", logistic="median latih + indikator",
                   reason=mapping[col]["description"])
        signals.append(row)
    pl.DataFrame(signals).write_csv(out / "minus_satu.csv")
    pl.DataFrame(list(summary.values())).write_csv(out / "ringkasan.csv")
    highest = max(signals, key=lambda s: s["train_pct"])
    peak = max(valid_days, key=lambda r: r["fraud"])
    lines = [
        "# Audit transaksi fraud",
        "",
        "## Perubahan proporsi fraud",
        "",
        "| Periode | Hari | Transaksi | Fraud | Persentase fraud |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary.values():
        pct = "Tidak tersedia" if row["fraud"] is None else number(row["fraud_pct"], 6) + "%"
        count = "Tidak tersedia" if row["fraud"] is None else number(row["fraud"])
        lines.append(f"| {row['split']} | {row['first_day']}–{row['last_day']} | "
                     f"{number(row['rows'])} | {count} | {pct} |")
    direction = "naik" if delta > 0 else ("turun" if delta < 0 else "tetap")
    lines.extend([
        "",
        f"Proporsi fraud {direction} sebesar **{number(abs(delta), 6)} poin persentase** "
        f"({number(100*abs(delta)/a['fraud_pct'], 2)}% relatif terhadap latih). "
        "Perbedaan ini menunjukkan perubahan proporsi kelas antarperiode. Penyebabnya "
        "belum dapat ditentukan dari hitungan ini. Pertahankan distribusi validasi asli.",
        "",
        f"Dengan batas 250 pemeriksaan per hari, antrean sempurna sekalipun hanya dapat "
        f"menangkap paling banyak {number(capacity)} dari {number(b['fraud'])} kasus validasi "
        f"({number(100*capacity/b['fraud'], 2)}%). Batas ini dihitung dengan menjumlahkan "
        f"nilai terkecil antara 250 dan jumlah fraud setiap hari. Pada hari {peak['day']} "
        f"terdapat {peak['fraud']} kasus. Angka ini menjelaskan batas kapasitas, bukan skor model.",
        "",
        "## Integritas dan batas informasi",
        "",
        f"- {number(meta['unique_ids'])} ID unik, {meta['duplicate_ids']} duplikat. "
        f"Semua {number(t['rows'])} ID uji cocok dengan template setelah diurutkan.",
        f"- Seluruh {len(daily)} hari berisi 25.000 transaksi per hari. Urutan waktu "
        "tidak menurun. ID hanya untuk pencocokan dan pemecah seri.",
        f"- Dari 512 fitur, {roles['transaksi']} menjelaskan transaksi, perangkat, sesi "
        f"dan telemetri, {roles['profil']} profil akun dan merchant, serta "
        f"{roles['riwayat']} riwayat. Pertahankan hanya informasi yang tersedia saat pembayaran.",
        "- Enam kolom metadata adalah event_id, day, second, account_id, merchant_id "
        "dan device_id. Label is_fraud hanya muncul di latih dan validasi. "
        "Jangan gunakan label sebelumnya atau pembaruan profil sesudah pembayaran.",
        "- Kamus menyatakan riwayat berhenti sebelum transaksi saat ini. Untuk riwayat "
        "buatan gunakan waktu lebih kecil secara ketat, termasuk saat dua baris terjadi "
        "pada detik yang sama. Uji kebocoran riwayat dijadwalkan di tahap 2.",
        "",
        "| Periode | Kolom | Null asli | Konstan | Kosong seluruhnya | Sel bernilai -1 | Transaksi terdampak |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in summary.values():
        lines.append(f"| {r['split']} | {r['columns']} | {number(r['nulls'])} | {r['constant']} | "
                     f"{r['all_missing']} | {number(r['minus_one'])} | "
                     f"{number(r['rows_with_missing_signal'])} ({number(r['affected_pct'], 2)}%) |")
    lines.extend([
        "",
        "Kolom konstan memiliki minimum sama dengan maksimum setelah nilai hilang dikeluarkan. "
        "Kolom tanpa satu pun nilai sah dihitung terpisah. Pemeriksaan tipe, rentang, kelompok "
        "dan risiko kebocoran per kolom tersedia di kolom.csv.",
        "",
        "## Nilai -1 dan imputasi",
        "",
        "Menurut fitur.csv, sinyal sesi bernilai 0–100. Kode -1 menunjukkan pengukuran "
        "tidak tersedia. Nol tetap sah. Semua kolom bertipe integer telah diperiksa dan "
        "tidak ada -1 di luar 16 sinyal. Persentase menggunakan semua baris pada periode terkait.",
        "",
        "| Sinyal | -1 latih | -1 validasi | Median latih |",
        "|---|---:|---:|---:|",
    ])
    for r in signals:
        lines.append(f"| {r['column']} | {number(r['train_pct'], 4)}% | "
                     f"{number(r['validation_pct'], 4)}% | {number(r['train_median'], 1)} |")
    lines.extend([
        "",
        f"Pembacaan paling sering hilang pada data latih adalah {highest['column']} "
        f"({number(highest['train_minus_one'])} transaksi). Menghapus setiap transaksi yang "
        f"kehilangan satu sinyal akan membuang {number(a['affected_pct'], 2)}% data latih.",
        "",
        "LightGBM menerima NaN. Regresi logistik menerima median tiap sinyal yang dihitung "
        "dari pembacaan sah pada data latih. Kedua jalur menyediakan indikator biner agar "
        "nilai pengganti bisa dibedakan dari pembacaan asli. Manfaat indikator untuk akurasi "
        "belum diuji. Hitung ulang median hanya pada hari 1–140 untuk seleksi internal. "
        "Median di tabel berlaku untuk model yang dilatih pada hari 1–160.",
        "",
        "## Reproduksi",
        "",
        f"Seluruh 20 berkas dibaca bergantian tanpa sampling atau resampling. "
        f"Seed {meta['seed']} dicatat untuk konsistensi. Waktu pemindaian dan verifikasi "
        f"{number(meta['seconds_scan_verify'], 3)} detik. Ekspor dan verifikasi kedua jalur "
        f"memerlukan {number(meta['seconds_export_verify'], 3)} detik. {meta['os']}, {meta['cpu']}, "
        f"{meta['logical_processors']} prosesor logis. Python {meta['python']}, Polars "
        f"{meta['polars']}, PyArrow {meta['pyarrow']}.",
        "",
        "PyArrow memeriksa ulang jumlah per hari, label positif, ID unik, frekuensi -1 "
        "dan median latih terhadap hasil Polars. Sumber data dan definisi berasal dari "
        "Fraud_Mahasiswa.zip, khususnya fitur.csv dan TUGAS.md.",
    ])
    (out / "audit_fraud.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
