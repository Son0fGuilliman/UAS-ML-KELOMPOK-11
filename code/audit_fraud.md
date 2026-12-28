# Audit transaksi fraud

## Perubahan proporsi fraud

| Periode | Hari | Transaksi | Fraud | Persentase fraud |
|---|---|---:|---:|---:|
| train | 1–160 | 4.000.000 | 40.445 | 1,011125% |
| validation | 161–180 | 500.000 | 5.643 | 1,128600% |
| test | 181–200 | 500.000 | Tidak tersedia | Tidak tersedia |

Proporsi fraud naik sebesar **0,117475 poin persentase** (11,62% relatif terhadap latih). Perbedaan ini menunjukkan perubahan proporsi kelas antarperiode. Penyebabnya belum dapat ditentukan dari hitungan ini. Pertahankan distribusi validasi asli.

Dengan batas 250 pemeriksaan per hari, antrean sempurna sekalipun hanya dapat menangkap paling banyak 5.000 dari 5.643 kasus validasi (88,61%). Batas ini dihitung dengan menjumlahkan nilai terkecil antara 250 dan jumlah fraud setiap hari. Pada hari 163 terdapat 297 kasus. Angka ini menjelaskan batas kapasitas, bukan skor model.

## Integritas dan batas informasi

- 5.000.000 ID unik, 0 duplikat. Semua 500.000 ID uji cocok dengan template setelah diurutkan.
- Seluruh 200 hari berisi 25.000 transaksi per hari. Urutan waktu tidak menurun. ID hanya untuk pencocokan dan pemecah seri.
- Dari 512 fitur, 52 menjelaskan transaksi, perangkat, sesi dan telemetri, 28 profil akun dan merchant, serta 432 riwayat. Pertahankan hanya informasi yang tersedia saat pembayaran.
- Enam kolom metadata adalah event_id, day, second, account_id, merchant_id dan device_id. Label is_fraud hanya muncul di latih dan validasi. Jangan gunakan label sebelumnya atau pembaruan profil sesudah pembayaran.
- Kamus menyatakan riwayat berhenti sebelum transaksi saat ini. Untuk riwayat buatan gunakan waktu lebih kecil secara ketat, termasuk saat dua baris terjadi pada detik yang sama. Uji kebocoran riwayat dijadwalkan di tahap 2.

| Periode | Kolom | Null asli | Konstan | Kosong seluruhnya | Sel bernilai -1 | Transaksi terdampak |
|---|---:|---:|---:|---:|---:|---:|
| train | 519 | 0 | 0 | 0 | 3.111.802 | 2.152.459 (53,81%) |
| validation | 519 | 0 | 0 | 0 | 389.570 | 269.829 (53,97%) |
| test | 518 | 0 | 0 | 0 | 388.946 | 269.144 (53,83%) |

Kolom konstan memiliki minimum sama dengan maksimum setelah nilai hilang dikeluarkan. Kolom tanpa satu pun nilai sah dihitung terpisah. Pemeriksaan tipe, rentang, kelompok dan risiko kebocoran per kolom tersedia di kolom.csv.

## Nilai -1 dan imputasi

Menurut fitur.csv, sinyal sesi bernilai 0–100. Kode -1 menunjukkan pengukuran tidak tersedia. Nol tetap sah. Semua kolom bertipe integer telah diperiksa dan tidak ada -1 di luar 16 sinyal. Persentase menggunakan semua baris pada periode terkait.

| Sinyal | -1 latih | -1 validasi | Median latih |
|---|---:|---:|---:|
| signal_01 | 1,9293% | 1,9234% | 49,0 |
| signal_02 | 3,2418% | 3,2328% | 49,0 |
| signal_03 | 4,5292% | 4,5814% | 49,0 |
| signal_04 | 5,8548% | 5,8044% | 49,0 |
| signal_05 | 7,1650% | 7,1382% | 49,0 |
| signal_06 | 8,4167% | 8,4568% | 49,0 |
| signal_07 | 1,9321% | 1,9642% | 48,0 |
| signal_08 | 3,2321% | 3,2290% | 49,0 |
| signal_09 | 4,5296% | 4,5200% | 48,0 |
| signal_10 | 5,8375% | 5,8160% | 49,0 |
| signal_11 | 7,1358% | 7,1360% | 48,0 |
| signal_12 | 8,4362% | 8,5002% | 49,0 |
| signal_13 | 1,9327% | 1,9180% | 48,0 |
| signal_14 | 3,2289% | 3,2590% | 48,0 |
| signal_15 | 4,5422% | 4,5664% | 48,0 |
| signal_16 | 5,8513% | 5,8682% | 48,0 |

Pembacaan paling sering hilang pada data latih adalah signal_12 (337.447 transaksi). Menghapus setiap transaksi yang kehilangan satu sinyal akan membuang 53,81% data latih.

LightGBM menerima NaN. Regresi logistik menerima median tiap sinyal yang dihitung dari pembacaan sah pada data latih. Kedua jalur menyediakan indikator biner agar nilai pengganti bisa dibedakan dari pembacaan asli. Manfaat indikator untuk akurasi belum diuji. Hitung ulang median hanya pada hari 1–140 untuk seleksi internal. Median di tabel berlaku untuk model yang dilatih pada hari 1–160.

## Reproduksi

Seluruh 20 berkas dibaca bergantian tanpa sampling atau resampling. Seed 42 dicatat untuk konsistensi. Waktu pemindaian dan verifikasi 12,906 detik. Ekspor dan verifikasi kedua jalur memerlukan 6,451 detik. Windows-11-10.0.26300-SP0, AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD, 16 prosesor logis. Python 3.13.0, Polars 2.2.0, PyArrow 27.0.0.

PyArrow memeriksa ulang jumlah per hari, label positif, ID unik, frekuensi -1 dan median latih terhadap hasil Polars. Sumber data dan definisi berasal dari Fraud_Mahasiswa.zip, khususnya fitur.csv dan TUGAS.md.
