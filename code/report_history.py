"""Ringkasan perhitungan dan hasil pemeriksaan tahap 2."""


def write_summary(out, summary):
    c = summary["checks"]
    s = c["sample"]
    counts = summary["rows"]
    text = f"""# Perbandingan fitur transaksi dan riwayat akun

## Cakupan

Set A dan B menggunakan transaksi yang sama. Kolom `event_id` hanya menjadi kunci.
Urutan ID dipertahankan dalam setiap partisi. Hari, detik, kode entitas, dan label
disimpan di folder metadata terpisah. Data uji tidak memiliki label.

| Periode | Hari | Transaksi | Prediktor A | Prediktor B | Sampel uji riwayat |
|---|---:|---:|---:|---:|---:|
| Latih | 1–160 | {counts['train']:,} | {summary['features_A']} | {summary['features_B']} | {s['train']} |
| Validasi | 161–180 | {counts['validation']:,} | {summary['features_A']} | {summary['features_B']} | {s['validation']} |
| Uji | 181–200 | {counts['test']:,} | {summary['features_A']} | {summary['features_B']} | {s['test']} |

## Informasi yang tersedia saat pembayaran

Set A menggunakan 80 fitur sesuai fitur.csv. Jumlah itu terdiri atas 20 fitur transaksi,
16 akun, 12 merchant, 16 perangkat dan sesi, serta 16 telemetri. Enam belas indikator
menandai telemetri hilang. Nilai -1 pada sinyal menjadi NaN. Pemisahan ini membuat
semua prediktor dasar identik pada kedua set. Tidak ada median yang dipelajari dari
validasi atau uji. Untuk regresi logistik, isi NaN dengan median periode latih yang sesuai.

Set B menambahkan 13 fitur dari transaksi akun yang telah teramati. Keempat rentang waktu
memakai interval [t − w, t) dalam detik, dengan t = (day − 1) × 86.400 + second.
Pembayaran tepat pada batas awal masuk. Semua pembayaran pada detik t dikeluarkan
dari riwayat. Riwayat melintasi batas berkas dan periode tanpa memakai label fraud.

| Nama | Definisi | Bila belum ada riwayat |
|---|---|---|
| hist_count_1h, hist_count_24h, hist_count_7d, hist_count_30d | Jumlah pembayaran akun dalam setiap rentang | 0 |
| hist_sum_rp_1h, hist_sum_rp_24h, hist_sum_rp_7d, hist_sum_rp_30d | Total rupiah akun dalam setiap rentang | 0 |
| hist_gap_sec | Selisih detik dari pembayaran terakhir sebelum t | 0 |
| hist_amount_ratio | Nominal saat ini dibagi rata-rata seluruh nominal terdahulu akun | 0 |
| hist_new_merchant | 1 bila akun belum pernah bertransaksi di merchant saat ini | 1 |
| hist_new_device | 1 bila akun belum pernah memakai perangkat saat ini | 1 |
| hist_no_prior | 1 bila tidak ada transaksi akun sebelum t | 1 |

Penanda baru hanya berlaku untuk riwayat yang teramati sejak hari pertama.
Perhitungan jumlah rupiah memakai Int64 lalu disimpan sebagai Int32 dengan pemeriksaan rentang.
Rasio dan sinyal memakai Float32. Flag memakai Int8. Fitur sumber lain mempertahankan
tipe integer aslinya. Riwayat bawaan akun, merchant, dan perangkat tidak dimasukkan
pada perbandingan ini agar pengaruh tambahan riwayat akun dapat diukur tersendiri.

## Pemeriksaan informasi masa depan

Dengan seed {summary['seed']}, program memilih lima transaksi acak tanpa pengembalian
dari setiap berkas 10 hari. Penghitungan kedua membaca ulang sumber dan menyaring
akun yang sama dengan waktu lebih kecil secara ketat. Perhitungan Python ini tidak
memakai fungsi rolling pembuat fitur. Hasil dibandingkan dengan Set B yang telah
ditulis dan dibaca ulang dari Parquet.

- {c['comparisons']} perbandingan untuk 100 transaksi menghasilkan {c['mismatches']} selisih di luar toleransi.
- {c['cold_start']} transaksi sampel tanpa riwayat dan {c['across_splits']} transaksi dengan riwayat lintas periode.
- Bilangan bulat harus sama persis. Untuk rasio, toleransi relatif 1e-6 dan absolut 1e-7.
  Selisih absolut maksimum akibat pembulatan Float32 adalah {c['max_ratio_abs_error']:.3g}.
- Enam agregat diperiksa juga terhadap kolom sumber acct untuk 1, 7 dan 30 hari.
  Setelah konversi ribuan rupiah ke rupiah, seluruh {c['provided_comparisons']:,} nilai cocok tepat.
  Kolom pembanding tersebut hanya dipakai dalam verifikasi.
- Jumlah baris yang berbagi detik dengan transaksi lain dari akun sama adalah {summary['account_time_tied_rows']}.
  Uji unit terpisah mencakup kejadian serentak, batas kiri setiap jendela, akun lain,
  perubahan label, transaksi masa depan dan pergantian periode.

Uji sampel tidak membuktikan seluruh fitur bebas kebocoran untuk semua kemungkinan input.
Enam agregat mendapat pemeriksaan penuh. Tujuh fitur sisanya mendapat pemeriksaan
sampel dan kasus batas. Dampak pada kualitas prediksi baru dinilai pada tahap seleksi model.

## Reproduksi

Seluruh transaksi diproses tanpa sampling untuk pembuatan fitur. Waktu pembuatan dan
pemeriksaan {summary['seconds']:.3f} detik pada Python {summary['python']}, Polars {summary['polars']}
dan PyArrow {summary['pyarrow']}, dengan {summary['logical_processors']} prosesor logis.
Sumber definisi berasal dari fitur.csv dan TUGAS.md dalam Fraud_Mahasiswa.zip.
Lihat README untuk perintah, perangkat dan lokasi keluaran.
"""
    (out / "fitur_fraud.md").write_text(text, encoding="utf-8")
