# Kontribusi kelompok 11

Dokumen kerja UAS Machine Learning 2026. Setiap anggota perlu meninjau catatan akhir dan memastikan tautan PR yang sudah digabung sesuai dengan pekerjaannya.

## Muhammad Habibie Rabbani · 101032300005 · @mhabibier

| Tahap | Pekerjaan | Bukti yang dapat diperiksa |
|---|---|---|
| 0 | Inventarisasi skema, kamus dan pemisahan waktu untuk Fraud dan Segmentasi | `7ddcc76` · [pembaca skema](code/run_features.py) |
| 1 | Audit label, ID, nilai -1 dan imputasi berbasis latih | `25177d2` · [hasil audit](code/audit_fraud.md) |
| 2 | Penyusunan Set A dan B serta uji kebocoran pada 100 pembayaran | `51b8948` · [kamus dan hasil uji](code/fitur_fraud.md) |
| 3 | Seleksi 75 fitur pada split internal, empat pembanding LightGBM dan antrean 250 per hari | `8681c9e` · [perbandingan validasi](code/hasil_tahap3/perbandingan_fraud.md) |
| 4 | Agregasi tiga sumber, rekonsiliasi per pelanggan dan pemisahan kohor hari 540 | `3e00a41` · [bukti penggabungan](code/hasil_tahap4/checks.csv) |
| 5 | RFM, 38 kandidat fitur, prapemrosesan, PCA dan UMAP | `4328536` · [kamus](code/hasil_tahap5/dictionary.csv) dan [evaluasi](code/hasil_tahap5/quality.csv) |
| 6 | Integrasi, uji environment bersih, pembaca untuk tim, dokumentasi dan draf laporan | [perintah](code/README.md), [verifikasi](code/hasil_tahap6/verification.json) dan [draf laporan](laporan.pdf) |

**Bukti kontribusi tahap 0–6** dapat ditinjau melalui [PR kelompok #1](https://github.com/telkom-ml-kelompok-11-2026/UAS-ML-KELOMPOK-11/pull/1). PR ini memuat pekerjaan Habibie dari audit data hingga integrasi pipeline dan draf laporan.

### Penggunaan AI dan pemeriksaan

OpenAI Codex membantu menyusun dan menjalankan Python, memeriksa hasil, menulis dokumentasi dan menyiapkan draf laporan. Angka berasal dari dua paket resmi dosen. Pemeriksaan otomatis membandingkan agregat dengan sumber, menghitung ulang riwayat pada 100 transaksi, memeriksa ID dan batas waktu, serta membandingkan hasil environment baru dengan proses per tahap. Rincian dan rujukan kode ada di [README](code/README.md).

Pemeriksaan pribadi yang perlu dicatat setelah dilakukan mencakup pencocokan fitur dengan kamus dosen, penelusuran contoh antrean hari 163 serta pengecekan tabel PDF terhadap keluaran lokal. Status review pribadi masih terbuka.

## Azmi Aziz syah Putra · 101032300216 · @Son0fGuilliman

Kontribusi, tautan PR yang telah digabung, penggunaan AI dan cara verifikasi perlu dikonfirmasi oleh Azmi. Dokumen ini belum mencatat persetujuan atau hasil kerja atas namanya.

## Peninjauan akhir

- [ ] Habibie memeriksa isi dan tautan kontribusi.
- [ ] Azmi memeriksa isi dan tautan kontribusi.
- [ ] Kelompok memastikan semua PR yang diklaim telah digabung, fork sudah sinkron dan dosen memiliki akses.
