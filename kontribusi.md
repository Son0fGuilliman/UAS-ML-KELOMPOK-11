# Kontribusi kelompok 11

Setiap anggota perlu meninjau versi akhir catatan UAS Machine Learning 2026 ini dan memastikan pekerjaan serta tautan PR miliknya sesuai. Setelah perubahan terakhir digabung, kedua anggota perlu menyinkronkan kembali fork masing-masing.

## Muhammad Habibie Rabbani · 101032300005 · @mhabibier

| Tahap | Pekerjaan | Bukti yang dapat diperiksa |
|---|---|---|
| 0 | Inventarisasi skema, kamus dan pemisahan waktu untuk Fraud dan Segmentasi | `7ddcc76` · [pembaca skema](code/run_features.py) |
| 1 | Audit label, ID, nilai -1 dan imputasi berbasis latih | `25177d2` · [hasil audit](code/audit_fraud.md) |
| 2 | Penyusunan Set A dan B serta uji kebocoran pada 100 pembayaran | `51b8948` · [kamus dan hasil uji](code/fitur_fraud.md) |
| 3 | Seleksi 75 fitur pada split internal, empat pembanding LightGBM dan antrean 250 per hari | `8681c9e` · [perbandingan validasi](code/hasil_tahap3/perbandingan_fraud.md) |
| 4 | Agregasi tiga sumber, rekonsiliasi per pelanggan dan pemisahan kohor hari 540 | `3e00a41` · [bukti penggabungan](code/hasil_tahap4/checks.csv) |
| 5 | RFM, 38 kandidat fitur, prapemrosesan, PCA dan UMAP | `4328536` · [kamus](code/hasil_tahap5/dictionary.csv) dan [evaluasi](code/hasil_tahap5/quality.csv) |
| 6 | Integrasi, uji environment bersih, pembaca untuk tim, dokumentasi dan draf laporan | [perintah](code/README.md), [verifikasi](code/hasil_tahap6/verification.json) dan [laporan akhir kelompok](laporan.pdf) |
| Finalisasi | Menambahkan notebook untuk ketiga tugas, menguji mode pemeriksaan dan memperbarui petunjuk reproduksi | [notebook](code/UAS_Kelompok_11.ipynb) · [petunjuk](code/README.md#notebook-ketiga-tugas) · [PR finalisasi #4](https://github.com/telkom-ml-kelompok-11-2026/UAS-ML-KELOMPOK-11/pull/4) |

**Bukti kontribusi tahap 0–6** dapat ditinjau melalui [PR kelompok #1](https://github.com/telkom-ml-kelompok-11-2026/UAS-ML-KELOMPOK-11/pull/1). PR ini memuat pekerjaan Habibie dari audit data hingga integrasi pipeline dan draf laporan.

GitHub mencatat @mhabibier sebagai pembuka PR #1. Ada kesalahan penulisan alamat surel penulis pada [delapan commit awal](https://github.com/telkom-ml-kelompok-11-2026/UAS-ML-KELOMPOK-11/pull/1/commits), sehingga saat audit profil GitHub belum terhubung dengan commit tersebut. Riwayat asli dipertahankan.

### Penggunaan AI dan pemeriksaan

OpenAI Codex membantu menyusun dan menjalankan Python, memeriksa hasil, menulis dokumentasi dan menyiapkan draf laporan. Angka untuk tahap 0–6 berasal dari paket Fraud dan Segmentasi resmi dosen. Pemeriksaan otomatis membandingkan agregat dengan sumber, menghitung ulang riwayat pada 100 transaksi, memeriksa ID dan batas waktu, serta membandingkan hasil environment baru dengan proses per tahap. Rincian dan rujukan kode ada di [README](code/README.md).

Dalam pemeriksaan akhir, OpenAI Codex juga membantu menyusun [notebook kelompok](code/UAS_Kelompok_11.ipynb). Notebook dijalankan di Jupyter dalam mode pemeriksaan terhadap ketiga ZIP dosen dan hasil di repo. Pemeriksaan meliputi ID dan rentang nilai ketiga CSV, recall dari antrean harian, WAPE pembanding empat pekan serta jumlah pelanggan per segmen.

Peninjauan atas nama Habibie dilakukan pada PR #2, termasuk pemeriksaan kode, 49 tes, pencocokan tiga CSV dengan template dosen, rekonsiliasi snapshot hari 450 dan pemeriksaan laporan 15 halaman. Kedua revisi segmentasi diperiksa kembali sebelum persetujuan. [Bukti review Habibie](https://github.com/telkom-ml-kelompok-11-2026/UAS-ML-KELOMPOK-11/pull/2#pullrequestreview-6561439163). Catatan kontribusi dicocokkan kembali dengan isi kedua PR pada audit akhir atas permintaan Habibie.

## Azmi Aziz syah Putra · 101032300216 · @Son0fGuilliman

| Bagian | Pekerjaan | Bukti yang dapat diperiksa |
|---|---|---|
| Review | Memeriksa, menyetujui dan menggabungkan PR #1. Pipeline fitur dijalankan ulang di komputer kedua dan hasilnya dicocokkan. | [PR kelompok #1](https://github.com/telkom-ml-kelompok-11-2026/UAS-ML-KELOMPOK-11/pull/1) |
| Tugas 1 | Regresi logistik, LightGBM dengan semua fraud latih, gabungan keduanya, simulasi kuota, analisis kesalahan dan `prediksi_klasifikasi.csv` | [kode](code/fraud_models.py) · [skor](code/hasil_kelompok/fraud/scores.csv) |
| Tugas 2 | Fitur dari satu titik asal, pembanding rata-rata empat pekan, Ridge, LightGBM, ablasi, analisis kesalahan dan `prediksi_regresi.csv` | [fitur](code/retail_features.py) · [model](code/retail_models.py) · [skor](code/hasil_kelompok/retail/scores.csv) |
| Tugas 3 | 23 fitur kebiasaan dan aktivitas, pemilihan dengan data sampai hari 540, tiga algoritme pada sembilan representasi, stabilitas, penilaian hari 541-630, nama dan tindakan segmen, `cluster.csv` | [kode](code/segment_models.py) · [tindakan](code/segment_actions.py) · [jumlah segmen](code/hasil_kelompok/segment/counts.csv) |
| Gabungan | Satu perintah untuk semua hasil, tes, laporan tiga tugas dan README | [perintah](code/run_kelompok.py) · [tes](code/test_models.py) · [laporan](laporan.pdf) |

**Bukti kontribusi** ada pada [PR kelompok #2](https://github.com/telkom-ml-kelompok-11-2026/UAS-ML-KELOMPOK-11/pull/2).

### Penggunaan AI dan pemeriksaan

Claude Code (Anthropic) dipakai untuk memeriksa PR #1, menulis dan menjalankan kode pemodelan di atas, membandingkan eksperimen, serta menyusun draf laporan, README dan catatan ini.

Hasilnya diperiksa dengan cara berikut.

- Tes otomatis mengubah penjualan setelah titik asal dan memastikan fitur ritel tidak ikut berubah.
- Regresi logistik buatan sendiri dicocokkan dengan scikit-learn pada data kecil.
- ID, jumlah baris, rentang nilai dan format tiga CSV diperiksa terhadap template dosen setiap kali pipeline berjalan.
- Seluruh pipeline dijalankan dari environment baru. Laporan dan CSV di repo berasal dari proses itu.

Azmi mencatat pemeriksaan ulang bagian Habibie dan persetujuannya pada PR #1. Verifikasi mencakup SHA-256 ZIP, tes, skor Fraud, rekonsiliasi pelanggan dan kualitas representasi. [Bukti review Azmi](https://github.com/telkom-ml-kelompok-11-2026/UAS-ML-KELOMPOK-11/pull/1#pullrequestreview-6543444610). Bagian kontribusi dan hasil pemodelan Azmi disampaikan melalui PR #2, lalu diperiksa dan disetujui dari akun Habibie.

## Peninjauan akhir

- [x] Bukti pekerjaan dan review Habibie tersedia pada PR #1 dan review PR #2.
- [x] Bukti pekerjaan dan review Azmi tersedia pada PR #2 dan review PR #1.
- [x] Isi dan tautan kontribusi dicocokkan dengan kedua PR pada audit akhir atas permintaan Habibie.
- [x] PR #1 dan PR #2 telah digabung ke main repository kelompok.
- [x] Fork Habibie dan main repository lokal disinkronkan dengan main kelompok.
- [x] Repository kelompok, berkas pengumpulan dan kedua PR dapat diakses secara publik oleh dosen.
- [ ] Azmi menyinkronkan main fork pribadinya dengan main kelompok.

Peninjauan anggota dicatat berdasarkan aktivitas GitHub yang ditautkan di atas. Catatan ini membedakan pemeriksaan otomatis dan review yang dilakukan melalui akun anggota.

Sinkronisasi fork Azmi masih memerlukan tindakan dari akun Azmi. Saat audit, akun mhabibier memiliki akses baca tanpa izin push pada fork Son0fGuilliman/UAS-ML-KELOMPOK-11. Dari halaman fork tersebut, Azmi dapat memilih Sync fork lalu Update branch.
