# UAS Machine Learning 2026 · Kelompok 11

Kedua proyek ujian kami tersedia di organisasi GitHub [telkom-ml-kelompok-11-2026](https://github.com/telkom-ml-kelompok-11-2026). Untuk memeriksa kode, hasil, dan riwayat pengerjaan, buka **[repo UAS](https://github.com/telkom-ml-kelompok-11-2026/UAS-ML-KELOMPOK-11)** atau **[repo UTS](https://github.com/telkom-ml-kelompok-11-2026/UTS-ML-KELOMPOK-11)**.

[Laporan UAS](../laporan.pdf) · [Notebook tiga tugas](UAS_Kelompok_11.ipynb) · [Kontribusi dan bukti PR](../kontribusi.md) · [Cara menjalankan](#satu-perintah-untuk-seluruh-hasil-kelompok)

## Tugas 1 · Menentukan prioritas pemeriksaan pembayaran

Tim pemeriksa hanya bisa meninjau **250 pembayaran per hari**. Kami menggabungkan regresi logistik dan LightGBM untuk memperkirakan peluang penipuan pada setiap transaksi. Model hanya memakai informasi yang tersedia saat pembayaran terjadi. Setiap hari, tim memeriksa 250 transaksi dengan peluang tertinggi.

Selama 20 hari validasi, antrean ini menangkap **1.574 dari 5.643 kasus penipuan** (recall 27,89%). Dari 5.000 pembayaran yang diperiksa, 31,48% terbukti merupakan penipuan. Berkas prediksi memuat peluang untuk seluruh 500.000 pembayaran uji agar tim dapat menyusun antrean harian.

[Prediksi klasifikasi](../prediksi_klasifikasi.csv) · [Perbandingan model](hasil_kelompok/fraud/scores.csv) · [Simulasi antrean](hasil_kelompok/fraud/daily.csv)

## Tugas 2 · Meramalkan penjualan empat pekan di setiap cabang

Sebelum 2 Desember 2024, setiap cabang perlu memperkirakan kebutuhan stok. Kami meramalkan penjualan **1.000 produk di 32 cabang** untuk pekan yang dimulai pada 2, 9, 16, dan 23 Desember. Keempat ramalan dibuat sekaligus dari riwayat penjualan dan rencana harga, diskon, pajangan, serta acara cabang.

Kami mengukur galat dengan membagi jumlah selisih absolut antara ramalan dan penjualan aktual dengan total unit terjual (WAPE). Pada validasi November, WAPE turun dari **38,04%** dengan rata-rata empat pekan terakhir menjadi **24,10%** dengan LightGBM. Berkas akhir memuat 128.000 ramalan, masing-masing untuk satu kombinasi produk, cabang, dan pekan.

[Prediksi penjualan](../prediksi_regresi.csv) · [Perbandingan model](hasil_kelompok/retail/scores.csv) · [Hasil produk lambat dan promosi](hasil_kelompok/retail/slices.csv)

## Tugas 3 · Mengelompokkan pelanggan untuk memilih penawaran

Kami menggabungkan riwayat pesanan, aktivitas aplikasi, dan ulasan untuk membagi **500.000 pelanggan menjadi 10 segmen**, termasuk pelanggan yang belum pernah membeli. Kami merangkum 23 fitur perilaku dengan PCA, lalu memakai K-Means untuk mengelompokkan pelanggan dengan kebiasaan serupa.

Setiap segmen mendapat satu usulan tindakan untuk diuji. Misalnya, pelanggan yang belum pernah membeli dapat menerima voucher pembelian pertama, sedangkan pembeli malam dapat menerima pengingat keranjang sekitar pukul 21.00. Dalam evaluasi 90 hari, skor R² gabungan mencapai **0,241**, dibandingkan **0,129** untuk pengelompokan berdasarkan waktu sejak pembelian terakhir, frekuensi, dan nilai belanja (RFM). Skor ini mengukur kemiripan perilaku dalam segmen. Dampak penawaran masih perlu diuji.

[Label pelanggan](../cluster.csv) · [Profil dan tindakan tiap segmen](hasil_kelompok/segment/segments.csv) · [Evaluasi 90 hari](hasil_kelompok/segment/holdout.csv)

## Anggota dan pembagian tugas

| Nama | NIM | Pekerjaan utama |
|---|---|---|
| [Muhammad Habibie Rabbani](https://github.com/mhabibier) | `101032300005` | **Tugas 1** — audit data, fitur riwayat, uji kebocoran data, dan perbandingan awal LightGBM. **Tugas 3** — agregasi, validasi penggabungan data, RFM, PCA, dan UMAP. Integrasi fitur serta notebook kelompok. |
| [Azmi Aziz syah Putra](https://github.com/Son0fGuilliman) | `101032300216` | **Tugas 1** — model akhir, simulasi antrean, dan prediksi. **Tugas 2** — seluruh proses peramalan dan evaluasi. **Tugas 3** — pemodelan, uji stabilitas, validasi waktu, dan usulan tindakan. Integrasi hasil serta laporan kelompok. |

## Satu perintah untuk seluruh hasil kelompok

Gunakan Python 3.13.0 64-bit. Unduh tiga ZIP dari [folder resmi dosen](https://drive.google.com/drive/folders/1iy1oe_iGcjw2rQ1GBoK1_aaYVmHoM3J4) dan biarkan tetap terkompresi.

```text
UAS/
  datasets/
    Fraud_Mahasiswa.zip
    Ritel_Mahasiswa.zip
    Segmentasi_Mahasiswa.zip
  UAS-ML-KELOMPOK-11/            repo ini
  hasil_habibie/                 dibuat program, fitur tahap 0-6
  hasil_kelompok/                dibuat program, model dan hasil akhir
```

Laporan memakai kertas A4 dengan margin 2,54 cm, Times New Roman 11 pt untuk isi dan 9,5 pt untuk tabel. Judul bab berukuran 14 pt dan subbab 12 pt. Generator membuat sampul dengan [logo Universitas Telkom](telkom-university.png) dari contoh sampul kelompok, lalu menyusun daftar isi dan nomor halaman secara otomatis. Teks, tabel, dan grafik dicetak hitam putih.

Generator membaca `times.ttf`, `timesbd.ttf`, dan `timesi.ttf` dari folder font Windows. Bila font terpasang di tempat lain, atur `UAS_FONT_DIR` ke folder berisi ketiga berkas tersebut sebelum menjalankan pipeline. Contoh di PowerShell adalah `$env:UAS_FONT_DIR = 'D:\Fonts'`. Berkas font tidak disertakan dalam repo.

Pasang paket dari root repo.

```powershell
python -m venv ..\.venv-check
..\.venv-check\Scripts\python.exe -m pip install -r code\requirements.txt
```

Jalankan semuanya.

```powershell
..\.venv-check\Scripts\python.exe -B code\run_kelompok.py
```

Perintah ini menjalankan tes, membangun fitur, melatih semua model, memeriksa tiga CSV terhadap template dosen, lalu memperbarui `prediksi_klasifikasi.csv`, `prediksi_regresi.csv`, `cluster.csv`, `laporan.pdf` dan tabel di [hasil_kelompok](hasil_kelompok). Tahap berjalan berurutan agar cukup dengan RAM 16 GB. Tidak perlu GPU. Sediakan 10 GB ruang disk karena matriks Fraud disimpan sementara di `hasil_kelompok/fraud/cache`. Folder itu boleh dihapus setelah selesai.

| Argumen | Kegunaan |
|---|---|
| `--reuse` | Pakai `hasil_habibie` yang sudah lulus. Hanya melatih ulang model kelompok. |
| `--no-copy` | Jangan mengubah CSV dan laporan di repo. |
| `--data`, `--habibie`, `--out` | Lokasi ZIP, fitur dan hasil. |

Seed utama 42. Ulangan stabilitas segmen memakai seed 42 sampai 49. Lihat [pipeline.json](hasil_kelompok/pipeline.json) untuk waktu tiap tahap dan mesin yang dipakai.

Jalan bersih pada 30 Desember 2026 memerlukan 88 menit di laptop yang juga dipakai untuk pekerjaan lain dan sempat standby. Jalan 29 Desember, sebelum revisi Tugas 3, memerlukan 71 menit. Waktu per model karena itu hanya perkiraan. Kedua CSV prediksi sama byte demi byte pada semua jalan di laptop yang sama. Pada `cluster.csv`, 3 dari 500.000 pelanggan berbeda antara dua jalan bersih 30 Desember. Label KMeans sedikit bergantung pada urutan penjumlahan pecahan antar-thread CPU.

### Notebook ketiga tugas

[UAS_Kelompok_11.ipynb](UAS_Kelompok_11.ipynb) memuat eksperimen yang diminta dalam `TUGAS.md` Fraud dan Ritel serta pemeriksaan Segmentasi. Gunakan tiga ZIP dengan susunan di atas. Buka notebook di Jupyter atau VS Code dari root repo atau folder `code/`. Untuk menyediakan kernel di lingkungan proyek, jalankan `..\.venv-check\Scripts\python.exe -m pip install ipykernel` dari root repo lalu pilih Python dari `.venv-check`. Perintah utama di atas tetap dapat dipakai tanpa Jupyter.

- Untuk memeriksa hasil yang dikumpulkan, biarkan `LATIH_ULANG = False` dan pilih **Run All**. Notebook memeriksa setiap ID, menghitung recall dari antrean validasi, menghitung WAPE pembanding dari data asli dan mencocokkan ukuran segmen.
- Untuk melatih ulang, atur `LATIH_ULANG = True` lalu pilih **Run All**. Notebook menjalankan `run_kelompok.py --no-copy` dengan lokasi data dan keluaran khusus. CSV, PDF dan tabel baru disimpan di folder `uas-run-*` di samping repo. Lokasi lengkap ditampilkan saat proses dimulai. Sediakan ruang penyimpanan untuk tiap proses.

### Modul pemodelan

| Berkas | Isi |
|---|---|
| [fraud_models.py](fraud_models.py) | Regresi logistik, LightGBM dengan semua fraud latih, gabungan keduanya, simulasi kuota, refit dan prediksi uji. |
| [retail_features.py](retail_features.py) | Fitur dari satu titik asal. Penjualan setelah titik asal tidak pernah dibaca. |
| [retail_models.py](retail_models.py) | Pembanding rata-rata empat pekan, Ridge, LightGBM, ablasi, analisis kesalahan, refit dan simulasi stok. |
| [segment_habits.py](segment_habits.py) | Kebiasaan kategori, jam, harga dan cara bayar. |
| [segment_past.py](segment_past.py) | Snapshot hari 1-450 dan hasil hari 451-540, dicocokkan per pelanggan dengan tabel hari 540. |
| [segment_models.py](segment_models.py) | Tiga algoritme pada sembilan representasi dan stabilitas, dipilih dengan data sampai hari 540 dan dikunci di `selection.json`. Lalu penilaian hari 541-630, perpindahan dengan model beku dan `cluster.csv`. |
| [segment_actions.py](segment_actions.py) | Nama, tindakan dan rancangan uji tiap segmen. |
| [group_report.py](group_report.py), [report_kit.py](report_kit.py) | Laporan PDF. Angka dibaca dari tabel hasil. |
| [test_models.py](test_models.py) | Uji batas waktu, metrik dan koreksi peluang. |

Model tersimpan berada di `hasil_kelompok/fraud/` dan `hasil_kelompok/retail/` setelah perintah selesai. Latih ulang dengan perintah yang sama.

---

# Bagian tahap 0 sampai 6

Dokumentasi di bawah ditulis Habibie untuk pipeline fitur. Perintah kelompok di atas sudah menjalankan semuanya.

## Reproduksi dari environment bersih

Gunakan Python 3.13.0 64-bit pada Windows 11. Unduh hanya dua ZIP dari [folder resmi dosen](https://drive.google.com/drive/folders/1iy1oe_iGcjw2rQ1GBoK1_aaYVmHoM3J4). Biarkan nama dan isi ZIP asli. Susun folder sebagai berikut.

```text
UAS/
  datasets/
    Fraud_Mahasiswa.zip
    Segmentasi_Mahasiswa.zip
  UAS-ML-KELOMPOK-11/
    code/
  hasil_habibie/                 dibuat oleh program
```

Buka PowerShell di root repo. Gunakan folder environment baru. [requirements.txt](requirements.txt) mengunci semua versi yang diuji.

```powershell
python -m venv ..\.venv-check
..\.venv-check\Scripts\python.exe -m pip install -r code\requirements.txt
..\.venv-check\Scripts\python.exe -m pip check
```

**Jalankan seluruh bagian Habibie dengan satu perintah.**

```powershell
..\.venv-check\Scripts\python.exe -B code\run_habibie.py --parallel
```

Perintah tersebut menjalankan tes, membaca skema, memproses dua tugas, melatih ulang empat model pembanding dan membuat PDF. Seed utama 42. Mesin acuan memakai Ryzen 7 5800HS dengan 16 prosesor logis dan RAM terbaca sekitar 15,4 GiB. Tidak perlu GPU. Sediakan ruang bebas sekitar 12 GiB di luar ZIP untuk hasil dan berkas kerja. UMAP pertama kali mengompilasi kode sehingga log bisa lama tidak berubah. Hilangkan `--parallel` untuk mengerjakan kedua tugas bergantian.

Gunakan `--data "D:\lokasi\datasets" --out "D:\lokasi\hasil_baru"` untuk lokasi lain. Gunakan folder hasil tersendiri di luar repo dan di luar folder data. Menjalankan ulang pada lokasi yang sama dapat mengganti keluaran lama. Perintah ini membaca ZIP secara eksplisit, termasuk jika tersedia folder ekstraksi.

## Membaca hasil integrasi

Folder baku adalah `../hasil_habibie/`. Periksa `pipeline.json` untuk status `passed`, waktu per tahap, versi paket dan SHA-256 ZIP. Jika proses berhenti, lihat pesan terminal dan `logs/<tahap>.log`. Tunda pemakaian hasil jika `passed` belum bernilai `true`. [Bukti proses bersih](hasil_tahap6/pipeline.json) dan [pemeriksaan ulang](hasil_tahap6/verification.json) disertakan tanpa data baris individu.

| Berkas atau folder | Pemeriksaan |
|---|---|
| `skema.json`, `audit_fraud/` | Periksa skema, `ringkasan.csv`, 16 sinyal dalam `minus_satu.csv` dan kesesuaian template. |
| `features_fraud/` | A, B, metadata, urutan ID dan `leakage_100.csv`. |
| `comparison/` | `sets.json`, `scores.csv`, `daily.csv`, `examples.csv`, model teks dan antrean validasi. |
| `segment/` | `checks.csv`, `profiles.csv` dan `evaluation_541_630.parquet` khusus evaluasi setelah segmen hari 540 dikunci. |
| `representations/` | `dictionary.csv`, `quality.csv`, grafik lokal `perbandingan.html` dan enam matriks per batas hari. |
| `laporan_habibie.pdf` | Draf delapan halaman. Kode tidak menimpa laporan gabungan di root repo. |

Untuk membuat ulang PDF dari hasil terverifikasi, jalankan `..\.venv-check\Scripts\python.exe -B code\academic_report.py --out ..\hasil_habibie`. Untuk membandingkan dua proses lokal, jalankan `..\.venv-check\Scripts\python.exe -B code\verify_reproduction.py --previous ..\outputs --out ..\hasil_habibie`. Sesuaikan folder pertama dengan hasil sebelumnya. Pemeriksaan ini opsional dan memerlukan dua salinan hasil. Waktu proses memang bisa berbeda.

### Hasil pengujian pada 28 Desember 2026

Proses paralel dari kedua ZIP hingga PDF memerlukan 838,86 detik (13 menit 59 detik) di luar pemasangan paket. Environment baru memakai Python 3.13.0 tanpa paket global. Pemeriksaan dependensi dan 29 tes lulus. [Tabel LightGBM](hasil_tahap6/scores.csv) dan [tabel reduksi dimensi](hasil_tahap6/quality.csv) berasal dari proses ini dan menjadi dasar durasi pada PDF.

Nilai, skema dan urutan baris pada 126 berkas Parquet sama dengan proses per tahap. Hasil ini mencakup semua 12 matriks pelanggan, prediksi validasi dan antrean. Pembaca Fraud diuji pada 4.096 baris pertama setiap kombinasi set dan periode. Seluruh pembacaan matriks pelanggan diuji penuh.

Satu skor Trustworthiness@15 untuk PCA lengkap hari 540 berubah dari 0,9971887709 menjadi 0,9971888720. Kedua nilai dapat dihasilkan ulang dari matriks yang sama dengan dua dan satu thread CPU. Nilai pada empat desimal tetap 0,9972. Skrip verifikasi membandingkan isi tabel di luar waktu proses dan memeriksa ulang selisih tersebut pada beberapa jumlah thread. LightGBM juga memperingatkan bahwa sampel 30.000 baris untuk batas bin dapat memengaruhi akurasi. Sampel pelatihan pembanding tetap 1,6 juta baris.

## Memakai fitur dalam model kelompok

Contoh berikut berjalan dari skrip Python di dalam `code/`. Lihat [handoff.py](handoff.py). Dengan lokasi khusus, berikan `root=` untuk folder hasil dan `source=` untuk ZIP Fraud. Pembaca Fraud mengambil kolom riwayat bawaan yang diperlukan langsung dari ZIP dan memeriksa ID sebelum menyatukannya dengan fitur buatan.

```python
from handoff import customers, fraud_batches

for meta, X in fraud_batches("B-kecil", "train"):
    y = meta["is_fraud"]
    print(X.shape, len(y))  # satu batch, tanpa ID, waktu atau label dalam X
    break

customer_ids, Z = customers(540, "full", "pca")
print(len(customer_ids), Z.shape)
```

- Fraud mendukung `A`, `B`, `B-kecil`, `B-besar` dan periode `train`, `validation`, `test`. Pembaca mengembalikan semua baris jika iterasi diteruskan. Pembanding tahap 3 menggunakan sampel latih tersendiri. Simpan `meta["event_id"]` untuk pencocokan. Gunakan uji hanya setelah desain akhir dikunci. Untuk regresi logistik, pelajari imputasi dan standardisasi dari latih.
- Segmentasi mendukung hari 540 atau 630, set `rfm` atau `full`, metode `scaled`, `pca` atau `umap`. Fit clustering pada matriks tanpa ID. Gunakan ID untuk menghubungkan label dengan profil dan evaluasi. Hari 630 dipakai untuk pembangunan ulang akhir.
- Classifier kedua, Tugas 2, clustering, validasi segmen dan tiga CSV dibuat oleh `run_kelompok.py`. Isi akhir root pada main harus berupa `code/`, `laporan.pdf`, `kontribusi.md`, `prediksi_klasifikasi.csv`, `prediksi_regresi.csv` dan `cluster.csv`. Periksa ID terhadap template masing-masing sebelum pengumpulan. Simpan ZIP, Parquet, environment, log mentah dan model lokal di luar Git.

## Menjalankan tahap secara terpisah

Bagian di bawah mendokumentasikan proses pengembangan awal. Perintah `run_features.py` memakai `../outputs/` dan contoh environment `../.venv/`. Bila memakai environment bersih, ganti `.venv` dengan `.venv-check`. Paket lengkap sudah mencakup dependensi tiap tahap. Untuk membaca hasil terintegrasi pada contoh di bawah, ganti `../outputs/` dengan `../hasil_habibie/`. Tabel tahap 1–5 menyimpan waktu percobaan awal, sementara PDF memakai hasil proses integrasi.

```powershell
..\.venv\Scripts\python.exe -B code\run_features.py
```

Untuk lokasi lain gunakan argumen `--fraud` dan `--segment` dengan path ZIP atau folder. Uji pembaca dengan `..\.venv\Scripts\python.exe -B code\test_schema.py -v`. Uji memakai berkas sementara yang tidak masuk eksperimen.

## Membaca hasil tahap 0

Buka `../outputs/skema.json` dan periksa daftar `kendala`. Kode keluar 2 menunjukkan masalah yang harus diperiksa. Tabel di bagian `tabel` menunjuk ke indeks dalam `skema` mulai dari nol. Daftar `berkas` berisi pemetaan untuk setiap file. Bandingkan nama dan tipe antarpartisi. Jumlah baris berasal dari metadata Parquet, belum membuktikan keunikan ID atau kecocokan jumlah setelah join.

Kamus `fitur.csv` dibaca penuh. Untuk CSV lain, tipe diperkirakan dari maksimal 1.024 baris pertama. Sampel ini hanya untuk membaca skema. Kode mencatat waktu dalam detik, versi pustaka dan informasi mesin. Pemeriksaan tidak memakai pengacakan. Seed eksperimen berikutnya 42. Mesin tahap ini menggunakan Windows 11, Ryzen 7 5800HS, 16 prosesor logis dan sekitar 15,4 GiB RAM yang terbaca sistem. Versi utama Polars 2.2.0 dan PyArrow 27.0.0.

## Tahap 1 — audit Fraud

Dari root repo, jalankan perintah ini setelah memasang dependensi tahap 0. Hanya paket Fraud yang dibutuhkan.

```powershell
..\.venv\Scripts\python.exe -B code\run_features.py --audit
```

Untuk menjalankan semua pengujian gunakan `..\.venv\Scripts\python.exe -B -m unittest discover -s code -v`. Periksa [laporan audit](audit_fraud.md) dan [tabel perlakuan setiap sinyal](minus_satu.csv). Skrip menghasilkan ulang keduanya di `../outputs/audit_fraud/`. Argumen `--audit-dir` memilih folder hasil lain di luar repo.

| Hasil lokal | Kegunaan |
|---|---|
| `ringkasan.csv` dan `audit.json` | Hasil per periode, median latih, durasi dan lingkungan. |
| `harian.csv` dan `harian.parquet` | Pemeriksaan 200 hari. Label uji dibiarkan kosong. |
| `kolom.csv` dan `kolom.parquet` | Tipe, batas nilai sah, konstanta, null, -1 dan risiko informasi masa depan untuk setiap kolom per periode. |
| `signals/lightgbm/` dan `signals/logistic/` | Masing-masing berisi 20 Parquet dengan struktur folder train, validation dan test mengikuti sumber. |

Gunakan satu jalur sesuai model. Tiap berkas pendamping berisi `event_id`, 16 sinyal Float32 dan 16 indikator Int8 bernilai 1 saat pembacaan hilang. Saat memuat fitur lain, buang 16 sinyal mentah dan gabungkan satu lawan satu berdasarkan `event_id`. Cek bahwa jumlah dan urutan ID tetap sama. Jangan masukkan ID ke matriks model. Jalur LightGBM menyimpan NaN asli. Jalur regresi logistik menggunakan median hari 1–160. Untuk eksperimen internal pada hari 1–140, panggil ulang `fit_medians` pada periode tersebut dan `transform_signals` pada sinyal mentah. Hindari memakai median hari 1–160 untuk eksperimen internal.

Data uji hanya diperiksa untuk integritas dan dikenai aturan yang ditentukan dari kamus serta latih. Jangan gunakan ringkasan uji untuk seleksi. Tabel hasil dan kode dibuat dengan bantuan OpenAI Codex. Pemeriksaan otomatis mencakup perbandingan hitungan Polars dan PyArrow, uji rentang serta pemeriksaan ulang semua ID, pembacaan sah, indikator dan isian setelah Parquet dibaca kembali. Peninjauan oleh anggota kelompok tetap diperlukan.

## Tahap 2 — Set A, Set B dan pemeriksaan riwayat

Jalankan dari root repo. Perintah ini membaca paket Fraud asli dan bisa dijalankan tanpa hasil tahap 1.

```powershell
..\.venv\Scripts\python.exe -B code\run_features.py --features
```

Baca [laporan dan kamus fitur riwayat](fitur_fraud.md). Semua hasil di `../outputs/features_fraud/` tetap lokal. Gunakan `--features-dir` untuk mengubah folder keluaran. Pastikan `status.json` memuat `"passed": true` sebelum memakai hasil. Proses membagi akun ke 16 kelompok, memproses satu kelompok penuh pada satu waktu dan mengembalikan urutan transaksi semula lewat ID. File kerja sementara dilepas setelah ekspor.

| Hasil | Cara pakai |
|---|---|
| `A/` dan `B/` | Pilih satu set. Masing-masing berisi subfolder train, validation dan test sesuai partisi asli. Set A memiliki 96 prediktor. Set B memiliki 109 prediktor, termasuk 13 fitur riwayat baru. |
| `metadata/` | Berkas dengan nama yang sama menyimpan event_id, waktu dan kunci entitas. Hanya latih dan validasi memuat is_fraud. |
| `feature_sets.json` | Daftar eksplisit prediktor. Gunakan kunci A atau B untuk menghindari ID sebagai masukan model. |
| `leakage_100.csv` | Bukti per transaksi acak dengan jumlah pemeriksaan, selisih, dan riwayat lintas periode. |
| `status.json` | Jumlah baris, waktu, versi, hasil 1.300 perbandingan sampel dan 30 juta pemeriksaan terhadap enam agregat sumber. |

Contoh membaca satu partisi dari root repo dengan Python. Saat melatih model, proses satu partisi per iterasi.

```python
import json
from pathlib import Path
import polars as pl

root = Path("../outputs/features_fraud")
assert json.loads((root / "status.json").read_text())["passed"]
features = json.loads((root / "feature_sets.json").read_text())["B"]
part = Path("train/part-001.parquet")
batch = pl.read_parquet(root / "B" / part)
meta = pl.read_parquet(root / "metadata" / part)
assert batch["event_id"].equals(meta["event_id"])
X, y = batch.select(features), meta["is_fraud"]
```

Sinyal disimpan dengan NaN untuk LightGBM. Untuk regresi logistik, isi NaN sinyal menggunakan median tahap 1 pada periode latih yang sesuai sebelum penskalaan. Pada seleksi internal median dan skala wajib dipelajari ulang hanya dari hari 1–140. Jangan masukkan 432 fitur riwayat bawaan ke Set A. Saat menilai set besar di tahap 3, hindari menambahkan ulang enam agregat sumber yang sudah identik dengan riwayat buatan.

OpenAI Codex membantu pengembangan fitur, pembanding Python, uji kasus batas dan draf laporan. Pemeriksaan otomatis meliputi pembacaan ulang Parquet, kesamaan ID dan fitur dasar, riwayat referensi tanpa label, dan uji perubahan data masa depan. Tinjau hasil sebelum mencatat verifikasi pribadi di kontribusi.md.

## Tahap 3 — seleksi dan perbandingan LightGBM

Jalankan dari root repo setelah tahap 2. Dependensi yang dikunci untuk Python 3.13 di Windows mencakup paket tahap sebelumnya.

```powershell
..\.venv\Scripts\python.exe -m pip install -r code\requirements-comparison.txt
```

Satu perintah untuk membangun ulang seleksi, empat model pembanding, tabel, antrean dan [draf laporan](hasil_tahap3/perbandingan_fraud.md).

```powershell
..\.venv\Scripts\python.exe -B code\run_features.py --compare
```

Folder keluaran bawaan `../outputs/comparison/` bisa diganti dengan `--comparison-dir`. Gunakan folder khusus setiap kali hendak menyimpan hasil eksperimen berbeda. Sisakan sekitar 7 GiB untuk matriks kerja sementara dan hasil. Bila sumber data berbeda lokasi, berikan `--fraud` dan `--features-dir` yang menunjuk hasil tahap 2 dari paket yang sama. Proses selesai jika `status.json` memuat `"passed": true`. Uji kode dengan `..\.venv\Scripts\python.exe -B -m unittest discover -s code -v`.

### Menggunakan hasil

| Berkas | Isi |
|---|---|
| [scores.csv](hasil_tahap3/scores.csv) dan [daily.csv](hasil_tahap3/daily.csv) | Perbandingan empat set dan hasil setiap hari. Waktu latih dapat berubah antarperangkat. |
| [paired.csv](hasil_tahap3/paired.csv) | Perubahan jumlah kasus tertangkap dan jumlah hari menang, seri, kalah. |
| [sets.json](hasil_tahap3/sets.json) | Daftar kolom berurutan untuk A, B, B-kecil dan B-besar. |
| [importance.csv](hasil_tahap3/importance.csv), [internal.csv](hasil_tahap3/internal.csv) dan [filter.csv](hasil_tahap3/filter.csv) | Peringkat gain, evaluasi hari 141–160 dan keputusan penyaringan 535 kandidat. |
| `settings.json` dan `selection.json` | Parameter, versi, waktu, ringkasan pelatihan internal dan pilihan 75 fitur. |
| `A.txt`, `B.txt`, `B-kecil.txt`, `B-besar.txt` | Booster lokal yang bisa dilatih ulang dengan perintah di atas. Belum ada refit atau prediksi uji. |
| `<set>.parquet`, `queue.parquet` dan `examples.csv` | Semua prediksi validasi, antrean 250 per hari per model, dan kontribusi lokal dua contoh kesalahan. Tetap di luar Git. |

Kolom dasar diambil dari berkas B tahap 2. Kolom tambahan B-besar dan sebagian B-kecil memakai riwayat bawaan dari Parquet dosen. `fraud_matrix.py` memeriksa identitas baris dan target sebelum menyatukan kolom. `sets.json` mengatur urutan saat membangun matriks. Tidak ada pemilihan fitur dari validasi akhir. Jumlah pohon internal hanya menentukan peringkat gain. Semua pembanding memakai 160 pohon dan seed 42. Perbedaan kecil sebaiknya diperiksa lagi pada eksperimen model final kelompok.

### Verifikasi dan rujukan tahap 3

OpenAI Codex membantu menyusun dan menjalankan eksperimen, pemeriksaan terpisah dan draf analisis. Pemeriksaan otomatis memakai NumPy untuk menyusun ulang peringkat dan AP dari file prediksi, mencocokkan ID serta label sumber, dan memuat ulang model terbaik untuk menguji satu hari penuh. Anggota kelompok tetap perlu meninjau hasil dan menyertakan tautan PR yang benar-benar sudah digabung di kontribusi.md.

- Pedoman dosen dalam `Fraud_Mahasiswa.zip`, terutama `TUGAS.md`, `fitur.csv` dan `Mulai_Fraud.ipynb`.
- [LightGBM Sequence](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Sequence.html) untuk akses matriks per bagian.
- [LightGBM Booster](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Booster.html) untuk gain, prediksi dan kontribusi lokal.
- [Average precision scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) untuk definisi dan perhitungan AP.

## Tahap 4 — agregasi dan validasi join pelanggan

Jalankan dari root repo. Gunakan environment tahap 3 atau instal paket dari `code/requirements-comparison.txt`. Tahap ini hanya membutuhkan `Segmentasi_Mahasiswa.zip`, sehingga bisa dijalankan tanpa hasil Fraud.

```powershell
..\.venv\Scripts\python.exe -B code\run_features.py --aggregate
```

Opsi `--segment` menerima path ZIP atau folder ekstraksi. Opsi `--segment-dir` mengubah lokasi hasil, secara bawaan `../outputs/segment/`. Berkas sementara berisi agregat per bulan dihapus setelah proses. Periksa `status.json` dan pastikan `passed` bernilai `true`. Versi yang diuji menggunakan Python 3.13.0 pada Windows 11, AMD Ryzen 7 5800HS dan RAM terbaca 15,4 GiB. Gunakan `..\.venv\Scripts\python.exe -B -m unittest discover -s code -v` untuk uji kode.

- [Draf laporan](hasil_tahap4/agregasi_segmentasi.md) memuat metode, batas informasi dan hasil pemeriksaan.
- [Rekonsiliasi](hasil_tahap4/checks.csv) membandingkan data mentah, agregat dan hasil join. Kolom `difference` dan `mismatched_customers` harus nol untuk setiap ukuran.
- [Ringkasan pelanggan](hasil_tahap4/profiles.csv) memisahkan akun tanpa pesanan, tanpa sesi dan tanpa aktivitas. Kolom `new_accounts` menggunakan usia pengamatan maksimal 30 hari.
- [Audit bulanan](hasil_tahap4/months.csv) mencatat 21 partisi. `linked_reviews` adalah jumlah ulasan yang terhubung dengan pesanan bulan itu. Untuk fitur, ulasan difilter menurut hari ulasan masuk.

### Berkas lokal untuk tahap 5

| Parquet | Cakupan dan penggunaan |
|---|---|
| `customers_540.parquet` | Satu baris untuk setiap akun terdaftar hingga hari 540. Gunakan untuk membangun representasi dan memilih metode. |
| `evaluation_541_630.parquet` | ID yang sama dengan hari 540 beserta `future_orders`, `future_paid_rp` dan `future_order_days`. Gabungkan dengan **label hasil clustering** hanya untuk evaluasi. Jangan masukkan ke input model, scaler atau reduksi dimensi. |
| `customers_630.parquet` | Semua akun hingga hari 630. Gunakan setelah desain dipilih untuk membangun ulang representasi akhir. |

Kedua tabel pelanggan menyimpan agregat mentah. Jangan menyerahkan semua kolom langsung ke clustering. `customer_id` adalah kunci. `signup_day` dan hari aktivitas diperlukan untuk menghitung lama teramati dan recency. Tanggal kosong menunjukkan belum ada aktivitas relevan. Hitungan dan nominal kosong diisi nol.

| Kelompok | Arti kolom |
|---|---|
| `observed_days` | Hari cutoff dikurangi hari pendaftaran ditambah satu. Hari pendaftaran pertama dalam simulasi belum tentu hari pembukaan akun sebenarnya. |
| `orders`, `order_days`, `first_order_day`, `last_order_day`, `units` | Jumlah pesanan, hari pembelian unik, hari pertama, hari terakhir dan unit yang dibeli. |
| `paid_rp`, `gross_rp`, `discount_rp`, `shipping_rp`, `max_order_rp` | Total dibayar termasuk ongkir, harga sebelum diskon dan ongkir, diskon, ongkir, serta pembayaran tertinggi untuk satu pesanan. |
| `voucher_orders`, `night_orders`, `categories` | Jumlah pesanan dengan voucher, pesanan pukul 00.00–05.59, dan kategori berbeda. Kategori dihitung sekali walau muncul pada banyak bulan. |
| `app_events`, `sessions`, `active_days`, `last_session_day`, `dwell_sec` | Interaksi, sesi unik, hari aktif, hari sesi terakhir dan akumulasi durasi interaksi dalam detik. |
| `views`, `wishlist`, `carts`, `shares` | Banyak interaksi untuk jenis 1, 2, 3 dan 4 dalam kamus aplikasi. |
| `reviews`, `star_sum`, `low_reviews`, `last_review_day` | Jumlah ulasan, total bintang, jumlah rating 1–2 dan hari ulasan terakhir. |
| Akhiran `_last90` dan `_prev90` | Pesanan, nominal dibayar dan sesi pada 90 hari terakhir serta 90 hari sebelumnya. Untuk hari 540, rentangnya 451–540 dan 361–450. Untuk hari 630, rentangnya 541–630 dan 451–540. |

Contoh pemeriksaan hasil dari root repo.

```python
from pathlib import Path
import polars as pl

root = Path("../outputs/segment")
early = pl.read_parquet(root / "customers_540.parquet")
future = pl.read_parquet(root / "evaluation_541_630.parquet")
final = pl.read_parquet(root / "customers_630.parquet")
assert early["customer_id"].equals(future["customer_id"])
assert final.height == final["customer_id"].n_unique() == 500_000
assert all(not c.startswith("future_") for c in early.columns + final.columns)
```

OpenAI Codex membantu menulis agregasi, pemeriksaan NumPy terpisah, uji batas dan draf laporan. Verifikasi otomatis mencakup perbandingan per pelanggan, uji pengubahan aktivitas setelah hari 540, penolakan ID ganda atau asing, serta pembacaan ulang seluruh Parquet. Sebelum penyerahan, anggota meninjau hasil terhadap `KAMUS.md`, `TUGAS.md` dan `Mulai_Clustering.ipynb` dari ZIP resmi serta mencatat tautan PR yang telah digabung.

## Tahap 5 — RFM, perilaku, PCA dan UMAP

Dari root repo, pasang paket ke environment Python 3.13.0 yang sama dengan tahap 4. Berkas versi lengkap mencakup dependensi tahap sebelumnya. Gunakan Windows 64-bit untuk mencocokkan paket yang diuji.

```powershell
..\.venv\Scripts\python.exe -m pip install -r code\requirements-segment.txt
```

Setelah tahap 4 lulus, jalankan satu perintah untuk membuat fitur, 12 matriks, kamus, laporan, dan visualisasi lokal.

```powershell
..\.venv\Scripts\python.exe -B code\run_features.py --represent
```

Input bawaan adalah `../outputs/segment/`, keluaran `../outputs/representations/`. Parameter `--segment-dir` dan `--represent-dir` mengganti kedua folder tersebut. Kompilasi pertama Numba untuk UMAP dapat memerlukan beberapa menit. Setelah program selesai, periksa `status.json` untuk `passed=true` dan `matrices=12`. Uji kode dapat dijalankan dari root dengan `..\.venv\Scripts\python.exe -B -m unittest discover -s code -v`.

### Hasil dan cara serah terima

- [Laporan metode dan interpretasi](hasil_tahap5/representasi.md) menjelaskan transformasi dan batas penilaian.
- [Kamus fitur](hasil_tahap5/dictionary.csv) mencatat definisi, sumber, isian kosong, transformasi dan pemakaian per periode.
- [Tabel perbandingan](hasil_tahap5/quality.csv) memuat evaluasi di sampel 2.000 pelanggan yang tidak digunakan untuk fit UMAP.
- Buka `../outputs/representations/perbandingan.html` dari laptop untuk membandingkan proyeksi dua sumbu pertama. Halaman lokal menampilkan sampel tanpa ID. Warna menunjukkan jumlah pesanan. Label cluster belum dibuat.

Gunakan folder `540/` untuk eksperimen dan `630/` setelah desain dipilih. Masing-masing memuat enam berkas matriks berikut. Pilih satu matriks per eksperimen dan keluarkan `customer_id` sebelum clustering. Nilai lain sudah bertipe Float32 dan diperiksa bebas nilai nonfinite. Tidak perlu memproses ulang hasil standardisasi. Jangan mencampurkan sumbu dari dua periode.

| Representasi | RFM | Fitur lengkap |
|---|---|---|
| Standardisasi | `rfm_scaled.parquet` | `full_scaled.parquet` |
| PCA | `rfm_pca.parquet` | `full_pca.parquet` |
| UMAP | `rfm_umap.parquet` | `full_umap.parquet` |

Contoh penggunaan dari root repo setelah tahap 5 selesai.

```python
from pathlib import Path
import json
import polars as pl

root = Path("../outputs/representations")
assert json.loads((root / "status.json").read_text())["passed"]
frame = pl.read_parquet(root / "540" / "full_pca.parquet")
customer_id = frame["customer_id"]
X = frame.drop("customer_id").to_numpy()
assert len(customer_id) == customer_id.n_unique() == X.shape[0]
```

Untuk menyusun profil, gunakan `raw.parquet` sesuai periode. Rupiah dan frekuensi di sana belum dibatasi atau diubah. Jeda pesanan dan rata-rata bintang yang tidak terdefinisi tetap null di tabel mentah. File `preprocess.csv` serta `parameters.json` menyimpan median, ambang persentil, transformasi, rerata, simpangan baku, dan keputusan korelasi. Kunci `cap` berlaku sebelum log1p, sedangkan `mean` serta `scale` sesudahnya. Prapemrosesan dilakukan terpisah per cutoff. Perbedaan kolom yang lolos antarperiode adalah hasil aturan yang sama, sehingga dimensi masukan perlu dibaca dari file masing-masing.

`*_loadings.csv` berisi koefisien sumbu PCA dan bagian varians per komponen. `*_pca.npz` menyimpan rerata dan sumbu untuk proyeksi ulang. UMAP dilatih ulang dari data lokal menggunakan seed 42 dan `compatibility_layout=True` sesuai perilaku versi yang diuji. Fit memakai 12.000 akun acak tanpa pengembalian, satu wakil per vektor unik dalam sampel. Profil identik secara global ditransformasi sekali lalu dikembalikan ke ID semula. `sample_fit.parquet` dan `sample_check.parquet` menyimpan ID untuk audit lokal. Urutan dan ukuran batch perlu dipertahankan saat reproduksi.

**Pemisahan waktu.** Jangan membaca `evaluation_541_630.parquet` untuk membangun matriks atau menentukan parameternya. Tabel ini hanya digabung dengan label clustering hari 540 untuk mengukur perilaku selanjutnya. Tabel hari 630 merupakan hasil pembangunan ulang final dan tidak dipakai untuk memilih konfigurasi hari 540.

### Verifikasi dan sumber tahap 5

OpenAI Codex membantu menulis fitur, menjalankan reduksi, menguji data dan menyusun draf laporan. Pengujian mencakup aturan RFM, penolakan kolom masa depan, batas tren, pengisian dengan parameter tersimpan, pemeriksaan seluruh ID serta proyeksi ulang PCA. Anggota perlu meninjau hasil sebelum menyatakan verifikasi pribadi di kontribusi.md.

- Paket dosen `Segmentasi_Mahasiswa.zip`, terutama `Mulai_Clustering.ipynb`, `KAMUS.md` dan `TUGAS.md`.
- [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html) dan [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) untuk standardisasi dan proyeksi.
- [Transformasi data baru dengan UMAP](https://umap-learn.readthedocs.io/en/latest/transform.html) dan [UMAP untuk clustering](https://umap-learn.readthedocs.io/en/latest/clustering.html) untuk penerapan di luar sampel dan keterbatasan interpretasi.
- [Trustworthiness scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html) untuk evaluasi tetangga.

## Pemetaan yang disetujui

### Tugas 1

| Peran | Kolom atau kelompok | Penggunaan |
|---|---|---|
| Kunci | `event_id` | Cocokkan prediksi dan pecahkan seri berdasarkan ID terkecil. |
| Waktu | `day`, `second` | Gunakan detik sejak hari pertama, yaitu `(day - 1) * 86400 + second`. Urutan ID tidak mewakili waktu. |
| Entitas | `account_id`, `merchant_id`, `device_id` | Kunci agregasi, bukan besaran numerik untuk model. |
| Target | `is_fraud` | Hanya latih dan validasi. Jangan gunakan sebagai fitur riwayat. |
| Set A | Transaksi 20, Akun 16, Merchant 12, Perangkat dan sesi 16, Telemetri 16 | 80 fitur dasar pada saat pembayaran. |
| Set B | A dan riwayat pelanggan | Uji pengaruh riwayat akun secara terpisah dari riwayat merchant dan perangkat. |
| Kandidat lebih luas | 144 fitur masing-masing untuk akun, merchant dan perangkat | Periksa batas waktu sebelum menggunakan. Jangan menggandakan agregat yang setara. |

Hari 1–160 untuk pelatihan, 161–180 untuk validasi dan 181–200 untuk prediksi akhir. Untuk setiap akun, gunakan waktu yang benar-benar lebih awal. Semua transaksi pada detik yang sama harus dinilai sebelum memperbarui riwayat. Gunakan `amount_rp` untuk jumlah dan total di jendela 1 jam, 24 jam, 7 hari, 30 hari. Periksa satuan saat membandingkan dengan fitur berakhiran `value_k` yang menggunakan ribuan rupiah.

Kamus mendefinisikan -1 sebagai pembacaan tidak tersedia pada `signal_01` sampai `signal_16`. Daftar `minus_satu_di_kamus` berasal dari deskripsi. Frekuensi aktual dan kemungkinan -1 pada kolom lain perlu dihitung dalam audit.

Usulan metrik utama adalah recall@250 gabungan. Urutkan per hari menurut probabilitas menurun dan `event_id` menaik, lalu gabungkan 250 pilihan setiap hari. Bagi jumlah fraud terpilih dengan semua fraud validasi untuk recall dan dengan semua transaksi terpilih untuk precision. Kapasitas tetap membuat recall ini mengukur bagian fraud yang bisa ditemukan tim. Hasil gabungan memberi bobot lebih besar ke hari dengan banyak fraud dan dapat menutupi hari buruk. Laporkan juga hasil per hari dan average precision pada seluruh validasi.

### Tugas 3

| Sumber | Kunci dan batas | Catatan |
|---|---|---|
| customers | `customer_id`, `signup_day <= cutoff` | Basis left join. Hari 1 bisa mencakup akun lama. Lama teramati dihitung inklusif. |
| transactions | `order_id`, `customer_id`, `day <= cutoff` | Satu baris per pesanan. Jumlahkan `paid_rp` sebagai int64, termasuk ongkir. Jangan kalikan lagi dengan `quantity`. |
| browsing_history | `customer_id`, `session_id`, `day <= cutoff` | Pisahkan hitungan sesi unik dan interaksi. Kode 1 berarti melihat dan 3 berarti menambah ke keranjang. |
| customer_reviews | `customer_id`, `order_id`, `review_day <= cutoff` | Cocokkan pemilik pesanan. Ulasan dapat masuk sesudah hari pembelian. |
| products dan vouchers | `product_id`, `voucher_id` | Gunakan untuk memeriksa kategori, nilai belanja dan promosi. Voucher 0 menandakan tanpa voucher. |

Agregasikan setiap sumber perilaku sebelum menggabungkannya ke pelanggan. Simpan pesanan, belanja, dan hari pembelian pada hari 541–630 untuk evaluasi terpisah bagi pelanggan yang sudah terdaftar pada hari 540. Setelah pemilihan metode, bangun ulang fitur hingga hari 630. Hindari memakai atribut profil yang dapat berubah seperti `notifications_on` dan `device_family` tanpa bukti nilainya pada waktu pengamatan.

## Urutan pengerjaan

1. Audit nilai, ID, distribusi label dan -1 per kolom sudah selesai.
2. Set A dan B selesai. Sebanyak 100 transaksi acak telah diperiksa terhadap riwayat sebelum waktunya.
3. Seleksi internal dan perbandingan empat set dengan LightGBM pada validasi yang sama selesai.
4. Agregasi dan rekonsiliasi seluruh sumber untuk hari 540 dan 630 selesai.
5. RFM, fitur perilaku dan representasi berskala, PCA serta UMAP selesai.
6. Pipeline, pembaca fitur, uji environment bersih, draf laporan dan catatan kontribusi sudah disiapkan. Kedua PR pemodelan dan integrasi telah ditinjau dan digabung ke `main` kelompok.

## Hasil tahap 0

Pemeriksaan skema pada data resmi selesai dalam 7,38 detik di mesin di atas. Metadata menunjukkan 4.000.000 baris latih dalam 16 berkas, 500.000 validasi dalam dua berkas dan 500.000 uji dalam dua berkas. Skema latih dan validasi memiliki 519 kolom, sedangkan uji memiliki 518 karena label tidak tersedia. Semua kolom fitur sesuai kamus.

Metadata Segmentasi mencatat 500.000 baris pelanggan, 10.000.000 pesanan, 15.000.000 interaksi, 1.642.640 ulasan, 25.000 produk dan 3.780 voucher. Keunikan dan rekonsiliasi setelah join sudah diperiksa pada tahap 4.

## Sumber dan verifikasi

- Soal UAS dan paket dosen, terutama `fitur.csv`, `Mulai_Fraud.ipynb`, `KAMUS.md`, `TUGAS.md` dan `Mulai_Clustering.ipynb`.
- [PyArrow ParquetFile](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetFile.html) untuk metadata dan [Polars read_csv](https://docs.pola.rs/api/python/stable/reference/api/polars.read_csv.html) untuk tipe CSV.
- OpenAI Codex membantu menulis pemeriksa skema, uji sementara dan catatan pemetaan. Verifikasi otomatis mencakup pembacaan ZIP dan folder, header rusak, batas sampel dan masukan yang hilang. Anggota perlu meninjau hasil terhadap paket resmi sebelum menyatakan verifikasi pribadi di kontribusi.
