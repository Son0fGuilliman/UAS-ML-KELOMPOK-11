# Seleksi fitur dan perbandingan LightGBM untuk deteksi fraud

**B-besar** memberi recall gabungan tertinggi, 27,45%. Dari 5.643 transaksi fraud, tim menemukan 1.549 dan melewatkan 4.094. Sebanyak 3.451 dari 5.000 pemeriksaan terpakai untuk transaksi sah.

## Prosedur yang ditetapkan sebelum membandingkan model

Setiap hari, urutkan probabilitas dari terbesar ke terkecil. Bila seri, dahulukan event_id terkecil. Pilih 250 transaksi per hari, kemudian gabungkan 20 antrean. Recall@250 gabungan adalah jumlah fraud terpilih dibagi seluruh fraud validasi. Precision@250 membagi jumlah fraud terpilih dengan 5.000. Kapasitas tetap membuat keduanya memberi urutan model yang sama. Recall menjawab berapa bagian kasus yang dapat dijangkau. Rerata recall harian memberi bobot sama kepada tiap hari.

Average precision (AP) menggunakan seluruh 500.000 baris dalam satu perhitungan. AP menjumlahkan precision pada setiap ambang berbobot kenaikan recall. AP mengukur peringkat pada banyak ambang, sedangkan tim hanya meninjau 250 transaksi per hari. AP di sini memakai definisi bertangga, tanpa interpolasi linier.

## Seleksi hanya dalam periode latih

Set A memuat 80 prediktor dasar dan 16 indikator pembacaan hilang. Set B menambahkan 13 fitur riwayat akun. B-besar memperluas B dengan 426 dari 432 kolom riwayat bawaan. Enam sisanya identik setelah penyamaan satuan untuk jumlah dan total nominal 1, 7 dan 30 hari. ID, hari, detik dan target tidak masuk sebagai prediktor. Sinyal yang hilang disimpan sebagai NaN.

Untuk membatasi penggunaan RAM, 10.000 dari 25.000 baris per hari dipilih acak tanpa pengembalian dan tanpa melihat label. Generator NumPy memakai seed [42, hari]. Latih internal memakai 1.400.000 baris hari 1–140. Hari 141–160 memakai 500.000 baris utuh untuk pemeriksaan internal. Semua model pembanding memakai 1.600.000 baris yang sama dari hari 1–160, termasuk 16.108 fraud. Validasi hari 161–180 memakai semua baris tanpa penyeimbangan kelas. Transaksi uji hari 181–200 tidak dibaca dalam tahap ini.

Pada latih internal, 0 kolom konstan dan 95 kolom berkorelasi tinggi disisihkan dari 535 kandidat. Untuk korelasi Pearson, diambil 1.000 baris acak per hari dari sampel internal (140.000 total), dengan seed [42, hari, 1]. Hanya untuk korelasi, NaN diganti rerata sampel kolom. Kolom diperiksa berurutan dari set B lalu kamus riwayat. Kolom yang berkorelasi absolut ≥ 0,98 dengan kolom yang dipertahankan dilewati. Ini dapat menghapus fitur yang tetap berguna untuk interaksi, sehingga B-besar tetap diuji utuh.

Model internal memakai 440 kandidat. Jumlah pohon dipilih berdasarkan recall gabungan internal tertinggi, kemudian AP dan jumlah pohon lebih sedikit bila seri. Peringkat fitur memakai jumlah penurunan fungsi kerugian (gain) sampai pohon ke-120. Ukuran B-kecil ditetapkan 75, di tengah rentang 50–100. Lima peringkat awal adalah `signal_01`, `pair_age_days`, `signal_05`, `hist_amount_ratio`, `session_seconds`. Gain menggambarkan penggunaan fitur oleh model dan tidak membuktikan sebab-akibat.

| Pohon internal | Recall@250 | Precision@250 | AP |
|---:|---:|---:|---:|
| 40 | 30,28% | 30,18% | 0,21031 |
| 80 | 30,84% | 30,74% | 0,21526 |
| 120 | 31,38% | 31,28% | 0,21645 |
| 160 | 31,32% | 31,22% | 0,21702 |

## Hasil validasi hari 161–180

LightGBM 4.7.0 dengan objektif biner memakai 160 pohon, 31 daun, learning rate 0,075, minimum 100 baris per daun, L2 sebesar 2, feature fraction 0,8, maksimum 63 bin, 6 thread CPU, mode deterministik dan seed 42. Semua fitur dikodekan numerik sesuai data asal. Model tidak mempelajari pengodean dari validasi. Waktu latih mencakup konstruksi Dataset dan fitting. Persiapan matriks, prediksi dan verifikasi terpisah.

| Set | Fitur | TP | FP | FN | Recall@250 | Precision@250 | Rerata recall harian | AP | Latih (detik) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 96 | 1.502 | 3.498 | 4.141 | 26,62% | 30,04% | 26,64% | 0,19986 | 52,11 |
| B | 109 | 1.520 | 3.480 | 4.123 | 26,94% | 30,40% | 26,95% | 0,20047 | 56,16 |
| B-kecil | 75 | 1.513 | 3.487 | 4.130 | 26,81% | 30,26% | 26,82% | 0,20034 | 52,33 |
| B-besar | 535 | 1.549 | 3.451 | 4.094 | 27,45% | 30,98% | 27,47% | 0,20153 | 166,38 |

## Perbedaan pada hari yang sama

Nilai positif berarti set kedua menangkap lebih banyak fraud. Menang, seri, dan kalah dihitung per hari dari jumlah fraud dalam antrean.

| Perubahan | Selisih TP | Selisih recall (poin persentase) | Menang | Seri | Kalah |
|---|---:|---:|---:|---:|---:|
| A → B | +18 | +0,319 | 10 | 2 | 8 |
| B → B-kecil | -7 | -0,124 | 7 | 4 | 9 |
| B → B-besar | +29 | +0,514 | 13 | 2 | 5 |
| B-kecil → B-besar | +36 | +0,638 | 13 | 3 | 4 |

Penambahan riwayat akun dari A ke B mengubah jumlah fraud yang ditemukan sebesar +18 kasus. Perubahan ini tidak merata di semua hari. B-besar dibanding B-kecil memberi selisih +36 kasus pada kuota yang sama dan memerlukan 3,18 kali waktu latih. Jika prioritasnya menemukan fraud sebanyak mungkin dalam kuota, pilih B-besar untuk diuji bersama classifier kedua. Waktu latih tidak mengukur latensi prediksi.

Jika AP menjadi metrik utama, pilihan tetap sama. AP tertinggi diperoleh B-besar (0,20153). Recall gabungan menyembunyikan variasi harian. Pada hari 176, B-besar menemukan 73 dari 296 kasus (24,66%). Pada hari 168, model menemukan 86 dari 291 kasus (29,55%). Satu periode validasi belum cukup untuk menyatakan selisih kecil akan bertahan.

## Batas eksperimen dan verifikasi

Anggaran komputasi membatasi sampel latih menjadi 40%. LightGBM memperingatkan bahwa sampel 30.000 baris untuk membangun bin dapat mengurangi akurasi. Jumlah ini hanya berlaku untuk penetapan batas bin. Model belajar dari seluruh sampel latih. Hasil tidak menetapkan kinerja pelatihan dengan 4 juta baris.

Waktu latih internal 108,09 detik. Mesin eksperimen awal menggunakan Windows 11, AMD Ryzen 7 5800HS, RAM terbaca 15,4 GiB. Puncak working set proses pelatihan 1.378,8 MiB. Setiap peringkat diperiksa ulang dengan NumPy terhadap ID dan label sumber validasi. AP dihitung ulang dengan mengelompokkan skor seri. Tahap ini membandingkan fitur pada satu algoritma. Perbandingan classifier kedua dan keputusan model akhir menjadi bagian tim pemodelan.

## Dua keputusan di dekat batas pemeriksaan

Pada hari 163, dipilih satu transaksi sah yang masuk antrean dan satu fraud yang lolos. Pasangan ini dipilih karena jarak peringkatnya paling dekat di sekitar batas 250 dari seluruh hari validasi. Kontribusi lokal LightGBM berikut bekerja pada skala log-odds. Arah positif menaikkan skor dan arah negatif menurunkannya.

**Alarm palsu** pada peringkat 250 memiliki probabilitas 0,238385. Empat kontribusi terbesar menurut nilai absolut adalah `pair_age_days` (+1.863), `signal_01` (+1.591), `session_seconds` (+0.499), `signal_05` (-0.396).

**Fraud terlewat** pada peringkat 253 memiliki probabilitas 0,236089. Empat kontribusi terbesar menurut nilai absolut adalah `pair_age_days` (+1.689), `signal_01` (+1.255), `signal_05` (+0.816), `hist_amount_ratio` (+0.378).

Sesi transaksi sah berlangsung 5 detik sebelum pembayaran dan mendorong skor naik. Sesi fraud berlangsung 58 detik dan menurunkan skor. Sinyal sesi yang berlawanan ini ikut menjelaskan mengapa transaksi sah dapat mengungguli fraud dalam antrean.

Selisih skor hanya 0,002296 sehingga perbedaan kecil pada urutan dapat mengubah transaksi mana yang diperiksa. Kontribusi menjelaskan keputusan model pada kedua baris ini, tanpa menetapkan penyebab fraud.
